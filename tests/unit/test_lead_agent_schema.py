"""Unit tests for LeadAgent's plan schema — dpo/grpo/distill task_type support.

Without these in _PLAN_SCHEMA's enum, the LLM could never return those values,
and LoopStateMachine would silently overwrite a mission's task_type away from
"dpo"/"grpo"/"distill" to whatever the schema-constrained plan picked instead
(see LoopStateMachine's task_type reconciliation at iteration 0)."""
from __future__ import annotations

from backend.agent.lead_agent import _PLAN_SCHEMA, _PLANNING_SYSTEM


def test_plan_schema_task_type_enum_includes_finetune_types():
    enum = _PLAN_SCHEMA["properties"]["plan"]["properties"]["task_type"]["enum"]
    assert "dpo" in enum
    assert "grpo" in enum
    assert "distill" in enum
    # rft: rejection-sampling fine-tuning. Unlike distill it has NO teacher, so
    # it is not capped by what gemma3:12b routes correctly — the teacher
    # mis-routes 14 of 78 cases, which can therefore never be distilled.
    assert "rft" in enum
    # opd: on-policy distillation — student rollouts + teacher reverse KL.
    assert "opd" in enum
    assert "rlcd" in enum
    # prompt: edits the conductor prompt, not the weights. The only lever
    # measured to move the number, and directly deployable — production serves a
    # prompt, not an adapter.
    assert "prompt" in enum


def test_plan_schema_task_type_enum_unchanged_for_existing_types():
    enum = _PLAN_SCHEMA["properties"]["plan"]["properties"]["task_type"]["enum"]
    assert set(enum) == {"rl", "sft", "ml", "mlx_lora", "dpo", "grpo", "agrpo", "distill",
                         "rft", "opd", "rlcd", "prompt", "embed", "rerank", "star",
                         "hstu", "lstm", "cpt", "rpt"}


def test_planning_system_prompt_instructs_empty_hyperparameters_for_finetune():
    """The LLM must not guess adapter paths/num_layers for dpo/grpo/distill —
    those come entirely from the recipe and a wrong guess crashes the run."""
    assert "dpo/grpo/agrpo/distill" in _PLANNING_SYSTEM or "dpo/grpo/distill" in _PLANNING_SYSTEM
    assert 'leave "hyperparameters"' in _PLANNING_SYSTEM
    assert "empty object {}" in _PLANNING_SYSTEM
    assert "agrpo" in _PLANNING_SYSTEM
