"""Unit tests for backend.loop.resume_cursor."""
from __future__ import annotations

from backend.loop.resume_cursor import (
    apply_resume_iters_to_plan,
    clear_resume_cursor,
    parse_checkpoint_save_line,
    remaining_iters,
    select_warm_start_adapter,
    update_plan_resume_cursor,
    update_plan_resume_cursor_from_text,
)


def test_parse_numbered_mid_checkpoint():
    line = (
        "Saved checkpoint → /Users/kewang/finetune/adapters/"
        "astra_071cb222_stage3_grpo_iter0/0000050_adapters.safetensors"
    )
    tip, step, save_dir = parse_checkpoint_save_line(line)
    assert step == 50
    assert save_dir.endswith("astra_071cb222_stage3_grpo_iter0")
    assert tip.endswith("astra_071cb222_stage3_grpo_iter0/best")


def test_parse_final_best_adapter():
    line = (
        "Saved final adapter → /Users/kewang/finetune/adapters/"
        "astra_071cb222_stage2_dpo_iter1/best/adapters.safetensors"
    )
    tip, step, save_dir = parse_checkpoint_save_line(line)
    assert step is None
    assert tip.endswith("stage2_dpo_iter1/best")
    assert save_dir.endswith("stage2_dpo_iter1")


def test_update_plan_resume_cursor_from_grpo_logs():
    plan = {
        "task_type": "post-training",
        "active_task_type": "grpo",
        "hyperparameters": {"iters": 100},
    }
    text = (
        "Step 50/100 | loss=0.99\n"
        "Saved checkpoint → /Users/kewang/finetune/adapters/"
        "astra_071cb222_stage3_grpo_iter0/0000050_adapters.safetensors\n"
    )
    assert update_plan_resume_cursor_from_text(plan, text) is True
    assert plan["resume_step"] == 50
    assert plan["resume_adapter"].endswith("stage3_grpo_iter0/best")
    assert plan["resume_save_dir"].endswith("stage3_grpo_iter0")


def test_select_warm_start_prefers_resume_over_dpo_tip():
    plan = {
        "task_type": "post-training",
        "active_task_type": "grpo",
        "resume_adapter": "adapters/astra_x_stage3_grpo_iter0/best",
        "resume_step": 75,
    }
    dpo_tip = "adapters/astra_x_stage2_dpo_iter1/best"
    assert select_warm_start_adapter(plan, dpo_tip) == plan["resume_adapter"]


def test_select_warm_start_falls_back_without_resume():
    plan = {"task_type": "post-training", "active_task_type": "grpo"}
    tip = "adapters/astra_x_stage2_dpo_iter1/best"
    assert select_warm_start_adapter(plan, tip) == tip


def test_remaining_iters():
    assert remaining_iters(100, 75) == 25
    assert remaining_iters(100, 100) == 1
    assert remaining_iters(100, None) == 100


def test_apply_resume_iters_uses_original_total_across_relaunches():
    plan = {
        "task_type": "post-training",
        "active_task_type": "grpo",
        "resume_step": 75,
        "hyperparameters": {"iters": 100},
    }
    assert apply_resume_iters_to_plan(plan) == 25
    assert plan["hyperparameters"]["iters"] == 25
    assert plan["resume_total_iters"] == 100
    # Second relaunch must not treat 25 as the original total.
    plan["resume_step"] = 80
    assert apply_resume_iters_to_plan(plan) == 20
    assert plan["hyperparameters"]["iters"] == 20


def test_clear_resume_cursor():
    plan = {
        "resume_adapter": "x",
        "resume_step": 1,
        "resume_save_dir": "y",
        "resume_total_iters": 100,
    }
    clear_resume_cursor(plan)
    assert "resume_adapter" not in plan
    assert "resume_step" not in plan
    assert "resume_save_dir" not in plan
    assert "resume_total_iters" not in plan


def test_update_plan_ignores_unrelated_lines():
    plan = {}
    assert update_plan_resume_cursor(plan, "Loading model: foo") is False
    assert plan == {}
