"""Unit tests for backend.loop.resume_cursor, codegen resume_iters, and lora_io restart guards."""
from __future__ import annotations

from pathlib import Path

from backend.loop.resume_cursor import (
    apply_resume_iters_to_plan,
    clear_resume_cursor,
    parse_checkpoint_save_line,
    remaining_iters,
    resume_iters_from_plan,
    select_warm_start_adapter,
    update_plan_resume_cursor,
    update_plan_resume_cursor_from_text,
)


def test_parse_numbered_mid_checkpoint():
    line = (
        "Saved checkpoint → /Users/kewang/finetune/adapters/"
        "astra_071cb222_stage3_grpo_iter0/0000050_adapters.safetensors"
    )
    tip, step, save_dir, ckpt = parse_checkpoint_save_line(line)
    assert step == 50
    assert save_dir.endswith("astra_071cb222_stage3_grpo_iter0")
    assert tip.endswith("astra_071cb222_stage3_grpo_iter0/best")
    assert ckpt.endswith("0000050_adapters.safetensors")


def test_parse_final_best_adapter():
    line = (
        "Saved final adapter → /Users/kewang/finetune/adapters/"
        "astra_071cb222_stage2_dpo_iter1/best/adapters.safetensors"
    )
    tip, step, save_dir, ckpt = parse_checkpoint_save_line(line)
    assert step is None
    assert tip.endswith("stage2_dpo_iter1/best")
    assert save_dir.endswith("stage2_dpo_iter1")
    assert ckpt.endswith("best/adapters.safetensors")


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
    assert plan["resume_ckpt_step"] == 50
    assert plan["resume_adapter"].endswith("stage3_grpo_iter0/best")
    assert plan["resume_save_dir"].endswith("stage3_grpo_iter0")
    assert plan["resume_checkpoint_file"].endswith("0000050_adapters.safetensors")


def test_unsaved_step_lines_do_not_advance_resume_step_past_saved_checkpoint():
    """Mission 5d1e6204 saved step 40 then died at Step 50/80 — must resume with 40 iters left, not 30."""
    plan = {
        "task_type": "grpo",
        "hyperparameters": {"iters": 80},
    }
    text = (
        "Saved final adapter → /Users/kewang/finetune/adapters/astra_5d1e6204_iter0/best/adapters.safetensors\n"
        "Step   20/80 | loss=-0.0079 | ema=0.326 | 3921s\n"
        "Saved checkpoint → /Users/kewang/finetune/adapters/astra_5d1e6204_iter0/0000020_adapters.safetensors\n"
        "Step   40/80 | loss=0.0007 | ema=0.356 | 8328s\n"
        "Saved checkpoint → /Users/kewang/finetune/adapters/astra_5d1e6204_iter0/0000040_adapters.safetensors\n"
        "Step   50/80 | loss=0.0009 | ema=0.377 | 10882s\n"
    )
    assert update_plan_resume_cursor_from_text(plan, text) is True
    assert plan["resume_step"] == 40
    assert plan["resume_checkpoint_file"].endswith("0000040_adapters.safetensors")
    assert apply_resume_iters_to_plan(plan) == 40
    assert resume_iters_from_plan(plan) == 40


def test_step0_best_banner_on_restart_does_not_erase_numbered_checkpoint():
    """A restart printing Saved final adapter → .../best must not clobber 0000040 pointer."""
    plan = {
        "task_type": "grpo",
        "resume_checkpoint_file": "/Users/kewang/finetune/adapters/x/0000040_adapters.safetensors",
        "resume_ckpt_step": 40,
        "resume_step": 40,
    }
    line = "Saved final adapter → /Users/kewang/finetune/adapters/x/best/adapters.safetensors"
    assert update_plan_resume_cursor(plan, line) is True
    assert plan["resume_checkpoint_file"].endswith("0000040_adapters.safetensors")
    assert plan["resume_adapter"].endswith("best")


def test_select_warm_start_returns_numbered_checkpoint_directly_over_ssh():
    """Mid-run resume returns exact remote .safetensors path (zero MacBook filesystem I/O)."""
    remote_ckpt = "/Users/kewang/finetune/adapters/astra_5d1e6204_iter0/0000040_adapters.safetensors"
    plan = {
        "task_type": "grpo",
        "resume_adapter": "/Users/kewang/finetune/adapters/astra_5d1e6204_iter0/best",
        "resume_checkpoint_file": remote_ckpt,
        "resume_step": 40,
    }
    assert select_warm_start_adapter(plan, None) == remote_ckpt

    # Once the run completes, resume_step is popped — next iteration uses best/ tip.
    plan.pop("resume_step")
    plan.pop("resume_checkpoint_file")
    assert select_warm_start_adapter(plan, None).endswith("astra_5d1e6204_iter0/best")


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
    assert resume_iters_from_plan(plan) == 25
    # Second relaunch must not treat 25 as the original total.
    plan["resume_step"] = 80
    assert apply_resume_iters_to_plan(plan) == 20
    assert plan["hyperparameters"]["iters"] == 20
    assert resume_iters_from_plan(plan) == 20


def test_resolve_hyperparams_honors_system_resume_iters_only():
    """_resolve_hyperparams must pass resume_iters through for recipe-locked grpo, not LLM iters."""
    from backend.agent.code_generator import _resolve_hyperparams

    # LLM-invented iters without resume_iters is ignored on recipe-locked grpo.
    hp_no_resume = _resolve_hyperparams("grpo", {"iters": 999})
    assert hp_no_resume.get("iters") != 999

    # System resume_iters from resume_cursor IS honored.
    hp_resumed = _resolve_hyperparams(
        "grpo",
        {"iters": 40},
        warm_start_adapter="/Users/kewang/finetune/adapters/astra_5d1e6204_iter0/0000040_adapters.safetensors",
        resume_iters=40,
    )
    assert hp_resumed["iters"] == 40
    assert hp_resumed["adapter"].endswith("0000040_adapters.safetensors")
    assert hp_resumed["no_warmstart"] is False


def test_lora_io_best_seed_guard_and_step_offset(tmp_path: Path):
    from astratune.lora_io import (
        next_checkpoint_step_offset,
        save_best_score,
        should_seed_best_at_baseline,
    )

    save_dir = tmp_path / "astra_5d1e6204_iter0"
    best_dir = save_dir / "best"
    save_dir.mkdir()

    # Fresh run: best/ does not exist → seed it, offset is 0.
    assert next_checkpoint_step_offset(save_dir) == 0
    seed, score = should_seed_best_at_baseline(best_dir, 0.301)
    assert seed is True
    assert score == 0.301

    # Simulate saved best/ (legacy without best_score.json) + step 20 and 40 checkpoints.
    best_dir.mkdir()
    (best_dir / "adapters.safetensors").write_bytes(b"good-weights")
    (save_dir / "0000020_adapters.safetensors").write_bytes(b"s20")
    (save_dir / "0000040_adapters.safetensors").write_bytes(b"s40")
    assert next_checkpoint_step_offset(save_dir) == 40

    # Restart into existing save_dir (no best_score.json): must NOT overwrite best/.
    seed, score = should_seed_best_at_baseline(best_dir, 0.301)
    assert seed is False
    assert score == 0.301

    # With persisted best_score.json = 0.85: worse baseline (0.30) keeps 0.85 and does not overwrite.
    save_best_score(best_dir, 0.85)
    seed, score = should_seed_best_at_baseline(best_dir, 0.30)
    assert seed is False
    assert score == 0.85

    # Strictly better baseline (0.90) is allowed to promote.
    seed, score = should_seed_best_at_baseline(best_dir, 0.90)
    assert seed is True
    assert score == 0.90

    # Lower-is-better (RLCD Brier): 0.12 beats 0.15; 0.20 does not.
    save_best_score(best_dir, 0.15)
    seed, score = should_seed_best_at_baseline(best_dir, 0.20, lower_is_better=True)
    assert seed is False and score == 0.15
    seed, score = should_seed_best_at_baseline(best_dir, 0.12, lower_is_better=True)
    assert seed is True and score == 0.12


def test_clear_resume_cursor():
    plan = {
        "resume_adapter": "x",
        "resume_step": 1,
        "resume_ckpt_step": 1,
        "resume_save_dir": "y",
        "resume_total_iters": 100,
        "resume_checkpoint_file": "z",
    }
    clear_resume_cursor(plan)
    assert "resume_adapter" not in plan
    assert "resume_step" not in plan
    assert "resume_ckpt_step" not in plan
    assert "resume_save_dir" not in plan
    assert "resume_total_iters" not in plan
    assert "resume_checkpoint_file" not in plan


def test_update_plan_ignores_unrelated_lines():
    plan = {}
    assert update_plan_resume_cursor(plan, "Loading model: foo") is False
    assert plan == {}


def test_apply_lora_freezes_before_linear_to_lora_and_save_rejects_non_lora(tmp_path, monkeypatch):
    """apply_lora must freeze base params first; save_lora_checkpoint must reject non-LoRA keys."""
    import sys
    import types
    import pytest
    from astratune.lora_io import apply_lora, save_lora_checkpoint

    events: list[str] = []

    class _DummyModel:
        def freeze(self):
            events.append("freeze")

        def trainable_parameters(self):
            return {"layer.0.norm.weight": "bad"}

    fake_tuner_utils = types.ModuleType("mlx_lm.tuner.utils")
    fake_tuner_utils.linear_to_lora_layers = lambda m, n, cfg: events.append(f"lora:{n}:{cfg['rank']}")
    fake_tuner = types.ModuleType("mlx_lm.tuner")
    fake_tuner.utils = fake_tuner_utils
    fake_mlx_lm = types.ModuleType("mlx_lm")
    fake_mlx_lm.tuner = fake_tuner
    monkeypatch.setitem(sys.modules, "mlx_lm", fake_mlx_lm)
    monkeypatch.setitem(sys.modules, "mlx_lm.tuner", fake_tuner)
    monkeypatch.setitem(sys.modules, "mlx_lm.tuner.utils", fake_tuner_utils)

    cfg = apply_lora(_DummyModel(), 16, rank=8, scale=4.0)
    assert events == ["freeze", "lora:16:8"]
    assert cfg["rank"] == 8

    fake_mlx = types.ModuleType("mlx")
    fake_mx = types.ModuleType("mlx.core")
    fake_mx.save_safetensors = lambda path, tensors: None
    fake_utils = types.ModuleType("mlx.utils")
    fake_utils.tree_flatten = lambda d: list(d.items())
    fake_mlx.core = fake_mx
    fake_mlx.utils = fake_utils
    monkeypatch.setitem(sys.modules, "mlx", fake_mlx)
    monkeypatch.setitem(sys.modules, "mlx.core", fake_mx)
    monkeypatch.setitem(sys.modules, "mlx.utils", fake_utils)

    with pytest.raises(ValueError, match="non-LoRA"):
        save_lora_checkpoint(_DummyModel(), tmp_path)
