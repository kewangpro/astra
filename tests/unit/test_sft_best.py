"""S1: SFT best/ follows the lowest Val-loss snapshot."""
from __future__ import annotations

import io
from pathlib import Path

from astrapretrain.train_cpt import _TeeValLossWriter, select_best_checkpoint


def test_sft_select_best_checkpoint_picks_lowest_val_loss(tmp_path: Path):
    sink = io.StringIO()
    tee = _TeeValLossWriter(sink)
    tee.write("Iter 25: Val loss 1.900, Val took 1.0s\n")
    tee.write("Iter 50: Val loss 1.420, Val took 1.0s\n")
    tee.write("Iter 75: Val loss 1.610, Val took 1.0s\n")
    tee.flush()
    assert tee.val_losses == [(25, 1.9), (50, 1.42), (75, 1.61)]

    (tmp_path / "0000025_adapters.safetensors").write_text("iter25")
    (tmp_path / "0000050_adapters.safetensors").write_text("iter50")
    (tmp_path / "0000075_adapters.safetensors").write_text("iter75")
    (tmp_path / "adapters.safetensors").write_text("final75")
    (tmp_path / "adapter_config.json").write_text("{}")

    best_dir, best_iter, best_loss = select_best_checkpoint(str(tmp_path), tee.val_losses)
    assert best_iter == 50
    assert best_loss == 1.42
    assert (Path(best_dir) / "adapters.safetensors").read_text() == "iter50"
    assert (Path(best_dir) / "adapters.safetensors").read_text() != "final75"


def test_sft_train_source_selects_lowest_val_not_final():
    src = Path("/Users/kewang/PyProjects/astra/astratune/train_sft.py").read_text()
    assert "select_best_checkpoint" in src
    assert "_TeeValLossWriter" in src
    assert "save_every {save_every} aligned to steps_per_eval" in src


def test_sft_lora_args_includes_trust_remote_code():
    from astratune.train_sft import build_sft_lora_args

    args = type("A", (), {
        "model": "mlx-community/gemma-4-e2b-it-4bit",
        "save_dir": "/tmp/sft",
        "iters": 10,
        "val_batches": 5,
        "learning_rate": 1e-4,
        "steps_per_report": 5,
        "max_seq_length": 1024,
        "num_layers": 8,
        "grad_checkpoint": False,
        "lora_rank": 8,
        "lora_scale": 20.0,
        "lora_dropout": 0.0,
        "mask_prompt": True,
        "resume_adapter_file": None,
        "seed": 42,
    })()
    ns = build_sft_lora_args(args, "/tmp/sft/_data", 2, steps_per_eval=5, save_every=5)
    assert ns.trust_remote_code is False
    assert ns.mask_prompt is True
    assert ns.save_every == 5
    assert ns.grad_accumulation_steps == 1
    assert ns.lr_schedule is None


def test_sft_lora_args_grad_accum_and_cosine_lr_schedule():
    from astratune.train_sft import build_sft_lora_args

    args = type("A", (), {
        "model": "mlx-community/gemma-4-12B-it-4bit",
        "save_dir": "/tmp/sft12b",
        "iters": 280,
        "val_batches": 10,
        "learning_rate": 1.5e-5,
        "steps_per_report": 10,
        "max_seq_length": 2048,
        "num_layers": 24,
        "grad_checkpoint": True,
        "grad_accumulation_steps": 4,
        "lr_schedule": "cosine",
        "warmup_steps": 28,
        "lora_rank": 16,
        "lora_scale": 16.0,
        "lora_dropout": 0.05,
        "mask_prompt": True,
        "resume_adapter_file": None,
        "seed": 42,
    })()
    ns = build_sft_lora_args(args, "/tmp/sft12b/_data", 1, steps_per_eval=40, save_every=40)
    assert ns.grad_accumulation_steps == 4
    assert isinstance(ns.lr_schedule, dict)
    assert ns.lr_schedule["name"] == "cosine_decay"
    assert ns.lr_schedule["arguments"][0] == 1.5e-5
    assert ns.lr_schedule["arguments"][1] == 280 - 28
    assert ns.lr_schedule["warmup"] == 28


def test_sft_cli_parses_grad_accum_and_lr_schedule(monkeypatch):
    import sys
    sys.path.insert(0, "/Users/kewang/PyProjects/ensemble/finetune")
    import sft as ensemble_sft

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "sft.py",
            "--model", "mlx-community/gemma-4-12B-it-4bit",
            "--data", "data/reasoner_gap_gemma4_12b_v7",
            "--save-dir", "/tmp/out",
            "--grad-accumulation-steps", "4",
            "--lr-schedule", "cosine",
            "--warmup-steps", "20",
        ],
    )
    parsed = ensemble_sft.parse_args()
    assert parsed.grad_accumulation_steps == 4
    assert parsed.lr_schedule == "cosine"
    assert parsed.warmup_steps == 20


def test_astratune_sft_facade_emits_negated_bool_flags_and_wrapper_forwards_knobs():
    import astratune
    from backend.agent.code_generator import CodeGenerator, _SFT_REMOTE_WRAPPER
    from backend.agent.code_safety_classifier import CodeSafetyClassifier

    learner = astratune.make(
        "mlx_sft",
        finetune_dir="/Users/kewang/finetune",
        python_bin="/Users/kewang/finetune-env/bin/python",
        model="mlx-community/gemma-4-12B-it-4bit",
        data="data/reasoner_gap_gemma4_12b_v7",
        save_dir="/tmp/out",
        preserve_reasoning=False,
        mask_prompt=False,
        grad_checkpoint=True,
        grad_accumulation_steps=4,
        lr_schedule="cosine",
        warmup_steps=28,
    )
    argv = learner.build_argv()
    assert "--no-preserve-reasoning" in argv
    assert "--preserve-reasoning" not in argv
    assert "--no-mask-prompt" in argv
    assert "--mask-prompt" not in argv
    assert "--grad-checkpoint" in argv
    assert argv[argv.index("--grad-accumulation-steps") + 1] == "4"
    assert argv[argv.index("--lr-schedule") + 1] == "cosine"
    assert argv[argv.index("--warmup-steps") + 1] == "28"

    cg = CodeGenerator.__new__(CodeGenerator)
    ctx = cg._build_sft_context(
        "m_sft_audit",
        {
            "recipe": "nemotron_sft_replay_v1",
            "task_type": "sft",
            "hyperparameters": {
                "preserve_reasoning": False,
                "grad_checkpoint": True,
                "grad_accumulation_steps": 4,
                "lr_schedule": "cosine",
                "warmup_steps": 12,
            },
        },
        "/Users/kewang/finetune/adapters/astra_m_sft_iter0",
    )
    assert ctx["dataset_path"] == "data/astradata/nemotron_post_training/1/sft.jsonl"
    code = _SFT_REMOTE_WRAPPER.format(**ctx)
    assert "preserve_reasoning=False" in code
    assert "grad_checkpoint=True" in code
    assert "grad_accumulation_steps=4" in code
    assert 'lr_schedule="cosine"' in code
    assert "warmup_steps=12" in code
    assert CodeSafetyClassifier._static_check(code).safe


def test_all_recipes_pass_schema_audit():
    import yaml

    legacy_keys = {"lora_r", "lora_alpha", "num_epochs", "save_steps", "eval_steps", "per_device_train_batch_size"}
    mlx_tasks = {"sft", "cpt", "rpt", "mlx_lora", "grpo", "agrpo", "star", "dpo", "rlcd", "opd"}
    recipe_dir = Path("/Users/kewang/PyProjects/astra/recipes")
    files = sorted(recipe_dir.glob("*.yaml"))
    assert len(files) >= 30

    for path in files:
        doc = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert doc["name"] == path.stem, f"{path.name}: name mismatch"
        assert doc.get("task_type"), f"{path.name}: missing task_type"
        assert doc.get("target_metric"), f"{path.name}: missing target_metric"
        mc = doc.get("metric_ceiling")
        if mc is not None:
            assert isinstance(mc, dict), f"{path.name}: metric_ceiling must be a dict, got {type(mc).__name__}"
        hp = doc.get("hyperparameters") or {}
        tt = doc["task_type"]
        lid = str(doc.get("learner_id") or "")
        if lid.startswith("mlx_") or tt in mlx_tasks:
            bad_legacy = legacy_keys.intersection(hp)
            assert not bad_legacy, f"{path.name}: legacy PEFT keys {bad_legacy}"
            bm = hp.get("base_model")
            if bm:
                assert str(bm).startswith("mlx-community/"), f"{path.name}: non-MLX base_model {bm!r}"
        if tt in ("sft", "cpt", "mlx_lora"):
            assert "save_every" in hp and "steps_per_eval" in hp, f"{path.name}: missing save_every/steps_per_eval"
            assert hp["save_every"] == hp["steps_per_eval"], f"{path.name}: save_every != steps_per_eval"
        if tt == "sft":
            assert "dataset_path" in hp, f"{path.name}: SFT recipe must set dataset_path"
            assert "num_layers" in hp and "iters" in hp and "mask_prompt" in hp, f"{path.name}: missing MLX SFT keys"
