"""CPT is full-sequence CE on raw text, with its own smoke recipe."""
from __future__ import annotations

from pathlib import Path

from astrapretrain.train_cpt import build_cpt_lora_args, load_text_rows


def test_cpt_loss_covers_the_whole_document():
    args = type("A", (), {
        "model": "mlx-community/gemma-3-1b-it-4bit",
        "save_dir": "/tmp/cpt",
        "iters": 1,
        "learning_rate": 1e-4,
        "steps_per_report": 1,
        "steps_per_eval": 1,
        "num_layers": 4,
        "lora_rank": 8,
        "lora_scale": 20.0,
        "lora_dropout": 0.0,
        "adapter": "",
        "seed": 0,
    })()
    ns = build_cpt_lora_args(args, "/tmp/cpt/_data", 1)
    assert ns.mask_prompt is False
    assert ns.iters == 1


def test_cpt_corpus_keeps_text_rows_only(tmp_path: Path):
    path = tmp_path / "mix.jsonl"
    path.write_text(
        '{"text": "raw document"}\n'
        '{"prompt": "hi", "completion": "there"}\n',
        encoding="utf-8",
    )
    assert load_text_rows(path) == [{"text": "raw document"}]


def test_cpt_smoke_recipe_and_wrapper():
    from backend.agent.code_generator import CodeGenerator, _CPT_REMOTE_WRAPPER
    from backend.agent.code_safety_classifier import CodeSafetyClassifier

    recipe = Path("recipes/cpt_smoke_v1.yaml").read_text()
    assert "task_type: cpt" in recipe
    assert "learner_id: mlx_cpt" in recipe
    assert "eval_loss:" in recipe

    ctx = CodeGenerator._build_cpt_context(
        None, "missioncpt1", {"task_type": "cpt", "recipe": "cpt_smoke_v1"},
        "/Users/kewang/finetune/adapters/astra_cpt_iter0",
    )
    text = _CPT_REMOTE_WRAPPER.format(**ctx)
    assert "import astrapretrain" in text
    assert '"mlx_cpt"' in text
    assert "mask_prompt=True" not in text
    verdict = CodeSafetyClassifier._static_check(text)
    assert verdict.safe
    assert verdict.classifier == "static"


def test_goal_inference_keeps_cpt_apart_from_sft_and_rpt():
    from backend.routers.missions import _infer_task_type_from_goal

    assert _infer_task_type_from_goal("continued pre-training on a domain corpus") == "cpt"
    assert _infer_task_type_from_goal("run cpt on raw text") == "cpt"
    assert _infer_task_type_from_goal("reinforcement pre-training on prefixes") == "rpt"
    assert _infer_task_type_from_goal("supervised fine-tuning on chat traces") == "sft"


def test_cpt_pack_text_rows_chunks_long_and_packs_short():
    from astrapretrain.train_cpt import pack_text_rows

    long_doc = " ".join(f"word{i}" for i in range(200))
    rows = [{"text": long_doc}, {"text": "short one."}, {"text": "short two."}]
    packed = pack_text_rows(rows, max_chars=256, overlap_chars=32)
    assert len(packed) >= 3
    assert all(len(r["text"]) <= 280 for r in packed)
    assert "word0" in packed[0]["text"]
    assert "word199" in "".join(r["text"] for r in packed)
    assert any("short one." in r["text"] and "short two." in r["text"] for r in packed)


def test_cpt_select_best_checkpoint_picks_lowest_val_loss(tmp_path: Path):
    from astrapretrain.train_cpt import _TeeValLossWriter, select_best_checkpoint
    import io

    sink = io.StringIO()
    tee = _TeeValLossWriter(sink)
    tee.write("Iter 10: Val loss 2.400, Val took 1.0s\n")
    tee.write("Iter 20: Val loss 1.850, Val took 1.0s\n")
    tee.write("Iter 30: Val loss 2.100, Val took 1.0s\n")
    tee.flush()
    assert tee.val_losses == [(10, 2.4), (20, 1.85), (30, 2.1)]

    (tmp_path / "0000010_adapters.safetensors").write_text("iter10")
    (tmp_path / "0000020_adapters.safetensors").write_text("iter20")
    (tmp_path / "0000030_adapters.safetensors").write_text("iter30")
    (tmp_path / "adapters.safetensors").write_text("final30")
    (tmp_path / "adapter_config.json").write_text("{}")

    best_dir, best_iter, best_loss = select_best_checkpoint(str(tmp_path), tee.val_losses)
    assert best_iter == 20
    assert best_loss == 1.85
    assert (Path(best_dir) / "adapters.safetensors").read_text() == "iter20"


def test_cpt_wrapper_forwards_packing_and_pivot_safelist():
    from backend.agent.code_generator import CodeGenerator, _CPT_REMOTE_WRAPPER, _clamp_finetune_pivot_hp
    from backend.agent.code_safety_classifier import CodeSafetyClassifier

    ctx = CodeGenerator._build_cpt_context(
        None,
        "missioncpt2",
        {
            "task_type": "cpt",
            "recipe": "cpt_smoke_v1",
            "hyperparameters": {"grad_checkpoint": True, "pack_sequences": True, "seed": 7},
        },
        "/Users/kewang/finetune/adapters/astra_cpt_iter0",
    )
    # _resolve_hyperparams keeps recipe-locked keys unless allowed; pass explicit hp to verify wrapper rendering.
    assert CodeSafetyClassifier._static_check(_CPT_REMOTE_WRAPPER.format(**ctx)).safe

    clamped = _clamp_finetune_pivot_hp("cpt", {"learning_rate": 1e-2, "iters": 999, "lora_rank": 32})
    assert clamped == {"learning_rate": 1e-4, "iters": 150}


def test_resolve_corpus_path_strict_and_astradata(tmp_path: Path):
    import pytest
    from astradata.registry import ensure_dataset
    from astrapretrain.train_cpt import resolve_corpus_path

    assert resolve_corpus_path("").name == "cpt_smoke.jsonl"
    assert resolve_corpus_path("cpt_smoke.jsonl").name == "cpt_smoke.jsonl"

    with pytest.raises(FileNotFoundError, match="missing_cpt.jsonl"):
        resolve_corpus_path("missing_cpt.jsonl")

    src = tmp_path / "raw.txt"
    src.write_text("A frozen AstraData CPT corpus document with sufficient length to keep.\n")
    ensure_dataset("my_cpt_ds", 1, data_root=tmp_path, source_path=src)

    p1 = resolve_corpus_path("astradata:my_cpt_ds@1", data_root=tmp_path)
    p2 = resolve_corpus_path("", dataset_id="my_cpt_ds", dataset_rev=1, data_root=tmp_path)
    assert p1 == p2
    assert p1.is_file()
    assert p1.name == "corpus.jsonl"


def test_cpt_resume_adapter_dir_resolves_to_safetensors(tmp_path: Path):
    best_dir = tmp_path / "best"
    best_dir.mkdir()
    args = type("A", (), {
        "model": "mlx-community/gemma-3-1b-it-4bit",
        "save_dir": str(tmp_path / "out"),
        "iters": 5,
        "learning_rate": 5e-5,
        "steps_per_report": 1,
        "steps_per_eval": 5,
        "num_layers": 8,
        "lora_rank": 16,
        "lora_scale": 20.0,
        "lora_dropout": 0.0,
        "adapter": str(best_dir),
        "seed": 0,
    })()
    ns = build_cpt_lora_args(args, str(tmp_path / "_data"), 1)
    assert ns.resume_adapter_file == str(best_dir / "adapters.safetensors")


def test_cpt_wikitext_recipe_wrapper_and_eval_loss_log_fallback(tmp_path: Path):
    from unittest.mock import MagicMock
    from backend.agent.code_generator import CodeGenerator, _CPT_REMOTE_WRAPPER
    from backend.agent.code_safety_classifier import CodeSafetyClassifier
    from backend.loop.state_machine import LoopStateMachine

    ctx = CodeGenerator._build_cpt_context(
        None, "missioncpt_wt", {"task_type": "cpt", "recipe": "cpt_wikitext_v1"},
        "/Users/kewang/finetune/adapters/astra_cpt_wt_iter0",
    )
    text = _CPT_REMOTE_WRAPPER.format(**ctx)
    assert 'dataset_id="cpt_wikitext"' in text
    assert "dataset_rev=1" in text
    assert "pack_sequences=True" in text
    assert "grad_checkpoint=True" in text
    assert 'data=""' in text
    assert CodeSafetyClassifier._static_check(text).safe

    # Verify _mlx_val_loss_from_log scrapes the lowest Val loss from sandbox.log
    log_file = tmp_path / "sandbox.log"
    log_file.write_text(
        "Iter 1: Val loss 3.450, Val took 0.2s\n"
        "Iter 10: Val loss 2.125, Val took 0.2s\n"
        "Iter 20: Val loss 2.310, Val took 0.2s\n",
        encoding="utf-8",
    )
    sm = LoopStateMachine.__new__(LoopStateMachine)
    sm._sandbox = MagicMock()
    sm._sandbox.get_log_path.return_value = str(log_file)
    assert sm._mlx_val_loss_from_log("missioncpt_wt") == 2.125


def test_cpt_cli_falls_back_to_platform_parser_when_plugin_rejects_cpt(monkeypatch):
    import types
    from astrapretrain import cli as pretrain_cli

    captured = {}

    class _PluginWithoutCpt:
        def parse_args(self, cmd, rest):
            raise ValueError(f"unsupported command: {cmd}")

    monkeypatch.setattr(pretrain_cli, "load_use_case", lambda _name: _PluginWithoutCpt())
    monkeypatch.setattr(
        "astrapretrain.train_cpt.run_cpt_train",
        lambda args: captured.setdefault("args", args),
    )
    pretrain_cli.main(["cpt", "--use-case", "fake_plugin", "--iters", "2", "--pack-sequences"])
    assert captured["args"].iters == 2
    assert captured["args"].pack_sequences is True
    assert captured["args"].use_case == ""


def test_cpt_smoke_iters_not_clamped_up_to_pivot_floor():
    """Recipe-seeded plan_hp matching recipe YAML (iters=1) must not be clamped up to 50."""
    from backend.agent.code_generator import _resolve_hyperparams

    hp = _resolve_hyperparams("cpt_smoke_v1", {"iters": 1})
    assert hp["iters"] == 1
    # Explicit out-of-range pivot override (not matching recipe YAML) still clamps.
    hp_pivoted = _resolve_hyperparams("cpt_smoke_v1", {"iters": 10})
    assert hp_pivoted["iters"] == 50


def test_cpt_lora_args_includes_trust_remote_code_and_config_defaults(monkeypatch):
    """mlx-lm >= 0.32 reads args.trust_remote_code directly and may add CONFIG_DEFAULTS keys."""
    import sys
    import types

    fake_lora = types.ModuleType("mlx_lm.lora")
    fake_lora.CONFIG_DEFAULTS = {
        "trust_remote_code": False,
        "future_mlx_flag": "default_val",
    }
    fake_mlx_lm = types.ModuleType("mlx_lm")
    fake_mlx_lm.lora = fake_lora
    monkeypatch.setitem(sys.modules, "mlx_lm", fake_mlx_lm)
    monkeypatch.setitem(sys.modules, "mlx_lm.lora", fake_lora)

    args = type("A", (), {
        "model": "mlx-community/gemma-4-e2b-it-4bit",
        "save_dir": "/tmp/cpt",
        "iters": 2,
        "learning_rate": 1e-4,
        "steps_per_report": 1,
        "steps_per_eval": 1,
        "num_layers": 4,
        "lora_rank": 8,
        "lora_scale": 20.0,
        "lora_dropout": 0.0,
        "adapter": "",
        "seed": 0,
    })()
    ns = build_cpt_lora_args(args, "/tmp/cpt/_data", 1)
    assert ns.trust_remote_code is False
    assert ns.future_mlx_flag == "default_val"


def test_cpt_tee_and_state_machine_parse_mlx_032_rich_trainui(tmp_path: Path):
    """mlx-lm >= 0.32 Rich TrainUI ANSI lines must populate val_losses, emit canonical lines, and scrape cleanly."""
    import io
    from unittest.mock import MagicMock
    from astrapretrain.train_cpt import _TeeValLossWriter, select_best_checkpoint
    from backend.loop.state_machine import (
        LoopStateMachine,
        _MLX_TRAIN_LOSS_RE,
        _MLX_VAL_LOSS_RE,
        _ANSI_ESCAPE_RE,
        _extract_mlx_step_loss,
        filter_sandbox_log_lines,
    )

    rich_lines = (
        "\x1b[2K\x1b[1A  \x1b[1;34mtrain\x1b[0m \x1b[34m██████████\x1b[0m\x1b[38;2;128;128;128m░░░░░\x1b[0m  50% · 10/20\n"
        "  \x1b[38;2;128;128;128m  10\x1b[0m    \x1b[1;32m2.310 ▼\x1b[0m    \x1b[1m1,240\x1b[0m    \x1b[38;2;128;128;128m  4.2k\x1b[0m\n"
        "  \x1b[38;2;128;128;128m  10\x1b[0m    \x1b[1;35mval\x1b[0m \x1b[1m2.400\x1b[0m    \x1b[38;2;128;128;128m0.92s\x1b[0m\n"
        "  \x1b[38;2;128;128;128m  20\x1b[0m    \x1b[1;33m2.450 ▲\x1b[0m    \x1b[1m1,180\x1b[0m    \x1b[38;2;128;128;128m  8.4k\x1b[0m\n"
        "  \x1b[38;2;128;128;128m  20\x1b[0m    \x1b[1;35mval\x1b[0m \x1b[1m1.725\x1b[0m    \x1b[38;2;128;128;128m1.05s\x1b[0m\n"
    )
    sink = io.StringIO()
    tee = _TeeValLossWriter(sink)
    tee.write(rich_lines)
    tee.flush()

    assert tee.val_losses == [(10, 2.4), (20, 1.725)]
    out = sink.getvalue()
    assert "Iter 10: Train loss 2.310" in out
    assert "Iter 10: Val loss 2.400, Val took 0.92s" in out
    assert "Iter 20: Train loss 2.450" in out
    assert "Iter 20: Val loss 1.725, Val took 1.05s" in out

    (tmp_path / "0000010_adapters.safetensors").write_text("iter10")
    (tmp_path / "0000020_adapters.safetensors").write_text("iter20")
    (tmp_path / "adapters.safetensors").write_text("final")
    best_dir, best_iter, best_loss = select_best_checkpoint(str(tmp_path), tee.val_losses)
    assert best_iter == 20
    assert best_loss == 1.725
    assert (Path(best_dir) / "adapters.safetensors").read_text() == "iter20"

    # Direct raw Rich log (without _TeeValLossWriter) also scrapes cleanly in LoopStateMachine.
    log_file = tmp_path / "sandbox.log"
    log_file.write_text(rich_lines, encoding="utf-8")
    sm = LoopStateMachine.__new__(LoopStateMachine)
    sm._sandbox = MagicMock()
    sm._sandbox.get_log_path.return_value = str(log_file)
    assert sm._mlx_val_loss_from_log("mission_rich") == 1.725

    clean = _ANSI_ESCAPE_RE.sub("", rich_lines)
    trains = [_extract_mlx_step_loss(m) for m in _MLX_TRAIN_LOSS_RE.finditer(clean)]
    vals = [_extract_mlx_step_loss(m) for m in _MLX_VAL_LOSS_RE.finditer(clean)]
    assert trains == [(10, 2.31), (20, 2.45)]
    assert vals == [(10, 2.4), (20, 1.725)]

    # Rich SquareBar progress lines and cursor-control ANSI escapes are filtered from Event Stream logs.
    filtered = filter_sandbox_log_lines(rich_lines)
    assert not any("████" in ln for ln in filtered)
    assert not any("\x1b[" in ln for ln in filtered)
