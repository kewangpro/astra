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
