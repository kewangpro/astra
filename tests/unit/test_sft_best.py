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
