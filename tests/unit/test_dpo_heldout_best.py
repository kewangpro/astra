"""S3: DPO best/ follows held-out when a holdout exists."""
from __future__ import annotations

from pathlib import Path

from astratune.train_dpo import dpo_best_metric
from backend.loop.state_machine import _PASS_RATE_RE


def test_held_out_beats_higher_pool_rate():
    # Pool improved, held-out did not — selection must follow held-out.
    assert dpo_best_metric(0.90, 0.40, True) == 0.40
    assert dpo_best_metric(0.50, 0.70, True) == 0.70


def test_pool_rate_used_when_holdout_skipped():
    assert dpo_best_metric(0.81, None, False) == 0.81


def test_stdout_labels_unchanged():
    src = Path("astratune/train_dpo.py").read_text()
    assert 'print(f"Pass rate: {pass_rate:.1%}' in src
    assert 'print(f"Held-out pass rate: {held_out_pass_rate:.1%}' in src
    assert "dpo_best_metric" in src
    assert _PASS_RATE_RE.search("Held-out pass rate: 80.0% (8/10)") is None
    assert _PASS_RATE_RE.search("Pass rate: 91.7% (122/133)") is not None
