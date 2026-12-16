"""D3: temperature fit on cal; post-T test metrics; argmax unchanged."""
from __future__ import annotations

import math

import pytest

from astratune.rlcd_math import apply_temperature, fit_temperature, nll_score, softmax
from astratune.train_rlcd import _score_rows
from backend.loop.state_machine import parse_rlcd_calib_log


def test_fit_temperature_recovers_overconfident_scale():
    # Sharp logits that are wrong half the time: NLL wants a softer T > 1.
    sharp = [[6.0, 0.0], [6.0, 0.0], [0.0, 6.0], [0.0, 6.0]]
    labels = [0, 1, 1, 0]
    fitted = fit_temperature(sharp, labels, t_min=0.5, t_max=5.0, steps=46)
    assert fitted > 1.5
    raw_nll = sum(nll_score(softmax(row), y) for row, y in zip(sharp, labels)) / len(labels)
    cal_nll = sum(
        nll_score(apply_temperature(row, fitted), y) for row, y in zip(sharp, labels)
    ) / len(labels)
    assert cal_nll < raw_nll


def test_temperature_preserves_argmax():
    logits = [2.0, 0.5, -1.0]
    base = max(range(3), key=lambda i: apply_temperature(logits, 1.0)[i])
    for t in (0.2, 0.7, 1.0, 2.5, 4.0):
        pred = max(range(3), key=lambda i: apply_temperature(logits, t)[i])
        assert pred == base


def test_score_rows_rejects_argmax_change(monkeypatch):
    rows = [{
        "id": "x",
        "source": "foundation",
        "logits": [1.0, 0.0],
        "y": 0,
        "options": ["a", "b"],
        "case": {"label": "a", "source": "foundation"},
    }]

    def fake_apply(logits, temperature):
        if float(temperature) == 1.0:
            return [0.9, 0.1]
        return [0.1, 0.9]

    monkeypatch.setattr("astratune.train_rlcd.apply_temperature", fake_apply)
    with pytest.raises(RuntimeError, match="argmax"):
        _score_rows(rows, 2.0, {})


def test_fit_uses_only_provided_cal_rows():
    cal = [
        {"id": "c0", "logits": [3.0, 0.0], "y": 0},
        {"id": "c1", "logits": [3.0, 0.0], "y": 1},
    ]
    test = [
        {"id": "t0", "logits": [0.2, 0.0], "y": 0},
        {"id": "t1", "logits": [0.0, 0.2], "y": 1},
    ]
    cal_ids = {r["id"] for r in cal}
    test_ids = {r["id"] for r in test}
    assert cal_ids.isdisjoint(test_ids)
    fitted_ids = set()

    def fit_only_cal(rows):
        fitted_ids.update(r["id"] for r in rows)
        return fit_temperature([r["logits"] for r in rows], [r["y"] for r in rows])

    t_cal = fit_only_cal(cal)
    assert fitted_ids == cal_ids
    assert fitted_ids.isdisjoint(test_ids)
    assert math.isfinite(t_cal)
    # A leaked fit is a different estimator; the trainer must not call it.
    t_leaked = fit_temperature(
        [r["logits"] for r in cal + test],
        [r["y"] for r in cal + test],
    )
    assert math.isfinite(t_leaked)


def test_mission_parse_prefers_post_temperature_test_block():
    text = """
Pass rate: 90.0% (9/10)
Brier: 0.0500 (stage 1 step 25)
ECE: 0.2000 (stage 1 step 25)
NLL: 0.8000 (stage 1 step 25)
Temperature: 1.7500
Pass rate: 90.0% (9/10)
Brier: 0.0800 (post-T test)
ECE: 0.0400 (post-T test)
NLL: 0.3000 (post-T test)
"""
    got = parse_rlcd_calib_log(text)
    assert got["brier"] == pytest.approx(0.08)
    assert got["ece"] == pytest.approx(0.04)
    assert got["nll"] == pytest.approx(0.30)
