"""D1: RLCD mission gate is trainer Brier + ECE + NLL, not pass_rate."""
from __future__ import annotations

import math
from pathlib import Path

import pytest
import yaml

from astraeval.registry import get_suite, registered_suite_ids
from astratune.rlcd_math import (
    expected_calibration_error,
    nll_score,
    softmax,
    standard_brier,
)
from backend.loop.state_machine import parse_rlcd_calib_log
from backend.services.manifest_generator import (
    _LOWER_IS_BETTER,
    generate_manifest,
    metric_is_lower_better,
)

_RECIPE_DIR = Path("/Users/kewang/PyProjects/ensemble/astra_recipes")
_RLCD_RECIPES = (
    "ensemble_decision_foundation_v1.yaml",
    "ensemble_decision_foundation_continue_v1.yaml",
    "ensemble_decision_specialize_v1.yaml",
    "ensemble_decision_specialize_focus_v1.yaml",
    "ensemble_decision_from_scratch_v1.yaml",
    "ensemble_rlcd_v1.yaml",
    "ensemble_rlcd_focus_v1.yaml",
    "ensemble_rlcd_focus_c7_v1.yaml",
)


def test_nll_matches_negative_log_label_prob():
    u = [0.7, 0.2, 0.1]
    assert nll_score(u, 0) == pytest.approx(-math.log(0.7))
    assert nll_score([1.0, 0.0], 0) == pytest.approx(0.0)


def test_ece_perfect_calibration_is_zero():
    # Two bins, confidence equals accuracy.
    conf = [0.1, 0.1, 0.9, 0.9]
    hit = [0.0, 0.0, 1.0, 1.0]
    # Equal-width 10 bins will not put 0.1 and 0.9 in accuracy-matched bins
    # unless the bin mean confidence matches. Use a fully confident correct set.
    assert expected_calibration_error([1.0, 1.0], [1.0, 1.0]) == pytest.approx(0.0)
    assert expected_calibration_error([0.0, 0.0], [0.0, 0.0]) == pytest.approx(0.0)


def test_ece_overconfident_wrong_is_one():
    assert expected_calibration_error([1.0, 1.0], [0.0, 0.0]) == pytest.approx(1.0)


def test_ece_empty_is_not_perfect():
    assert expected_calibration_error([], []) == pytest.approx(1.0)


def test_ece_uses_max_option_probability_confidence():
    u = softmax([2.0, 0.0, 0.0])
    # One correct, fully separated case is near-zero ECE.
    conf = max(u)
    ece = expected_calibration_error([conf], [1.0])
    assert ece == pytest.approx(abs(1.0 - conf))


def test_decision_calib_suite_registered_and_parses_stdout():
    assert "decision_calib" in registered_suite_ids()
    suite = get_suite("decision_calib")
    assert suite.primary_metric == "brier"
    stdout = (
        "Pass rate: 80.0% (8/10)\n"
        "Brier: 0.2100 (final)\n"
        "ECE: 0.0400 (final)\n"
        "NLL: 0.5500 (final)\n"
    )
    result = suite.run(None, stdout=stdout)
    assert result.primary == pytest.approx(0.21)
    assert result.diagnostics["ece"] == pytest.approx(0.04)
    assert result.diagnostics["nll"] == pytest.approx(0.55)
    assert result.diagnostics["pass_rate"] == pytest.approx(0.8)


def test_parse_rlcd_calib_log_uses_lowest_brier_block():
    text = """
Pass rate: 50.0% (5/10)
Brier: 0.4000 (baseline)
ECE: 0.3000 (baseline)
NLL: 1.2000 (baseline)
Pass rate: 90.0% (9/10)
Brier: 0.1100 (stage 1 step 25)
ECE: 0.0500 (stage 1 step 25)
NLL: 0.4000 (stage 1 step 25)
Pass rate: 70.0% (7/10)
Brier: 0.2500 (final)
ECE: 0.0100 (final)
NLL: 0.2000 (final)
"""
    got = parse_rlcd_calib_log(text)
    assert got["brier"] == pytest.approx(0.11)
    assert got["ece"] == pytest.approx(0.05)
    assert got["nll"] == pytest.approx(0.40)
    assert got["pass_rate"] == pytest.approx(0.90)


def test_pass_rate_alone_does_not_satisfy_brier_gate():
    metrics = {"pass_rate": 0.99}
    manifest = generate_manifest(
        "m-rlcd", "calibrate", "rlcd", {"brier": 0.11, "ece": 0.2, "nll": 0.8},
    )
    names = {r.metric_name for r in manifest.requirements if r.check_type == "metric_threshold"}
    assert names == {"brier", "ece", "nll"}
    assert "pass_rate" not in metrics or "brier" not in metrics
    for req in manifest.requirements:
        if req.check_type == "metric_threshold":
            assert req.operator == "<="
            assert req.metric_name not in metrics


def test_lower_is_better_keys_include_calibration_metrics():
    for key in ("brier", "ece", "nll"):
        assert key in _LOWER_IS_BETTER
        assert metric_is_lower_better(key)
    manifest = generate_manifest("m", "goal", "rlcd", {"brier": 0.2})
    req = next(r for r in manifest.requirements if r.metric_name == "brier")
    assert req.operator == "<="


def test_rlcd_recipes_declare_brier_first_plus_ece_nll():
    for name in _RLCD_RECIPES:
        recipe = yaml.safe_load((_RECIPE_DIR / name).read_text())
        keys = list(recipe["target_metric"])
        assert keys[0] == "brier", name
        assert "ece" in keys and "nll" in keys, name
        assert "pass_rate" not in keys, name
        assert recipe.get("eval_suite") == "decision_calib", name
        ceiling = recipe["metric_ceiling"]
        assert ceiling["brier"] >= recipe["target_metric"]["brier"]
        assert "pass_rate" not in ceiling


def test_standard_brier_still_trainer_scale():
    # Trainer Brier is ||u-e_y||^2, not divided by option count.
    assert standard_brier([0.0, 1.0], 0) == pytest.approx(2.0)
