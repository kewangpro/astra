"""Unit tests for AstraEval suites + gate + tournament seeds."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from astraeval.gate import reject_over_ceiling, should_unlock_hard_phase, suite_ceiling
from astraeval.registry import get_suite, parse_suite_ref, registered_suite_ids, tournament_seed
from astraeval.suites.gym import (
    FROZEN_FINGERPRINTS_V1,
    GYM_SPECS,
    GymSuite,
    fingerprint_spec,
    suite_eval_seeds,
    suite_id_for_env,
)
from astraeval.suites.hstu_hr10 import HstuHr10Suite
from astraeval.suites.spy_return_mae import SpyReturnMaeSuite
from astraeval.suites.routing_bare import RoutingBareEvalSuite


def test_parse_suite_ref():
    assert parse_suite_ref("hstu_hr10@2") == ("hstu_hr10", 2)
    assert parse_suite_ref("routing_bare") == ("routing_bare", 1)


def test_tournament_seed_rule():
    assert tournament_seed(0) == 2000
    assert tournament_seed(7, suite_id="rl_tournament", suite_rev=1) == 2007


def test_hstu_hr10_suite_from_dict_and_json(tmp_path: Path):
    suite = HstuHr10Suite(suite_rev=1)
    r = suite.run({"hr_at_10": 0.12, "ndcg_at_10": 0.08})
    assert r.primary == pytest.approx(0.12)
    assert r.primary_metric == "hr_at_10"
    assert r.case_ids == []
    assert r.population_fingerprint

    side = tmp_path / "metrics.json"
    side.write_text(json.dumps({"hr_at_10": 0.09}))
    r2 = suite.run(side)
    assert r2.primary == pytest.approx(0.09)


def test_spy_return_mae_suite_from_dict_and_json(tmp_path: Path):
    suite = SpyReturnMaeSuite(suite_rev=1)
    r = suite.run({"mae": 0.0067, "mae_ratio": 0.68, "naive_mae": 0.0098})
    assert r.primary == pytest.approx(0.0067)
    assert r.primary_metric == "mae"
    assert r.diagnostics["mae_ratio"] == pytest.approx(0.68)
    assert r.case_ids == []

    side = tmp_path / "metrics.json"
    side.write_text(json.dumps({"mae": 0.0071, "mae_ratio": 0.9}))
    r2 = suite.run(side)
    assert r2.primary == pytest.approx(0.0071)
    cap = suite_ceiling("spy_return_mae@1")
    assert cap["mae"] == pytest.approx(0.012)
    assert "spy_return_mae" in registered_suite_ids()


def test_routing_bare_suite_from_report():
    suite = RoutingBareEvalSuite(suite_rev=5)
    r = suite.run(
        None,
        report={
            "primary": 0.81,
            "case_ids": ["route_x", "route_y"],
            "frozen_clock": "2026-11-14T00:00:00Z",
            "case_population": ["route_x", "route_y", "route_z"],
        },
    )
    assert r.primary == pytest.approx(0.81)
    assert r.case_ids == ["route_x", "route_y"]
    assert r.suite_rev == 5
    assert r.population_fingerprint
    # Same population + clock → same fingerprint
    r2 = suite.run(
        None,
        report={
            "primary": 0.5,
            "case_ids": ["route_y"],
            "frozen_clock": "2026-11-14T00:00:00Z",
            "case_population": ["route_x", "route_y", "route_z"],
        },
    )
    assert r2.population_fingerprint == r.population_fingerprint


def test_suite_ceiling_and_reject():
    cap = suite_ceiling("hstu_hr10@1")
    assert cap["hr_at_10"] == pytest.approx(0.35)
    assert reject_over_ceiling({"hr_at_10": 0.05}, "hstu_hr10@1") is None
    hit = reject_over_ceiling({"hr_at_10": 0.99}, "hstu_hr10@1")
    assert hit is not None
    assert hit[0] == "hr_at_10"


def test_get_suite_unknown():
    with pytest.raises(KeyError):
        get_suite("no_such_suite")


def test_hard_phase_unlock_hint():
    assert should_unlock_hard_phase(plateau_iters=2) is False
    assert should_unlock_hard_phase(plateau_iters=3) is True


def test_gym_suites_registered_and_env_map():
    ids = set(registered_suite_ids())
    assert "snake" in ids and "rubiks_cube" in ids and "hstu_hr10" in ids
    assert suite_id_for_env("Snake-v0") == "snake"
    assert suite_id_for_env("RubiksCube-v0") == "rubiks_cube"
    assert suite_id_for_env("MinAtar-Seaquest-v0") == "minatar_seaquest"
    suite = get_suite("snake")
    assert isinstance(suite, GymSuite)
    assert suite.primary_metric == "food_eaten"
    assert suite.ceiling["food_eaten"] == pytest.approx(100.0)


def test_gym_suite_report_max_vs_mean_and_case_ids():
    snake = get_suite("snake")
    r = snake.run(
        {
            "primary": 42.0,
            "scores": [10.0, 42.0, 5.0],
            "seeds": [1000, 1001, 1002],
        }
    )
    assert r.primary == pytest.approx(42.0)
    assert r.case_ids == ["seed:1002"]
    assert r.suite_id == "snake"

    rubik = get_suite("rubiks_cube")
    r2 = rubik.run(
        {
            "primary": 0.5,
            "scores": [1.0, 0.0, 1.0, 0.0],
            "seeds": suite_eval_seeds(4),
        }
    )
    assert r2.primary == pytest.approx(0.5)
    assert r2.case_ids == ["seed:1001", "seed:1003"]
    assert "scores" in r2.diagnostics
    assert rubik.spec.aggregation == "mean"


def test_gym_suite_rev1_fingerprints_frozen():
    """Intentional suite contract changes must bump suite_rev, not silently drift."""
    assert set(FROZEN_FINGERPRINTS_V1) == set(GYM_SPECS)
    for sid, spec in GYM_SPECS.items():
        assert fingerprint_spec(spec) == FROZEN_FINGERPRINTS_V1[sid]


def test_gym_suite_ceiling_reject():
    assert suite_ceiling("snake@1")["food_eaten"] == pytest.approx(100.0)
    assert reject_over_ceiling({"food_eaten": 50}, "snake@1") is None
    hit = reject_over_ceiling({"food_eaten": 101}, "snake@1")
    assert hit is not None and hit[0] == "food_eaten"


def test_rate_metrics_include_solve_rate():
    from backend.evaluator.benchmark import _RATE_METRICS

    assert "solve_rate" in _RATE_METRICS
