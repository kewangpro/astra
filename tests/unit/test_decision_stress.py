"""D4: eval-only permutation, clone, and insufficient-evidence slices."""
from __future__ import annotations

import pytest

from astraeval.suites.decision_calib import DecisionCalibSuite
from astratune.decision_stress import (
    ABSTAIN_OPTION,
    build_stress_slices,
    clone_case,
    load_stress_case,
    permute_case,
    sink_case,
)


def _choice() -> dict:
    return {
        "id": "route_calendar",
        "primitive": "choice",
        "context": "schedule a meeting",
        "question": "Which skill?",
        "options": ["Calendar", "Email", "Travel Planning"],
        "label": "Calendar",
        "source": "ensemble_routing",
    }


def test_permutation_preserves_label_and_changes_order():
    case = _choice()
    perm = permute_case(case)
    assert perm["label"] == case["label"]
    assert sorted(perm["options"]) == sorted(case["options"])
    assert perm["options"] != case["options"]
    assert perm["id"].endswith("::perm")


def test_clone_loader_allows_duplicate_distractor():
    cloned = clone_case(_choice())
    assert cloned["label"] == "Calendar"
    assert cloned["options"].count("Email") == 2 or cloned["options"].count("Travel Planning") == 2
    assert len(cloned["options"]) == len(_choice()["options"]) + 1
    # The product normalizer rejects duplicates; the stress loader must not.
    import importlib.util
    path = (
        "/Users/kewang/PyProjects/ensemble/packages/ensemble_ai/src/"
        "ensemble_ai/kernel/decision_prompt.py"
    )
    spec = importlib.util.spec_from_file_location("decision_prompt", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    with pytest.raises(ValueError, match="duplicate"):
        mod.normalize_decision_case(cloned)


def test_clone_loader_accepts_row_normalize_would_reject():
    raw = {
        "id": "dup",
        "primitive": "choice",
        "context": "x",
        "question": "q",
        "options": ["Calendar", "Email", "Email"],
        "label": "Calendar",
        "stress": "clone",
    }
    loaded = load_stress_case(raw)
    assert loaded["options"] == ["Calendar", "Email", "Email"]


def test_sink_adds_abstain_option():
    sink = sink_case(_choice())
    assert ABSTAIN_OPTION in sink["options"]
    assert sink["label"] == ABSTAIN_OPTION
    assert sink["context"] == ""


def test_noul_sink_clears_context_and_keeps_yes_no():
    noul = {
        "id": "boolq_1",
        "primitive": "noul",
        "context": "supported claim",
        "question": "Is it true?",
        "options": ["Yes", "No"],
        "label": "Yes",
        "source": "boolq",
    }
    sink = sink_case(noul)
    assert sink["context"] == ""
    assert sink["options"] == ["Yes", "No"]
    assert sink["label"] == "Yes"


def test_stress_ids_are_derived_from_test_only():
    test = [_choice()]
    slices = build_stress_slices(test)
    ids = {row["id"] for rows in slices.values() for row in rows}
    assert ids == {
        "route_calendar::perm",
        "route_calendar::clone",
        "route_calendar::sink",
    }
    assert "route_calendar" not in ids


def test_suite_stamps_stress_diagnostics_and_keeps_post_t_brier():
    stdout = """
Temperature: 1.2500
Pass rate: 80.0% (8/10)
Brier: 0.2000 (post-T test)
ECE: 0.0500 (post-T test)
NLL: 0.4000 (post-T test)
=== Stress slices (eval only) ===
Pass rate: 10.0% (1/10)
Brier: 1.4000 (stress sink)
ECE: 0.4000 (stress sink)
NLL: 2.0000 (stress sink)
Stress sink: Brier 1.4000 accuracy 10.0% n=10
"""
    result = DecisionCalibSuite().run(None, stdout=stdout)
    assert result.primary == pytest.approx(0.20)
    assert result.diagnostics["ece"] == pytest.approx(0.05)
    assert result.diagnostics["stress_sink_brier"] == pytest.approx(1.4)
    assert result.diagnostics["stress_sink_accuracy"] == pytest.approx(0.10)
