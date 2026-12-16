"""D2: frozen source+primitive train/cal/test split."""
from __future__ import annotations

from astratune.decision_split import (
    DECISION_SPLIT_SEED,
    dedupe_cases,
    split_decision_cases,
    stratified_cap,
)


def _case(i: int, source: str, primitive: str = "choice") -> dict:
    return {
        "id": f"{source}_{primitive}_{i}",
        "source": source,
        "primitive": primitive,
        "options": ["a", "b"],
        "label": "a",
    }


def _pool() -> list[dict]:
    rows = []
    for i in range(20):
        rows.append(_case(i, "foundation"))
    for i in range(20):
        rows.append(_case(i, "ensemble_routing"))
    for i in range(10):
        rows.append(_case(i, "foundation", "noul"))
    return rows


def test_dedupe_keeps_first_id():
    rows = [_case(1, "foundation"), dict(_case(1, "foundation"), label="b"), _case(2, "foundation")]
    got = dedupe_cases(rows)
    assert [c["id"] for c in got] == ["foundation_choice_1", "foundation_choice_2"]
    assert got[0]["label"] == "a"


def test_splits_are_disjoint_and_cover_pool():
    split = split_decision_cases(_pool())
    train = {c["id"] for c in split["train"]}
    cal = {c["id"] for c in split["cal"]}
    test = {c["id"] for c in split["test"]}
    assert train.isdisjoint(cal)
    assert train.isdisjoint(test)
    assert cal.isdisjoint(test)
    assert train | cal | test == {c["id"] for c in _pool()}
    assert cal and test


def test_split_is_stable_for_the_same_jsonl():
    a = split_decision_cases(_pool(), seed=DECISION_SPLIT_SEED)
    b = split_decision_cases(list(reversed(_pool())), seed=DECISION_SPLIT_SEED)
    assert sorted(c["id"] for c in a["test"]) == sorted(c["id"] for c in b["test"])
    assert sorted(c["id"] for c in a["cal"]) == sorted(c["id"] for c in b["cal"])
    assert sorted(c["id"] for c in a["train"]) == sorted(c["id"] for c in b["train"])


def test_source_mix_present_in_test_when_each_source_is_large():
    split = split_decision_cases(_pool())
    sources = {c["source"] for c in split["test"]}
    assert "foundation" in sources
    assert "ensemble_routing" in sources


def test_focus_ids_are_not_moved_out_of_holdout():
    pool = _pool()
    split = split_decision_cases(pool)
    holdout = {c["id"] for c in split["cal"] + split["test"]}
    focus = next(iter(holdout))
    # A second split with the same seed keeps that focus id in holdout.
    again = split_decision_cases(pool)
    again_holdout = {c["id"] for c in again["cal"] + again["test"]}
    assert focus in again_holdout
    assert focus not in {c["id"] for c in again["train"]}


def test_blocked_live_eval_ids_stay_in_train():
    pool = _pool()
    blocked = {
        "ensemble_routing_choice_0",
        "ensemble_routing_choice_1",
        "ensemble_routing_choice_2",
    }
    split = split_decision_cases(pool, blocked_holdout_ids=blocked)
    holdout = {c["id"] for c in split["cal"] + split["test"]}
    assert blocked.isdisjoint(holdout)
    assert blocked <= {c["id"] for c in split["train"]}


def test_stratified_cap_is_not_a_prefix_and_keeps_sources():
    test = split_decision_cases(_pool())["test"]
    prefix_pool = sorted(test, key=lambda c: c["source"])
    capped = stratified_cap(prefix_pool, 6)
    assert len(capped) == 6
    assert [c["id"] for c in capped] != [c["id"] for c in prefix_pool[:6]]
    assert {c["source"] for c in capped} >= {"foundation", "ensemble_routing"}
