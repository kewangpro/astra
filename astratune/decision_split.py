"""Frozen decision train / cal / test split.

Stratify by ``source`` + ``primitive``. The seed is a constant, not the
mission id, so the same JSONL always yields the same ids. Calibration rows
never train. Focus ids may up-weight train only; they are not moved out of
cal or test.
"""
from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path
from typing import Iterable, Mapping, Sequence

DECISION_SPLIT_SEED = 20261215
TRAIN_FRACTION = 0.70
CAL_FRACTION = 0.15


def dedupe_cases(cases: Sequence[Mapping]) -> list[dict]:
    """Keep the first row for each id. Rows without an id are dropped."""
    seen: set[str] = set()
    out: list[dict] = []
    for case in cases:
        cid = str(case.get("id") or "").strip()
        if not cid or cid in seen:
            continue
        seen.add(cid)
        out.append(dict(case))
    return out


def _stratum(case: Mapping) -> str:
    source = str(case.get("source") or "unknown")
    primitive = str(case.get("primitive") or "unknown")
    return f"{source}\t{primitive}"


def _take_counts(n: int) -> tuple[int, int, int]:
    """Return (n_train, n_cal, n_test) for a stratum of size n."""
    if n <= 0:
        return 0, 0, 0
    if n == 1:
        return 1, 0, 0
    if n == 2:
        return 1, 0, 1
    n_cal = max(1, int(round(n * CAL_FRACTION)))
    n_test = max(1, int(round(n * (1.0 - TRAIN_FRACTION - CAL_FRACTION))))
    if n_cal + n_test >= n:
        n_cal = 1
        n_test = 1
    n_train = n - n_cal - n_test
    return n_train, n_cal, n_test


def split_decision_cases(
    cases: Sequence[Mapping],
    *,
    seed: int = DECISION_SPLIT_SEED,
    blocked_holdout_ids: Iterable[str] | None = None,
) -> dict[str, list[dict]]:
    """Three-way frozen split. ``blocked_holdout_ids`` stay in train."""
    pool = dedupe_cases(cases)
    blocked = {str(x) for x in (blocked_holdout_ids or []) if str(x)}
    forced_train = [c for c in pool if c["id"] in blocked]
    free = [c for c in pool if c["id"] not in blocked]

    strata: dict[str, list[dict]] = {}
    for case in free:
        strata.setdefault(_stratum(case), []).append(case)

    train: list[dict] = list(forced_train)
    cal: list[dict] = []
    test: list[dict] = []
    rng = random.Random(int(seed))
    for key in sorted(strata):
        group = sorted(strata[key], key=lambda c: str(c["id"]))
        rng.shuffle(group)
        n_train, n_cal, n_test = _take_counts(len(group))
        train.extend(group[:n_train])
        cal.extend(group[n_train:n_train + n_cal])
        test.extend(group[n_train + n_cal:n_train + n_cal + n_test])
    return {"train": train, "cal": cal, "test": test}


def stratified_cap(
    cases: Sequence[Mapping],
    cap: int,
    *,
    seed: int = DECISION_SPLIT_SEED,
) -> list[dict]:
    """Stratified subsample. ``cap <= 0`` or a short list returns ``cases``."""
    rows = [dict(c) for c in cases]
    if cap <= 0 or len(rows) <= cap:
        return rows
    strata: dict[str, list[dict]] = {}
    for case in rows:
        strata.setdefault(_stratum(case), []).append(case)
    rng = random.Random(int(seed) + 1)
    # Proportional allocation, at least one from each non-empty stratum when cap allows.
    keys = sorted(strata)
    alloc = {k: 0 for k in keys}
    if cap >= len(keys):
        for k in keys:
            alloc[k] = 1
        remaining = cap - len(keys)
    else:
        remaining = cap
    weights = {k: len(strata[k]) for k in keys}
    total_w = sum(weights.values()) or 1
    # Largest remainder on the leftover slots.
    raw = {k: remaining * weights[k] / total_w for k in keys}
    for k in keys:
        add = min(len(strata[k]) - alloc[k], int(raw[k]))
        alloc[k] += max(0, add)
    leftover = cap - sum(alloc.values())
    order = sorted(keys, key=lambda k: (raw[k] - int(raw[k]), weights[k]), reverse=True)
    for k in order:
        if leftover <= 0:
            break
        room = len(strata[k]) - alloc[k]
        if room <= 0:
            continue
        alloc[k] += 1
        leftover -= 1
    picked: list[dict] = []
    for k in keys:
        group = list(strata[k])
        rng.shuffle(group)
        picked.extend(group[: alloc[k]])
    return picked


def source_counts(cases: Sequence[Mapping]) -> dict[str, int]:
    counts: Counter[str] = Counter(str(c.get("source") or "unknown") for c in cases)
    return dict(sorted(counts.items()))


def format_source_counts(cases: Sequence[Mapping]) -> str:
    counts = source_counts(cases)
    if not counts:
        return "none"
    return ", ".join(f"{name}={n}" for name, n in counts.items())


def write_split_manifest(
    save_dir: str | Path,
    split: Mapping[str, Sequence[Mapping]],
    *,
    seed: int = DECISION_SPLIT_SEED,
    eval_cases: Sequence[Mapping] | None = None,
    blocked_holdout_ids: Iterable[str] | None = None,
) -> Path:
    path = Path(save_dir) / "split_manifest.json"
    payload = {
        "seed": int(seed),
        "train_ids": [c["id"] for c in split.get("train") or []],
        "cal_ids": [c["id"] for c in split.get("cal") or []],
        "test_ids": [c["id"] for c in split.get("test") or []],
        "eval_ids": [c["id"] for c in (eval_cases if eval_cases is not None else split.get("test") or [])],
        "blocked_holdout_ids": sorted({str(x) for x in (blocked_holdout_ids or [])}),
        "source_counts": {
            name: source_counts(split.get(name) or [])
            for name in ("train", "cal", "test")
        },
    }
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return path


def load_eval_case_ids(path: str | Path) -> set[str]:
    """Ids from a live eval_cases YAML. Missing file → empty set."""
    p = Path(path)
    if not p.is_file():
        return set()
    import yaml

    raw = yaml.safe_load(p.read_text())
    rows = raw.get("cases", raw) if isinstance(raw, dict) else raw
    ids: set[str] = set()
    if not isinstance(rows, list):
        return ids
    for row in rows:
        if isinstance(row, dict) and row.get("id"):
            ids.add(str(row["id"]))
    return ids


def jsonl_ids(path: str | Path) -> set[str]:
    root = Path(path)
    if root.is_dir():
        files = sorted(root.glob("*.jsonl"))
    elif root.is_file():
        files = [root]
    else:
        return set()
    ids: set[str] = set()
    for p in files:
        for line in p.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict) and row.get("id"):
                ids.add(str(row["id"]))
    return ids
