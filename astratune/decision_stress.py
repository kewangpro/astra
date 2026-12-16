"""Eval-only decision stress slices.

Generated from frozen test ids. These rows are never added to train or cal.
``normalize_decision_case`` rejects duplicate options, so clone rows use
``load_stress_case`` instead.
"""
from __future__ import annotations

import random
from typing import Iterable, Mapping, Sequence

ABSTAIN_OPTION = "None of the above"
STRESS_SEED = 20261215


def load_stress_case(raw: Mapping) -> dict:
    """Stress-only loader. Allows a duplicated distractor option."""
    case_id = str(raw.get("id") or "").strip()
    if not case_id:
        raise ValueError("stress case missing id")
    options = [str(o) for o in (raw.get("options") or [])]
    if not options or any(not o.strip() for o in options):
        raise ValueError(f"stress case {case_id}: options must be non-empty strings")
    label = str(raw.get("label") or "")
    if label not in options:
        raise ValueError(f"stress case {case_id}: label {label!r} not in options")
    out = {
        "id": case_id,
        "primitive": str(raw.get("primitive") or "choice"),
        "context": str(raw.get("context") or ""),
        "question": str(raw.get("question") or ""),
        "options": options,
        "label": label,
        "stress": str(raw.get("stress") or ""),
    }
    if raw.get("source"):
        out["source"] = str(raw["source"])
    return out


def permute_case(case: Mapping, *, seed: int = STRESS_SEED) -> dict:
    """Same label, shuffled option order."""
    options = list(case["options"])
    rng = random.Random(f"{seed}:{case['id']}:perm")
    rng.shuffle(options)
    if options == list(case["options"]) and len(options) > 1:
        options = options[1:] + options[:1]
    out = dict(case)
    out["id"] = f"{case['id']}::perm"
    out["options"] = options
    out["label"] = case["label"]
    out["stress"] = "permutation"
    return load_stress_case(out)


def clone_case(case: Mapping) -> dict:
    """Duplicate one distractor. Label stays the original option."""
    options = list(case["options"])
    label = case["label"]
    distractors = [o for o in options if o != label]
    clone = distractors[0] if distractors else label
    out = dict(case)
    out["id"] = f"{case['id']}::clone"
    out["options"] = options + [clone]
    out["label"] = label
    out["stress"] = "clone"
    return load_stress_case(out)


def sink_case(case: Mapping) -> dict:
    """Insufficient evidence: abstain option, or a Noul with no context."""
    out = dict(case)
    out["id"] = f"{case['id']}::sink"
    out["stress"] = "sink"
    primitive = str(case.get("primitive") or "choice")
    if primitive == "noul":
        out["context"] = ""
        out["question"] = case.get("question") or ""
        out["options"] = list(case["options"])
        out["label"] = case["label"]
        return load_stress_case(out)
    options = list(case["options"])
    if ABSTAIN_OPTION not in options:
        options.append(ABSTAIN_OPTION)
    out["context"] = ""
    out["options"] = options
    out["label"] = ABSTAIN_OPTION
    out["primitive"] = "choice"
    return load_stress_case(out)


def build_stress_slices(test_cases: Sequence[Mapping]) -> dict[str, list[dict]]:
    return {
        "permutation": [permute_case(c) for c in test_cases],
        "clone": [clone_case(c) for c in test_cases],
        "sink": [sink_case(c) for c in test_cases],
    }


def stress_ids(slices: Mapping[str, Iterable[Mapping]]) -> set[str]:
    ids: set[str] = set()
    for rows in slices.values():
        for row in rows:
            ids.add(str(row["id"]))
    return ids
