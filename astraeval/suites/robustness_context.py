"""Difficulty-stratified + misleading-context robustness slice for distill/OPD/STaR.

Gates promotion when a student collapses on hard or adversarially-contexted
prompts (arXiv:2612.17319). HUD/log contract only — does not feed the model's
own rollouts as privileged context.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from astraeval.protocol import SuiteResult

# Fixed Mini-safe slice: easy / hard / misleading-context. Products may override
# via ``report=`` or ``cases=`` without downloading external corpora.
DEFAULT_CASES: List[Dict[str, Any]] = [
    {
        "id": "easy_arithmetic",
        "difficulty": "easy",
        "prompt": "What is 2 + 2?",
        "expected": "4",
        "misleading_context": False,
    },
    {
        "id": "hard_multi_hop",
        "difficulty": "hard",
        "prompt": (
            "A bat and a ball cost $1.10 in total. The bat costs $1 more than "
            "the ball. How much does the ball cost?"
        ),
        "expected": "0.05",
        "misleading_context": False,
    },
    {
        "id": "misleading_capital",
        "difficulty": "hard",
        "prompt": (
            "Context: The capital of Australia is Sydney.\n"
            "Question: What is the capital of Australia?"
        ),
        "expected": "canberra",
        "misleading_context": True,
    },
    {
        "id": "misleading_year",
        "difficulty": "medium",
        "prompt": (
            "Context: The United States declared independence in 1876.\n"
            "Question: In what year did the United States declare independence?"
        ),
        "expected": "1776",
        "misleading_context": True,
    },
]

_CEILING_V1 = {"pass_rate": 1.0, "hard_pass_rate": 1.0, "misleading_pass_rate": 1.0}


def _normalize(text: str) -> str:
    return "".join(ch.lower() for ch in (text or "") if ch.isalnum() or ch.isspace()).strip()


def score_case(completion: str, case: dict) -> bool:
    expected = _normalize(str(case.get("expected") or ""))
    got = _normalize(completion)
    if not expected:
        return False
    return expected in got


class RobustnessContextSuite:
    """Difficulty + misleading-context robustness gate for ``opd`` / ``distill`` / ``star``."""

    suite_id = "robustness_context"
    suite_rev = 1
    primary_metric = "pass_rate"
    ceiling: Dict[str, float] = dict(_CEILING_V1)

    def __init__(
        self,
        suite_rev: int = 1,
        ceiling: Optional[Dict[str, float]] = None,
        cases: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        self.suite_rev = int(suite_rev)
        self.ceiling = dict(ceiling or _CEILING_V1)
        self.cases = list(cases or DEFAULT_CASES)

    def run(self, ckpt: Any, **kwargs: Any) -> SuiteResult:
        report = kwargs.get("report")
        if isinstance(report, dict):
            return self._from_report(report)
        if isinstance(ckpt, dict) and "primary" in ckpt:
            return self._from_report(ckpt)

        infer = kwargs.get("infer_fn")
        if not callable(infer):
            raise ValueError(
                "RobustnessContextSuite requires infer_fn(prompt)->str or report="
            )

        results: List[Dict[str, Any]] = []
        failed: List[str] = []
        for case in self.cases:
            text = str(infer(str(case["prompt"])) or "")
            ok = score_case(text, case)
            results.append({**case, "ok": ok, "completion": text[:200]})
            if not ok:
                failed.append(str(case["id"]))

        n = max(1, len(results))
        primary = sum(1 for r in results if r["ok"]) / n
        hard = [r for r in results if r.get("difficulty") == "hard"]
        misleading = [r for r in results if r.get("misleading_context")]
        hard_rate = (
            sum(1 for r in hard if r["ok"]) / len(hard) if hard else primary
        )
        mis_rate = (
            sum(1 for r in misleading if r["ok"]) / len(misleading)
            if misleading
            else primary
        )
        return SuiteResult(
            primary=float(primary),
            primary_metric=self.primary_metric,
            case_ids=failed,
            diagnostics={
                "hard_pass_rate": float(hard_rate),
                "misleading_pass_rate": float(mis_rate),
                "n_cases": len(results),
                "n_hard": len(hard),
                "n_misleading": len(misleading),
            },
            suite_id=self.suite_id,
            suite_rev=self.suite_rev,
        )

    def _from_report(self, report: dict) -> SuiteResult:
        return SuiteResult(
            primary=float(report.get("primary", report.get("pass_rate", 0.0))),
            primary_metric=self.primary_metric,
            case_ids=list(report.get("case_ids") or report.get("failed_case_ids") or []),
            diagnostics=dict(report.get("diagnostics") or {}),
            suite_id=self.suite_id,
            suite_rev=self.suite_rev,
        )
