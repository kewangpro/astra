"""First-class RPT prefix-accuracy suite (``suite_id=rpt_prefix``).

Beyond stdout regex parsing: accepts structured ``report=`` / ``cases=`` with
byte-exact token-boundary prefix rewards matching AstraPreTrain RPT.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from astraeval.protocol import SuiteResult

_REWARD_RATE_RE = re.compile(
    r"Reward rate:\s*([0-9.]+)%\s*\((\d+)/(\d+)\)",
    re.IGNORECASE,
)
_CEILING_V1 = {"reward_rate": 1.0}


def prefix_match(prediction: str, expected: str) -> bool:
    """Byte-exact match after stripping optional ``<prediction>`` wrappers."""
    pred = (prediction or "").strip()
    exp = (expected or "").strip()
    m = re.search(r"<prediction>(.*?)</prediction>", pred, re.DOTALL | re.IGNORECASE)
    if m:
        pred = (m.group(1) or "").strip()
    return pred == exp


class RptPrefixSuite:
    suite_id = "rpt_prefix"
    suite_rev = 1
    primary_metric = "reward_rate"
    ceiling: Dict[str, float] = dict(_CEILING_V1)

    def __init__(
        self,
        suite_rev: int = 1,
        ceiling: Optional[Dict[str, float]] = None,
    ) -> None:
        self.suite_rev = int(suite_rev)
        self.ceiling = dict(ceiling or _CEILING_V1)

    def run(self, ckpt: Any, **kwargs: Any) -> SuiteResult:
        report = kwargs.get("report")
        if isinstance(report, dict):
            return self._from_report(report)
        if isinstance(ckpt, dict) and ("primary" in ckpt or "reward_rate" in ckpt):
            return self._from_report(ckpt)

        stdout = kwargs.get("stdout") or kwargs.get("log_text") or ""
        if stdout:
            m = _REWARD_RATE_RE.search(stdout)
            if m:
                rate = float(m.group(1)) / 100.0
                n_ok, n_tot = int(m.group(2)), int(m.group(3))
                return SuiteResult(
                    primary=rate,
                    primary_metric=self.primary_metric,
                    case_ids=[],
                    diagnostics={"n_ok": n_ok, "n_total": n_tot, "source": "stdout_regex"},
                    suite_id=self.suite_id,
                    suite_rev=self.suite_rev,
                )

        cases: List[dict] = list(kwargs.get("cases") or [])
        infer = kwargs.get("infer_fn")
        if cases and callable(infer):
            failed: List[str] = []
            n_ok = 0
            for case in cases:
                pred = str(infer(str(case.get("prompt") or case.get("prefix") or "")) or "")
                expected = str(case.get("expected") or case.get("continuation") or "")
                ok = prefix_match(pred, expected)
                if ok:
                    n_ok += 1
                else:
                    failed.append(str(case.get("id") or f"case_{len(failed)}"))
            n_tot = max(1, len(cases))
            return SuiteResult(
                primary=n_ok / n_tot,
                primary_metric=self.primary_metric,
                case_ids=failed,
                diagnostics={"n_ok": n_ok, "n_total": n_tot, "source": "cases"},
                suite_id=self.suite_id,
                suite_rev=self.suite_rev,
            )

        raise ValueError(
            "RptPrefixSuite requires report=, stdout/log_text, or cases=+infer_fn"
        )

    def _from_report(self, report: dict) -> SuiteResult:
        primary = float(report.get("primary", report.get("reward_rate", 0.0)))
        return SuiteResult(
            primary=primary,
            primary_metric=self.primary_metric,
            case_ids=list(report.get("case_ids") or report.get("failed_case_ids") or []),
            diagnostics=dict(report.get("diagnostics") or {}),
            suite_id=self.suite_id,
            suite_rev=self.suite_rev,
        )
