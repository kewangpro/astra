"""Decision readout calibration suite (``suite_id=decision_calib``).

Primary metric is trainer Brier ``||u - e_y||^2`` (lower is better). Recipes
also declare ECE and NLL as mission keys. Pass rate and stress slices are
diagnostics. This is the RLCD mission gate, not the product :8082 swap.
"""
from __future__ import annotations

import re
from typing import Any, Dict, Optional

from astraeval.protocol import SuiteResult

_BRIER_RE = re.compile(r"(?im)^Brier:\s*([0-9.]+)")
_ECE_RE = re.compile(r"(?im)^ECE:\s*([0-9.]+)")
_NLL_RE = re.compile(r"(?im)^NLL:\s*([0-9.]+)")
_PASS_RE = re.compile(r"(?im)^(?:Baseline\s+)?Pass rate:\s*([0-9.]+)%")
_POST_T_BRIER_RE = re.compile(r"(?im)^Brier:\s*([0-9.]+)\s*\(post-T test\)")
_STRESS_RE = re.compile(
    r"(?im)^Stress\s+(permutation|clone|sink):\s+Brier\s+([0-9.]+)\s+accuracy\s+([0-9.]+)%"
)

# Worst-plausible bars. Recipe metric_ceiling overrides these at create time.
_CEILING_V1 = {"brier": 2.0, "ece": 1.0, "nll": 20.0, "pass_rate": 1.0}


class DecisionCalibSuite:
    suite_id = "decision_calib"
    suite_rev = 1
    primary_metric = "brier"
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
        if isinstance(ckpt, dict) and ("brier" in ckpt or "primary" in ckpt):
            return self._from_report(ckpt)
        stdout = kwargs.get("stdout") or ""
        if stdout:
            return self._from_report(self._parse_stdout(str(stdout)))
        raise ValueError("DecisionCalibSuite requires report=, ckpt dict, or stdout=")

    def _parse_stdout(self, stdout: str) -> dict:
        def _last(pattern: re.Pattern) -> Optional[float]:
            hits = pattern.findall(stdout)
            return float(hits[-1]) if hits else None

        def _last_in(text: str, pattern: re.Pattern) -> Optional[float]:
            hits = pattern.findall(text)
            return float(hits[-1]) if hits else None

        gate = stdout
        marker = stdout.rfind("Temperature:")
        if marker >= 0:
            gate = stdout[marker:]
            stress_at = gate.find("=== Stress slices")
            if stress_at >= 0:
                gate = gate[:stress_at]
        post_t = _last(_POST_T_BRIER_RE)
        brier = post_t if post_t is not None else _last_in(gate, _BRIER_RE)
        ece = _last_in(gate, _ECE_RE)
        nll = _last_in(gate, _NLL_RE)
        pass_pct = _last_in(gate, _PASS_RE)
        stress = {}
        for name, brier_s, acc_s in _STRESS_RE.findall(stdout):
            stress[f"stress_{name}_brier"] = float(brier_s)
            stress[f"stress_{name}_accuracy"] = float(acc_s) / 100.0
        return {
            "brier": brier if brier is not None else 2.0,
            "ece": ece,
            "nll": nll,
            "pass_rate": None if pass_pct is None else pass_pct / 100.0,
            "diagnostics": stress,
        }

    def _from_report(self, report: dict) -> SuiteResult:
        primary = float(report.get("primary", report.get("brier", 2.0)))
        diagnostics = {
            "ece": report.get("ece"),
            "nll": report.get("nll"),
            "pass_rate": report.get("pass_rate"),
            **dict(report.get("diagnostics") or {}),
        }
        return SuiteResult(
            primary=primary,
            primary_metric=self.primary_metric,
            case_ids=list(report.get("case_ids") or []),
            diagnostics=diagnostics,
            suite_id=self.suite_id,
            suite_rev=self.suite_rev,
        )
