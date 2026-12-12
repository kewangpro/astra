"""CPT held-out perplexity suite on fixed shards (``suite_id=cpt_perplexity``)."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional

from astraeval.protocol import SuiteResult

_CEILING_V1 = {"eval_loss": 20.0, "perplexity": 5.0e8}


class CptPerplexitySuite:
    """Score CPT checkpoints via held-out CE / perplexity on stamped shards."""

    suite_id = "cpt_perplexity"
    suite_rev = 1
    primary_metric = "eval_loss"
    ceiling: Dict[str, float] = dict(_CEILING_V1)

    def __init__(
        self,
        suite_rev: int = 1,
        ceiling: Optional[Dict[str, float]] = None,
        heldout_path: str = "",
    ) -> None:
        self.suite_rev = int(suite_rev)
        self.ceiling = dict(ceiling or _CEILING_V1)
        self.heldout_path = heldout_path

    def run(self, ckpt: Any, **kwargs: Any) -> SuiteResult:
        report = kwargs.get("report")
        if isinstance(report, dict):
            return self._from_report(report)
        if isinstance(ckpt, dict) and ("primary" in ckpt or "eval_loss" in ckpt):
            return self._from_report(ckpt)

        eval_loss = kwargs.get("eval_loss")
        if eval_loss is None:
            # Optional callable: score_fn(ckpt, texts) -> eval_loss
            score_fn = kwargs.get("score_fn")
            texts = self._load_heldout(kwargs.get("heldout_path") or self.heldout_path)
            if not callable(score_fn) or not texts:
                raise ValueError(
                    "CptPerplexitySuite requires report=/eval_loss= or score_fn+heldout"
                )
            eval_loss = float(score_fn(ckpt, texts))

        eval_loss_f = float(eval_loss)
        ppl = math.exp(min(eval_loss_f, 88.0))
        return SuiteResult(
            primary=eval_loss_f,
            primary_metric=self.primary_metric,
            case_ids=[],
            diagnostics={
                "perplexity": ppl,
                "heldout_path": str(kwargs.get("heldout_path") or self.heldout_path or ""),
            },
            suite_id=self.suite_id,
            suite_rev=self.suite_rev,
        )

    def _load_heldout(self, path: str) -> List[str]:
        if not path:
            return []
        p = Path(path)
        if not p.is_file():
            return []
        texts: List[str] = []
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            if line.startswith("{"):
                try:
                    import json
                    obj = json.loads(line)
                    t = obj.get("text") if isinstance(obj, dict) else None
                    if isinstance(t, str) and t.strip():
                        texts.append(t.strip())
                        continue
                except Exception:
                    pass
            texts.append(line)
        return texts

    def _from_report(self, report: dict) -> SuiteResult:
        primary = float(report.get("primary", report.get("eval_loss", 0.0)))
        ppl = report.get("perplexity")
        if ppl is None:
            ppl = math.exp(min(primary, 88.0))
        return SuiteResult(
            primary=primary,
            primary_metric=self.primary_metric,
            case_ids=list(report.get("case_ids") or []),
            diagnostics={
                "perplexity": float(ppl),
                **dict(report.get("diagnostics") or {}),
            },
            suite_id=self.suite_id,
            suite_rev=self.suite_rev,
        )
