"""Thinking-length / CoT collapse telemetry (arXiv:2612.17319 guard).

Tracks mean completion and ``<think>…</think>`` token lengths per step across
OPD / RPT / GRPO loops and warns when length collapses vs the step-0 baseline.
HUD/log contract lines only — no privileged-context self-OPSD.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Optional, Sequence

_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)


def completion_token_len(text: str) -> int:
    """Whitespace-token length of a completion (tokenizer-free proxy)."""
    return len((text or "").split())


def think_span_token_len(text: str) -> int:
    """Whitespace-token length inside the first ``<think>`` span (0 if absent)."""
    m = _THINK_RE.search(text or "")
    if not m:
        return 0
    return len((m.group(1) or "").split())


def mean_lengths(completions: Sequence[str]) -> tuple[float, float]:
    """Return ``(mean_completion_tokens, mean_think_tokens)``."""
    if not completions:
        return 0.0, 0.0
    comp = [completion_token_len(c) for c in completions]
    think = [think_span_token_len(c) for c in completions]
    n = float(len(completions))
    return sum(comp) / n, sum(think) / n


@dataclass
class ThinkingCollapseGuard:
    """Per-run baseline + collapse warning emitter."""

    collapse_ratio: float = 0.35
    min_baseline_tokens: float = 8.0
    label: str = "think"
    baseline_comp: Optional[float] = None
    baseline_think: Optional[float] = None
    warnings: list[str] = field(default_factory=list)
    history: list[dict] = field(default_factory=list)

    def observe(
        self,
        step: int,
        completions: Iterable[str],
        *,
        emit: bool = True,
    ) -> dict:
        comps = list(completions)
        mean_c, mean_t = mean_lengths(comps)
        row = {
            "step": int(step),
            "mean_completion_tokens": round(mean_c, 2),
            "mean_think_tokens": round(mean_t, 2),
            "n": len(comps),
        }
        self.history.append(row)

        if self.baseline_comp is None and step <= 1:
            self.baseline_comp = mean_c
            self.baseline_think = mean_t
            if emit:
                print(
                    f"[think_len] baseline step={step} "
                    f"mean_completion={mean_c:.1f} mean_think={mean_t:.1f}"
                )
            return row

        collapsed = False
        reason = ""
        base_c = float(self.baseline_comp or 0.0)
        base_t = float(self.baseline_think or 0.0)
        if base_c >= self.min_baseline_tokens and mean_c < base_c * self.collapse_ratio:
            collapsed = True
            reason = (
                f"completion length collapsed "
                f"({mean_c:.1f} < {self.collapse_ratio:.0%} of baseline {base_c:.1f})"
            )
        elif base_t >= self.min_baseline_tokens and mean_t < base_t * self.collapse_ratio:
            collapsed = True
            reason = (
                f"<think> span collapsed "
                f"({mean_t:.1f} < {self.collapse_ratio:.0%} of baseline {base_t:.1f})"
            )

        if emit:
            print(
                f"[think_len] step={step} mean_completion={mean_c:.1f} "
                f"mean_think={mean_t:.1f}"
            )
        if collapsed:
            warn = f"[think_collapse] step={step} {reason}"
            self.warnings.append(warn)
            if emit:
                print(warn)
            row["collapse"] = True
            row["collapse_reason"] = reason
        return row
