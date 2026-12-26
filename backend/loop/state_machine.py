"""
LoopStateMachine — Step 3.3.

Implements the Plan → Implement → Sandbox → Execute → Eval → Refine loop.
Each state transition is persisted atomically in the Mission Store.
Respects autonomy mode (guided/supervised/full_autonomy) for approval gates.
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import subprocess
from collections import Counter
from datetime import datetime, timezone
from enum import Enum
from typing import Any, NamedTuple, Optional

from sqlalchemy import select, update

from backend.database import AsyncSessionLocal
from backend.models.mission import (
    Mission,
    MissionStatus,
    ERROR_CANCELLED_BY_USER,
    ERROR_CONVERGED_BELOW_TARGET,
    ERROR_EXECUTION_REJECTED,
    ERROR_MAX_RETRIES,
    ERROR_UNHANDLED,
)
from backend.models.approval import ApprovalGate, ApprovalStatus, GateType
from backend.agent.lead_agent import LeadAgent
from backend.agent.code_generator import (
    CodeGenerator,
    canonicalize_algorithm,
    default_sb3_hyperparameters,
    finetune_checkpoint_dir,
    finetune_checkpoint_dir_relative,
    _load_recipe_for_env,
    _recipe_hyperparameters_for,
    _strip_foreign_hp_keys,
)
from backend.agent.error_analyzer import ErrorAnalyzer
from backend.agent.model_manager import ModelManager
from backend.sandbox.manager import SandboxManager, _FINETUNE_REMOTE_TASK_TYPES
from backend.evaluator.specialist import SpecialistEvaluator
from backend.evaluator.manifest_evaluator import ManifestEvaluator
from backend.loop.pivots import MAX_CONSECUTIVE_UNSCORED_ITERS, PivotEngine
from backend.models.manifest import RequirementManifest
from backend.agent.critic_agent import CriticAgent, MAX_REVISIONS as CRITIC_MAX_REVISIONS
from backend.services.manifest_generator import (
    generate_manifest,
    _LOWER_IS_BETTER,
    metric_is_lower_better,
)
from astratune.stdout_contract import (
    MEAN_REWARD_RE as _MEAN_REWARD_RE,
    extract_mean_reward as _extract_mean_reward,
)
from backend.services.preflight import PreflightChecker
from backend.services import mission_state, session_summary
from backend.config import settings
from backend.logging_config import get_logger
from backend.services.telemetry_emitter import emit_status, emit_critique, emit_metric, emit_log
from backend.loop.resume_cursor import (
    apply_resume_iters_to_plan,
    clear_resume_cursor,
    select_warm_start_adapter,
    update_plan_resume_cursor_from_text,
)

logger = get_logger(__name__)

# dpo/grpo/distill (see _FINETUNE_REMOTE_TASK_TYPES) print "Pass rate: X% (n/total)" to
# stdout — that stdout only lands in the remote log, so we tail it over SSH and
# record the metric ourselves rather than requiring the remote script to POST
# telemetry.
# GRPO baseline uses "Baseline pass rate:"; mid/final evals use "Pass rate:".
# Line-anchored so "Held-out pass rate:" does not also match as pass_rate.
_PASS_RATE_RE = re.compile(
    r"(?im)^(?:Baseline\s+)?Pass rate:\s*([\d.]+)%\s*\((\d+)/(\d+)\)"
)
# RPT prints held-out prefix accuracy. Higher is better; not routing bare_eval.
_REWARD_RATE_RE = re.compile(
    r"(?im)^Reward rate:\s*([\d.]+)%\s*\((\d+)/(\d+)\)"
)
# RLCD readout calibration. Lower is better. Label suffix is ignored.
_BRIER_RE = re.compile(r"(?im)^Brier:\s*([0-9]+(?:\.[0-9]+)?)")
_ECE_RE = re.compile(r"(?im)^ECE:\s*([0-9]+(?:\.[0-9]+)?)")
_NLL_RE = re.compile(r"(?im)^NLL:\s*([0-9]+(?:\.[0-9]+)?)")
# Phase 6a train_embedding.py: "Triplet accuracy: 1.000 (17/17)"
_TRIPLET_ACC_RE = re.compile(r"Triplet accuracy:\s*([\d.]+)\s*\((\d+)/(\d+)\)")
# Phase 6b train_reranker.py: "Rerank accuracy: 0.941 (16/17)"
_RERANK_ACC_RE = re.compile(r"Rerank accuracy:\s*([\d.]+)\s*\((\d+)/(\d+)\)")
# Meta generative-recommenders / HSTU eval lines (HR@10 / NDCG@10).
_HR_AT_10_RE = re.compile(
    r"(?:HR|Hit\s*Rate|HitRate)\s*@\s*10\s*[=:]\s*([\d.]+)", re.IGNORECASE
)
_NDCG_AT_10_RE = re.compile(
    r"(?:NDCG|nDCG)\s*@\s*10\s*[=:]\s*([\d.]+)", re.IGNORECASE
)
# LSTM trainer lines. "Naive MAE" must not match the model MAE pattern.
_MAE_RE = re.compile(r"(?im)(?<!Naive )MAE:\s*([0-9]+(?:\.[0-9]+)?)")
_MAE_RATIO_RE = re.compile(r"(?im)MAE ratio:\s*([0-9]+(?:\.[0-9]+)?)")

# bare_eval.py switches to a static/dynamic-MCP split report whenever the case
# pool includes MCP cases (true for every dpo/grpo/distill mission, since none
# scope --ids to a pure static subset): it then prints "Static-skill routing:
# X/Y (Z%) <- fine-tune target metric" instead of "Pass rate:", so _PASS_RATE_RE
# alone silently never matches _run_bare_eval's output — that call has been
# quietly returning None on every mission and falling back to the live-tailed
# number instead of bare_eval.py's independent, adapter-discriminating check
# (confirmed live: mission 551839b7's bare_eval ran its full ~19min and printed
# a real result, but _run_bare_eval logged "no parseable pass rate" both times).
#
# THE GOAL METRIC IS THE BLENDED (ALL-CASES) NUMBER, not the static split.
# bare_eval.py labels the static line "fine-tune target metric" and the blended
# line "historical bare-oracle number, not the selector"; those labels are
# backwards and following them cost this project real work. Measured 2026-09-05
# on the three production-relevant configs:
#
#                                              static(71)  mcp(7)  blended(78)
#   raw 4B + conductor_gemma.md (shipped)       59 (83.1%)  3       62 (79.5%)
#   grpo_v9_min/best 12B + conductor_min.md     61 (85.9%)  0       61 (78.2%)
#   distill iter2    12B + conductor_min.md     58 (81.7%)  3       61 (78.2%)
#
# Static-only ranks grpo_v9_min/best top and would reject distill iter2 as a
# 3-case regression (61 -> 58). Blended shows what actually happened: iter2
# traded 3 static cases for 3 MCP cases against its own warm-start — a wash, not
# a regression. Static-only cannot see that trade, because it excludes exactly
# the cases that moved. It also cannot see that the fine-tuned 12B loses to the
# raw 4B already in production once all 78 cases are counted. A metric that
# excludes a capability silently excludes it from the objective too: grpo_v9's
# MCP 0/7 is a capability the base model had (3/7) and training destroyed
# unpenalised. Blended is the selector; static and MCP are diagnostics, recorded
# alongside it so an MCP-for-static trade shows in the HUD instead of hiding
# inside a flat blended line.
_BARE_EVAL_MODEL_ROUTED_RE = re.compile(r"Model-routed:\s*(\d+)/(\d+)\s*\(([\d.]+)%\)")
_BARE_EVAL_PRELLM_RE = re.compile(r"Pre-LLM shortcut:\s*\d+/\d+\s*\(([\d.]+)%\)")
_BARE_EVAL_BLENDED_RE = re.compile(r"Blended \(all cases\):\s*(\d+)/(\d+)\s*\(([\d.]+)%\)")
_BARE_EVAL_STATIC_RE = re.compile(r"Static-skill routing:\s*\d+/\d+\s*\(([\d.]+)%\)")
_BARE_EVAL_MCP_RE = re.compile(r"Dynamic MCP routing:\s*\d+/\d+\s*\(([\d.]+)%\)")


class BareEvalReport(NamedTuple):
    """One bare_eval.py run, split into selector and diagnostics.

    ``goal`` is what the loop optimises and compares against target_metric;
    ``static`` and ``mcp`` are recorded but never drive a decision.
    """

    goal: Optional[float]
    static: Optional[float]
    mcp: Optional[float]
    prellm: Optional[float] = None
    blended: Optional[float] = None
    #: Denominator of the blended line (78 for the full routing set). Feeds
    #: _distill_floor_margin, which scales the floor to one case of movement —
    #: at 78 that is 1.3 points and the margin collapses to the flat 0.03, vs
    #: 8.75% on the 12-case held-out slice this replaced.
    blended_total: Optional[int] = None


def _parse_bare_eval_report(stdout: str) -> BareEvalReport:
    """Parse bare_eval.py stdout into a goal metric plus split diagnostics.

    Two output shapes exist. The split report (whenever the case pool includes
    MCP cases — every real dpo/grpo/distill mission) prints all three of
    "Static-skill routing:", "Dynamic MCP routing:" and "Blended (all cases):";
    the goal is the blended line. A non-split run (``--ids`` scoped to a pure
    static subset) prints only "Pass rate:", which is already the whole pool it
    was asked about, so it is the goal on its own terms and leaves both
    diagnostics None. "Pass rate:" is NOT read as a fallback for a split report
    that is missing its blended line: bare_eval.py prints the two in mutually
    exclusive branches, so a split report without "Blended" means the output
    shape changed and guessing would resurrect the population mismatch this
    whole change exists to close.
    """
    def _pct(pattern, text):
        m = pattern.search(text)
        return float(m.group(1)) / 100.0 if m else None

    static = _pct(_BARE_EVAL_STATIC_RE, stdout)
    mcp = _pct(_BARE_EVAL_MCP_RE, stdout)
    prellm = _pct(_BARE_EVAL_PRELLM_RE, stdout)
    bm = _BARE_EVAL_BLENDED_RE.search(stdout)
    blended = float(bm.group(3)) / 100.0 if bm else None
    mr = _BARE_EVAL_MODEL_ROUTED_RE.search(stdout)

    # The MODEL-ROUTED line is the goal. It counts only cases
    # the pipeline actually asks the model to route. The blended 78-case
    # denominator it replaced included 17 cases resolved BEFORE the LLM — a
    # shortcut in _create_plan answers them and the model is never consulted —
    # plus the 7 dynamic-MCP cases, so 22% of the old metric was work the product
    # does not ask the model to do. Every recipe's metric_ceiling is on this
    # 54-case scale as of 2026-09-08; reading blended here would compare a
    # 78-case number against a 54-case ceiling.
    if mr is not None:
        return BareEvalReport(
            goal=float(mr.group(3)) / 100.0, static=static, mcp=mcp,
            prellm=prellm, blended=blended, blended_total=int(mr.group(2)),
        )
    # Split report with no model-routed line: the output shape changed. Do NOT
    # fall through to blended, "Pass rate:" or the static line — each is a
    # different population than the goal metric is defined over, and silently
    # substituting one is the exact failure this parser has had twice.
    if static is not None or mcp is not None or blended is not None:
        return BareEvalReport(goal=None, static=static, mcp=mcp,
                              prellm=prellm, blended=blended, blended_total=None)
    # Non-split run (--ids scoped to a pure subset): "Pass rate:" is the whole
    # pool it was asked about, so it is the goal on its own terms.
    m = _PASS_RATE_RE.search(stdout)
    return BareEvalReport(
        goal=float(m.group(1)) / 100.0 if m else None, static=None, mcp=None,
        blended_total=int(m.group(3)) if m else None,
    )

# distill_train.py trains on a train split and reports "Pass rate:" / "Baseline:"
# against a held-out split (unlike dpo/grpo, whose "Pass rate:" is the full case
# set). Its goal metric must therefore come from the SAME held-out population the
# floor's "Baseline:" line does — not from a full-set bare_eval.py run, which
# both leaks training cases and reports a different number (~0.89 vs a held-out
# 1.0), which floored every iteration and doom-looped mission b790c69d for ~9h.
# distill_train.py's headline "Baseline:" / "Pass rate:" lines carry the STATIC
# numbers (that anchor is a documented contract — see product finetune docs
# Method D — because _PASS_RATE_RE and _DPO_BASELINE_RE key on the colon sitting
# immediately after the phrase). The static/MCP/blended breakdown goes on
# indented follow-up lines beneath each anchor:
#
#   Baseline: 90.9% (10/11)
#     static skills: 10/11 (90.9%)  ← learnable subset only; drives selection
#     dynamic MCP:   0/7 (0.0%)     ← runtime-only, absent from the prompt
#     blended:       11/12 (91.7%)  ← overall capability; quote THIS
#
# distill's goal metric is blended, so its floor baseline must be blended too.
# Reading the headline "Baseline:" for a distill mission would compare a blended
# goal against a STATIC baseline, and blended sits below static whenever the MCP
# subset scores worse than the static one — i.e. essentially always (85.9 static
# vs 78.2 blended for grpo_v9_min/best). Every iteration would floor against an
# unreachable baseline: the b790c69d doom loop again, one population apart.
_DISTILL_BLENDED_LINE_RE = re.compile(
    r"^[ \t]+blended:\s*(\d+)/(\d+)\s*\(([\d.]+)%\)", re.MULTILINE
)

# End-of-run summary. distill_train.py selects best/ on the STATIC rate — MCP
# skills are absent from the training prompt, so letting them move selection
# would be noise — but reports the blended rate *of the selected checkpoint*,
# captured at the moment of selection. That is the number to record and floor:
# it describes the weights actually written to best/ and chained forward, not
# the final step's. The static figure is kept as a selection-scale diagnostic.
_DISTILL_BEST_BLENDED_RE = re.compile(
    r"Best blended pass rate during training:\s*([\d.]+)%"
)
_DISTILL_BEST_STATIC_RE = re.compile(
    r"Best static pass rate during training:\s*([\d.]+)%"
)

# Per-case eval failures look like:
#   [1/11] route_mcp_traxis_predict_visualize: FAILED (TimeoutError: timed out)
# These are ordinary graded results — a case the model got wrong, or one whose
# generation timed out — not a crashed run. But they carry an exception name, so
# the substring "Error" test in _detect_fatal_error flagged them as fatal and
# threw the whole run away. Real incident: mission 594322b2 iteration 0 ran to
# completion in 114.9 min, printed its full summary, and was discarded and
# relaunched because ONE baseline case reported TimeoutError on log line 6.
# A case that fails is data; a traceback is a fault.
_EVAL_CASE_FAILURE_RE = re.compile(r"^\s*\[\d+/\d+\]\s+\S+:\s+FAILED\s*\(")

# distill_train.py samples batches with replacement for a fixed --iters, so its
# "total_steps=N" is always the flag value and can't signal a degenerate run the
# way dpo's shrinking pair count does. Its training-example count can: a run left
# with a handful of usable teacher labels memorises them and reports a fake-high
# held-out score. Heuristic floor — below this the run is definitely degenerate;
# above it, the held-out set size (product-side) is what governs trust.
#
# Focused runs (`focus_cases` in the recipe) are an exception: a deliberate
# 9-case focus legitimately yields ≤9 examples. Applying the absolute floor of
# 10 there marks every iter unreliable, floors wins (real incident: e00715c3
# iter2 raw 0.870 discarded), and never chains checkpoints. See
# `_min_train_examples_for_run`.
_DISTILL_EXAMPLES_RE = re.compile(r"(\d+)\s+examples ready for training")
DISTILL_MIN_TRAIN_EXAMPLES = 10
# Focused-run floor: at least half the focus set must survive filtering, and
# never less than this absolute minimum (still catches 1–2-example memorisation
# on a larger focus). Capped at the focus size so a 2-case run, which can only
# keep 2 examples, is not marked unreliable and refused a chain.
FOCUS_MIN_TRAIN_EXAMPLES_ABS = 3


def _focus_case_count(hp: Optional[dict]) -> Optional[int]:
    """Number of ids in recipe ``focus_cases`` (CSV string or list), or None."""
    if not hp:
        return None
    raw = hp.get("focus_cases")
    if not raw:
        return None
    if isinstance(raw, (list, tuple)):
        n = sum(1 for x in raw if str(x).strip())
    else:
        n = sum(1 for p in str(raw).split(",") if p.strip())
    return n if n > 0 else None


def _min_train_examples_for_run(focus_case_count: Optional[int] = None) -> int:
    """Reliability floor for distill/rft/opd ``N examples ready for training``.

    Full-suite runs use ``DISTILL_MIN_TRAIN_EXAMPLES`` (10). Focused runs scale
    to ``max(FOCUS_MIN_TRAIN_EXAMPLES_ABS, focus_n // 2)``, then cap at the
    focus size. A 9-case focus that yields 8 keepable examples stays reliable.
    A 2-case focus can only emit 2 examples; an uncapped floor of 3 would
    discard every gain.
    """
    if focus_case_count and focus_case_count > 0:
        scaled = max(FOCUS_MIN_TRAIN_EXAMPLES_ABS, focus_case_count // 2)
        return min(focus_case_count, scaled)
    return DISTILL_MIN_TRAIN_EXAMPLES

# distill's held-out split is a function of the input case list, not just the
# per-mission seed: removing or adding a single case in eval_cases.yaml reshuffles
# which cases land in the held-out set even at an identical seed (verified
# product-side). That file is actively edited — 14 cases were added mid-project —
# so a multi-hour mission can silently end up comparing iteration N's held-out
# score against iteration N-1's baseline measured on a *different* population:
# exactly the apples-to-oranges bug the _distill_held_out_metric fix closed,
# re-entering through a different door. "Case split: A train / B held-out valid"
# gives a free per-iteration fingerprint (A+B) with no extra remote call; when it
# moves mid-mission the baseline comparison is suppressed rather than trusted.
# Count-only for now — upgrade to hashing the held-out ids once distill_train.py
# logs them (requested product-side).
_DISTILL_CASE_SPLIT_RE = re.compile(r"Case split:\s*(\d+)\s+train\s*/\s*(\d+)\s+held-out")

# Training-signal metric ("loss") shown continuously in MetricChart's history,
# same relationship pass_rate has to mean_reward for RL, or eval_loss doubling
# as both signal and goal metric for ml/sft. grpo_train.py prints loss every
# --steps-per-report steps; dpo_train.py prints per-step
# ``Step N/M  epoch=…  loss=…`` (same shape as distill/rft/opd) plus an epoch
# ``avg_loss`` summary. SFT tracks train/val loss at ``--save-steps`` cadence.
# Optional leading minus — GRPO can print clipped/sentinel losses like -1.0000.
_GRPO_LOSS_RE = re.compile(r"Step\s+(\d+)/\d+\s*\|\s*loss=(-?[\d.]+)")
_DPO_LOSS_RE = re.compile(r"Epoch\s+(\d+)/\d+\s+done\s+avg_loss=([\d.]+)")
# Optional leading minus — OPD reverse-KL loss can be negative when the student
# is sharper than the teacher on its own tokens. Distill/RFT/DPO stay non-negative.
# Also matches DPO ``Step N/M  epoch=…  loss=…`` (``.*?`` spans the epoch field).
_DISTILL_LOSS_RE = re.compile(r"Step\s+(\d+)/\d+\s+.*?loss=(-?[\d.]+)")
_MLX_TRAIN_LOSS_RE = re.compile(
    r"(?:Iter\s+(\d+):\s+Train loss\s+([\d.]+)|^\s*(\d+)\s+([\d.]+)\s+[▼▲]\s+[0-9,]+\s+[0-9.]+k\b)",
    re.MULTILINE,
)
_MLX_VAL_LOSS_RE = re.compile(
    r"(?:Iter\s+(\d+):\s+Val loss\s+([\d.]+)|^\s*(\d+)\s+val\s+([\d.]+)\s+[\d.]+s\b)",
    re.MULTILINE,
)

# Noise dropped when mirroring sandbox.log → type=log (HUD narrative).
_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_FETCHING_FILES_RE = re.compile(r"Fetching\s+\d+\s+files:", re.IGNORECASE)
_TQDM_PROGRESS_RE = re.compile(
    r"^\d+%\|"  # "45%|████|"
    r"|it/s"    # huggingface / tqdm rate suffix
    r"|^\s*(?:train|val)\s+[█░▏▎▍▌▋▊▉]+"  # mlx-lm >= 0.32 Rich SquareBar progress
)


def _extract_mlx_step_loss(match: re.Match) -> tuple[int, float]:
    """Extract (step, loss) from legacy ``Iter N: ...`` or mlx-lm 0.32 Rich match."""
    if match.group(1) is not None:
        return int(match.group(1)), float(match.group(2))
    return int(match.group(3)), float(match.group(4))

# dpo_train.py prints the warm-start adapter's own pass rate before training as
# "Baseline: X% (n/total)", and the training plan as "... total_steps=N ...".
# Both are needed to sanity-check an iteration's result (see _dpo_run_diagnostics).
_DPO_BASELINE_RE = re.compile(r"Baseline:\s*([\d.]+)%")
_DPO_TOTAL_STEPS_RE = re.compile(r"total_steps=(\d+)")
# Authoritative SPE from the live trainer (survives plan/recipe HP drift on reattach).
_EVAL_EVERY_STEPS_RE = re.compile(r"Eval every (\d+) steps", re.IGNORECASE)
# Smoke / path-verify recipes set SPE far above total_steps so mid-train suite
# evals never run (baseline + final only). That is not the "pairs collapsed
# below SPE" incident (e.g. 11 steps with SPE=15).
_END_ONLY_EVAL_SPE = 100
_FINAL_EVAL_PASS_RE = re.compile(
    r"=== Final Eval ===.*?^(?:Baseline\s+)?Pass rate:\s*([\d.]+)%",
    re.IGNORECASE | re.MULTILINE | re.DOTALL,
)

# A dpo/grpo iteration whose scored pass_rate lands this far below the run's own
# warm-start baseline is treated as a regression, not progress: the warm-start
# adapter file is never modified by training, so the mission still has that score
# in hand. The search-visible metric is floored to the baseline so the loop
# neither records a false new best nor chases noise below its own starting point.
DPO_BASELINE_FLOOR_MARGIN = 0.03

# Failures the healer cannot fix, because they are not about the script.
# A finetune-remote train.py is an os.execv wrapper around distill_train.py /
# dpo_train.py — rewriting it cannot free GPU memory or make a disk bigger, so
# feeding these to ErrorAnalyzer burns an iteration to rediscover the same wall.
# Real incident: mission ac3ae22d OOMed Metal on iterations 0, 1 and 2, was
# "healed" each time, and recorded no metric — the cause was 15.5GB of idle
# Ollama models resident on the Mac Mini (gemma3:12b + an unrelated
# llama3.1:8b), leaving ~8GB for a 4B LoRA at a 6144-token context. Unloading
# them took free memory from 26% to 92%. That is an operator fix, and the
# mission should say so rather than retry.
_ENVIRONMENTAL_ERROR_RE = re.compile(
    r"kIOGPUCommandBufferCallbackErrorOutOfMemory"
    r"|Insufficient Memory"
    r"|MTLCommandBuffer.*[Oo]ut [Oo]f [Mm]emory"
    r"|OutOfMemoryError"
    r"|No space left on device"
    r"|Cannot allocate memory",
    re.IGNORECASE,
)

# The only pivot adjustments that mean anything for a finetune-remote mission —
# every other hyperparameter is fixed by the recipe at dispatch. Scoped per task
# type (mirrors code_generator._FINETUNE_PIVOT_RANGES_BY_TASK) so a dpo pivot
# can't advertise a distill-only key. Bounds match _PIVOT_SYSTEM.
_FINETUNE_PIVOT_KEYS_BY_TASK = {
    "dpo":     frozenset({"temp", "k_collect"}),
    "grpo":    frozenset({"temp", "num_generations"}),
    # Agent GRPO: sampling + horizon + duration only (recipe owns LoRA / lr).
    "agrpo":   frozenset({"temp", "num_generations", "iters", "max_turns"}),
    "distill": frozenset({"iters"}),
    # RFT's lever is how many candidates it draws before rejection filtering —
    # or every sample is identical and there is nothing to reject.
    "rft":     frozenset({"k_samples", "temp"}),
    # OPD: student rollouts graded by teacher reverse KL — diversity levers.
    "opd":     frozenset({"num_generations", "temp"}),
    # RLCD: rationale count and temperature. Temp ceiling 1.0 matches the paper
    # (sampling at 1) and the OPD/RFT collapse above 1.0.
    # empty_rationale recipes strip this to frozenset() at the pivot site —
    # M must stay 1 to match live /v1/rlcd/readout (2235f69e).
    "rlcd":    frozenset({"num_generations", "temp"}),
    # Prompt missions evaluate candidate rule variants greedily at temperature 0;
    # there are no numerical hyperparameters to tune via pivot.
    "prompt":  frozenset(),
}
_FINETUNE_PIVOT_RANGES = {
    "temp": (0.7, 1.5),
    "k_collect": (4, 16),
    "num_generations": (2, 4),
    "iters": (200, 800),
    "k_samples": (4, 16),
    "max_turns": (4, 12),
}

MAX_RETRIES = 3          # max error-fix iterations before marking FAILED
EVAL_POLL_INTERVAL = 10  # seconds between sandbox liveness checks
ITER_CHECKPOINT_WINDOW = 10  # per-iteration checkpoints to keep (rolling)


def filter_sandbox_log_lines(text: str) -> list[str]:
    """Normalize remote trainer stdout for Event Stream mirroring.

    Drops empty lines, CR/tqdm spam, HuggingFace fetch bars, and consecutive
    exact duplicates. Kept lines are emitted as ``type=log`` — no status
    regex whitelist; unknown banners stay visible.
    """
    if not text:
        return []
    out: list[str] = []
    prev: Optional[str] = None
    # Split on ``\n`` only — ``\r`` is in-line tqdm overwrite, not a row break.
    for raw in text.split("\n"):
        if "\r" in raw:
            raw = raw.rsplit("\r", 1)[-1]
        line = _ANSI_ESCAPE_RE.sub("", raw).strip()
        if not line:
            continue
        if _FETCHING_FILES_RE.search(line):
            continue
        if _TQDM_PROGRESS_RE.search(line):
            continue
        if line == prev:
            continue
        out.append(line)
        prev = line
    return out


_TEMPERATURE_RE = re.compile(r"(?im)^Temperature:\s*([0-9]+(?:\.[0-9]+)?)")


def capability_survived(current: Optional[float], baseline: Optional[float]) -> bool:
    """True when a capability score exists and did not drop vs the run baseline."""
    if current is None or baseline is None:
        return False
    return float(current) + 1e-9 >= float(baseline)


# Capability-only keys declared beside the training goal on SFT/CPT stages.
# PivotEngine / goal-metric eval must not treat these as the primary target —
# real incident: ensemble_decision_cpt_sft_v1 mission 9699709c tracked terminal
# ``brier`` during stage-1 CPT (mission.target_metric) while the stage bar was
# ``eval_loss ≤ 3.5``, aliased Val loss into brier telemetry, never advanced,
# and stalled after 30 flat pivots at best=3.136.
_CAPABILITY_ONLY_METRICS = frozenset({"robustness_pass_rate"})


def pivot_target_metric(mission_target: Optional[dict], plan: Optional[dict]) -> dict:
    """Goal metric dict for PivotEngine / eval — stage bar on post-training.

    Post-training missions keep terminal gates on ``mission.target_metric``
    (e.g. RLCD brier/ece/nll) but intermediate stages declare their own
    ``target_metric``. The loop must optimize the *active stage* bar; otherwise
    CPT/SFT never meet a terminal calibration target they are not producing.
    """
    plan = plan or {}
    stages = plan.get("stages") or []
    if plan.get("task_type") == "post-training" and stages:
        idx = plan.get("stage_index", 0)
        if isinstance(idx, int) and 0 <= idx < len(stages) and isinstance(stages[idx], dict):
            stage_tm = dict(stages[idx].get("target_metric") or {})
            active = plan.get("active_task_type") or stages[idx].get("task") or ""
            if active in ("sft", "cpt", "mlx_lora"):
                if "eval_loss" in stage_tm:
                    return {"eval_loss": stage_tm["eval_loss"]}
                filtered = {
                    k: v for k, v in stage_tm.items() if k not in _CAPABILITY_ONLY_METRICS
                }
                if filtered:
                    return filtered
            if stage_tm:
                return stage_tm
    return dict(mission_target or {})


def parse_rlcd_calib_log(text: str) -> dict:
    """Pick mission metrics from the post-T test block when present.

    Mid-run ``best/`` stays uncalibrated test Brier. After ``Temperature:`` the
    trainer reprints Pass rate / Brier / ECE / NLL on frozen test; those lines
    are the mission gate.
    """
    raw_text = text or ""
    temp_at = None
    for match in _TEMPERATURE_RE.finditer(raw_text):
        temp_at = match.end()
    if temp_at is not None:
        raw_text = raw_text[temp_at:]
    blocks: list[dict] = []
    current: dict = {}
    pending_pass = None
    post_t: list[dict] = []
    for raw in raw_text.splitlines():
        line = raw.strip()
        pass_m = _PASS_RATE_RE.match(line)
        if pass_m:
            pending_pass = float(pass_m.group(1)) / 100.0
            continue
        brier_m = _BRIER_RE.match(line)
        if brier_m:
            if current.get("brier") is not None:
                blocks.append(current)
                if "post-T" in str(current.get("label") or ""):
                    post_t.append(current)
            if "stress " in line:
                current = {}
                continue
            current = {"brier": float(brier_m.group(1)), "label": line}
            if pending_pass is not None:
                current["pass_rate"] = pending_pass
            continue
        if not current:
            continue
        ece_m = _ECE_RE.match(line)
        if ece_m:
            current["ece"] = float(ece_m.group(1))
            continue
        nll_m = _NLL_RE.match(line)
        if nll_m:
            current["nll"] = float(nll_m.group(1))
    if current.get("brier") is not None:
        blocks.append(current)
        if "post-T" in str(current.get("label") or ""):
            post_t.append(current)
    chosen = post_t[-1] if post_t else (min(blocks, key=lambda row: float(row["brier"])) if blocks else None)
    if not chosen:
        return {}
    return {k: float(v) for k, v in chosen.items() if k != "label"}


def _threshold_met(name: str, thresh, current_metrics: dict, pivot_engine) -> bool:
    """True when current or (for the tracked metric) best already meets thresh.

    Best counts so a later regression does not keep a mission training after
    the goal was hit. ``pass_rate`` is compared at 3 decimals — see
    ``metric_meets_threshold``.
    """
    from backend.evaluator.manifest_evaluator import ManifestEvaluator, metric_meets_threshold

    cur = ManifestEvaluator._resolve(name, current_metrics or {})
    best = (
        pivot_engine.best_metric_value()
        if name == getattr(pivot_engine, "_metric_name", None)
        else None
    )
    vals = [float(x) for x in (cur, best) if x is not None]
    if not vals:
        return False
    lower = name in _LOWER_IS_BETTER
    effective = min(vals) if lower else max(vals)
    return metric_meets_threshold(
        effective, float(thresh), lower_is_better=lower, metric_name=name,
    )


def _metrics_for_manifest(current_metrics: dict, pivot_engine) -> dict:
    """Copy of current metrics with the tracked goal replaced by the better of
    current and best, so the manifest agrees with ``_threshold_met``."""
    metrics = dict(current_metrics or {})
    name = getattr(pivot_engine, "_metric_name", "")
    best = pivot_engine.best_metric_value()
    if not name or best is None:
        return metrics
    cur = metrics.get(name)
    vals = [float(x) for x in (cur, best) if x is not None]
    if vals:
        metrics[name] = min(vals) if name in _LOWER_IS_BETTER else max(vals)
    return metrics


class LoopState(str, Enum):
    PLANNING = "planning"
    IMPLEMENTING = "implementing"
    SANDBOXING = "sandboxing"
    EXECUTING = "executing"
    EVALUATING = "evaluating"
    REFINING = "refining"
    COMPLETED = "completed"
    FAILED = "failed"


class LoopStateMachine:
    def __init__(
        self,
        lead_agent: LeadAgent,
        code_generator: CodeGenerator,
        error_analyzer: ErrorAnalyzer,
        model_manager: ModelManager,
        sandbox_manager: SandboxManager,
        evaluator: SpecialistEvaluator,
        critic: Optional[CriticAgent] = None,
    ) -> None:
        self._agent = lead_agent
        self._codegen = code_generator
        self._healer = error_analyzer
        self._model_manager = model_manager
        self._sandbox = sandbox_manager
        self._evaluator = evaluator
        self._critic = critic
        self._manifest_evaluator = ManifestEvaluator()
        self._preflight = PreflightChecker()
        # Set by POST /agent/missions/{id}/cancel before task.cancel(). Distinguishes
        # a user Stop (FAILED) from uvicorn/process shutdown (PENDING so the
        # mission can resume after restart).
        self._user_cancelled = False

    def request_user_cancel(self) -> None:
        self._user_cancelled = True

    async def run(self, mission_id: str, resume_existing_sandbox: bool = False) -> None:
        """Entry point: runs the full autonomous loop for a mission.

        resume_existing_sandbox: set by boot-time state recovery for an
        SSH-backed (dpo/grpo) mission whose remote training process is still
        alive (see state_recovery.py / SandboxManager.recover()). Skips
        planning, code generation, and launch for the first iteration only —
        reattaches to the already-running sandbox and resumes polling it in
        place, instead of killing it and relaunching from checkpoint like a
        normal restart would. Requires mission.current_plan and remote_pid to
        already be set (guaranteed: both are persisted before the original
        launch that's now being reattached to).
        """
        mission = await self._load_mission(mission_id)
        if not mission:
            logger.error("LoopStateMachine: mission %s not found", mission_id)
            return

        # Cancel stale approval gates left by any previous loop instance
        await self._cancel_stale_gates(mission_id)

        # ── PRE-FLIGHT (Step 7.4) ─────────────────────────────────────────────
        preflight = self._preflight.run(mission_id, mission.task_type)
        await emit_status(
            mission_id, "Pre-flight checks",
            event_type="success" if preflight.passed else "warn",
            value=preflight.summary(),
        )
        if not resume_existing_sandbox and getattr(preflight, "fatal_failures", None):
            fatal_details = "; ".join(
                f"{c.get('name', 'check')}: {c.get('detail', 'failed')}"
                for c in preflight.fatal_failures
            )
            logger.error(
                "LoopStateMachine: fatal pre-flight failure mission=%s — %s",
                mission_id, fatal_details,
            )
            await emit_status(
                mission_id,
                "Pre-flight blocked launch",
                event_type="error",
                value=fatal_details,
            )
            await self._transition(
                mission_id,
                MissionStatus.FAILED,
                error_log=f"preflight_failed: {fatal_details}",
            )
            return

        # Local, in-loop copy of the dpo/grpo warm-start adapter to chain into the
        # next iteration's --adapter — mirrors best_policy_kwargs/pivot_count below:
        # DB writes for these go through raw update(Mission)...values() (see
        # _save_last_checkpoint_path), which never updates this in-memory `mission`
        # object, so later reads of mission.last_checkpoint_path within this same
        # loop run would see the stale value from the initial load, not this run's
        # own progress. Restored from DB here so restarts don't lose prior chaining.
        _last_checkpoint_path = mission.last_checkpoint_path

        _pivot_tm = pivot_target_metric(mission.target_metric, mission.current_plan)
        pivot_engine = PivotEngine(_pivot_tm)
        metric_name_for_history = next(iter(_pivot_tm), None) if _pivot_tm else None
        # Seed pivot engine with the persisted best so restarts don't lose history
        persisted_best = self._load_persisted_best(mission_id, mission)
        if persisted_best is not None:
            seed_iter = mission.best_metric_iteration if mission.best_metric_iteration is not None else -1
            pivot_engine.record(seed_iter, {metric_name_for_history or "metric": persisted_best})
            logger.info(
                "LoopStateMachine: seeded pivot engine with persisted best=%.2f at iter=%d",
                persisted_best, seed_iter,
            )
            # Sync DB if persisted_best is better than DB value
            db_best = float(mission.best_metric_value) if mission.best_metric_value else None
            _is_loss = bool(metric_name_for_history and metric_is_lower_better(metric_name_for_history))
            is_better = db_best is None or (persisted_best < db_best if _is_loss else persisted_best > db_best)
            if is_better:
                await self._save_best_metric(mission_id, persisted_best)
        # Restore escalation count so restarts don't reset aggressive pivoting
        if mission.pivot_escalation_count:
            pivot_engine.restore_pivot_count(mission.pivot_escalation_count)
            logger.info(
                "LoopStateMachine: restored pivot_count=%d (escalation=%d) for mission=%s",
                mission.pivot_escalation_count, pivot_engine.escalation_level(), mission_id,
            )
        # Restore _best_at_last_pivot so the first post-restart record_pivot() call
        # doesn't see None and incorrectly reset pivot_count to 0.
        if persisted_best is not None:
            pivot_engine.restore_best_at_last_pivot(persisted_best)
        # Restore best_policy_kwargs so Level 1 pivots after restart still prefer
        # the proven architecture. Use `is not None` — {} (default arch sentinel) is falsy.
        if mission.best_policy_kwargs is not None:
            pivot_engine.restore_best_policy_kwargs(mission.best_policy_kwargs)
            logger.info(
                "LoopStateMachine: restored best_policy_kwargs=%s for mission=%s",
                mission.best_policy_kwargs, mission_id,
            )
        # Replay per-iteration goal metric history from telemetry so needs_pivot()
        # has full context immediately rather than waiting for PLATEAU_WINDOW fresh iters.
        metric_name_for_history = next(
            iter(pivot_target_metric(mission.target_metric, mission.current_plan)), None
        )
        if metric_name_for_history:
            history_entries = self._load_goal_metric_history(mission_id, metric_name_for_history)
            if history_entries:
                pivot_engine.restore_history(history_entries)
                logger.info(
                    "LoopStateMachine: replayed %d goal metric history entries for mission=%s",
                    len(history_entries), mission_id,
                )
        _plan_for_origin = mission.current_plan if isinstance(mission.current_plan, dict) else None
        if _plan_for_origin and _plan_for_origin.get("_search_origin_iteration") is not None:
            try:
                pivot_engine.restore_search_origin(int(_plan_for_origin["_search_origin_iteration"]))
            except (TypeError, ValueError):
                pass
        # Re-arm regression detector if a pivot was in-flight before the restart.
        # History must already be replayed so recount_post_pivot can fill the window.
        if mission.pivot_pre_best is not None:
            try:
                _pre = float(mission.pivot_pre_best)
                _plan_reg = _plan_for_origin or {}
                _iters = _plan_reg.get("_iters_since_pivot") or 0
                _post = _plan_reg.get("_post_pivot_best")
                _post_f = float(_post) if _post is not None else None
                pivot_engine.restore_arch_pivot_baseline(
                    _pre, iters_since=_iters, post_best=_post_f,
                )
                _arch_origin = _plan_reg.get("_arch_pivot_iteration")
                if _arch_origin is not None:
                    pivot_engine.recount_post_pivot(int(_arch_origin))
                logger.info(
                    "LoopStateMachine: re-armed regression detector pre_pivot_best=%.4f "
                    "iters_since=%d for mission=%s",
                    _pre, pivot_engine._iters_since_pivot, mission_id,
                )
            except (ValueError, TypeError):
                pass

        manifest = self._load_or_create_manifest(mission_id, mission)
        mission_dir = os.path.abspath(os.path.join(settings.data_path, "missions", mission_id))
        script_path: Optional[str] = None
        error_count = 0
        pivot_reason: Optional[str] = None
        current_iteration = mission.current_iteration or 0
        plan: Optional[dict] = None
        # skip_replan_from_db: set on startup when restarting mid-pivot — load saved plan from DB.
        # skip_replan_in_memory: set after every in-loop pivot — plan already updated in memory.
        # Only one of these can be True at any time.
        skip_replan_from_db = mission.current_plan is not None and (
            current_iteration > 0 or resume_existing_sandbox
        )
        skip_replan_in_memory = False
        # _skip_launch: only True for the first iteration when reattaching to an
        # already-running sandbox — consumed (set False) right after that
        # iteration's sandboxing step, so any subsequent retry/pivot within this
        # same run() call launches normally.
        _skip_launch = resume_existing_sandbox
        if skip_replan_from_db:
            logger.info(
                "LoopStateMachine: resuming from saved plan at iter=%d for mission=%s",
                current_iteration, mission_id,
            )

        logger.info("LoopStateMachine: starting mission=%s manifest=%d reqs", mission_id, len(manifest.requirements))

        while True:
            try:
                # ── PLANNING ──────────────────────────────────────────────
                await self._transition(mission_id, MissionStatus.PLANNING)
                did_replan = False
                if skip_replan_in_memory:
                    # Pivot fired last iteration — plan already has the updated values in memory.
                    skip_replan_in_memory = False
                    await emit_status(
                        mission_id, "Continuing with pivoted plan",
                        event_type="info",
                        value=f"{plan.get('algorithm', '?')} · {plan.get('task_type', '?')}",  # type: ignore[union-attr]
                    )
                elif skip_replan_from_db:
                    # Restart with saved plan — reload persisted plan from DB.
                    async with AsyncSessionLocal() as _s:
                        _m = await _s.get(Mission, mission_id)
                        plan = dict(_m.current_plan) if _m and _m.current_plan else {}
                    self._strip_plan_foreign_hyperparameters(plan)
                    skip_replan_from_db = False
                    # On reattach, the sandbox is already running this exact
                    # plan — "continuing with pivoted plan" implies a new
                    # iteration/pivot cycle starting, which is misleading here.
                    # "Reattached to running sandbox" (emitted below) is the
                    # first real status message for this case.
                    if not _skip_launch:
                        await emit_status(
                            mission_id, "Continuing with pivoted plan",
                            event_type="info",
                            value=f"{plan.get('algorithm', '?')} · {plan.get('task_type', '?')}",
                        )
                elif mission.current_plan and mission.current_plan.get("stages"):
                    plan = dict(mission.current_plan)
                    stage_idx = plan.get("stage_index", 0)
                    active_t = plan.get("active_task_type") or plan["stages"][stage_idx].get("task", "sft")
                    await emit_status(
                        mission_id, "Using multi-stage post-training plan",
                        event_type="info",
                        value=f"stage {stage_idx + 1}/{len(plan['stages'])} · {active_t}",
                    )
                    await self._save_plan(mission_id, plan)
                    did_replan = False
                elif (
                    current_iteration == 0
                    and isinstance(mission.current_plan, dict)
                    and mission.current_plan.get("recipe")
                    and mission.task_type in _FINETUNE_REMOTE_TASK_TYPES
                    and mission.task_type != "post-training"
                ):
                    # Recipe-dispatched single-stage finetune (dpo/grpo/sft/…):
                    # never ask Lead Agent to invent HPs on iter 0. Real incident:
                    # ensemble_qu_grpo_v1 sat in "planning" with PPO-style
                    # lr=0.001 / p0_lora_* while YAML had mlx_grpo_generic + lr=1e-6.
                    # Excludes "post-training" so stage loading below is not shadowed,
                    # and skips resetting HPs when a resume cursor is already active
                    # on iter 0 so restarts never clobber resume_* / PATCHed HPs.
                    plan = dict(mission.current_plan)
                    plan["task_type"] = mission.task_type
                    _has_resume = bool(
                        plan.get("resume_step") is not None
                        or plan.get("resume_adapter")
                        or plan.get("resume_checkpoint_file")
                    )
                    if not _has_resume:
                        plan = self._apply_finetune_recipe_plan(plan)
                    await emit_status(
                        mission_id, "Using recipe-authoritative finetune plan",
                        event_type="info",
                        value=(
                            f"{plan.get('recipe')} · {plan.get('task_type')} · "
                            f"{plan.get('learner_id') or '?'}"
                        ),
                    )
                    await self._save_plan(mission_id, plan)
                    did_replan = False
                elif mission.task_type == "post-training":
                    from backend.agent.code_generator import default_recipe_for_task
                    _pt_hp = {}
                    if isinstance(mission.current_plan, dict):
                        _pt_hp = mission.current_plan.get("hyperparameters") or {}
                    _pt_uc = str((_pt_hp or {}).get("use_case") or "").strip() if isinstance(_pt_hp, dict) else ""
                    _pt_recipe = (
                        (mission.current_plan or {}).get("recipe")
                        if isinstance(mission.current_plan, dict)
                        else None
                    ) or default_recipe_for_task("post-training", _pt_uc or None)
                    rcp = _load_recipe_for_env(_pt_recipe or "") if _pt_recipe else {}
                    stages = rcp.get("stages", [])
                    plan = {
                        "recipe": _pt_recipe or "",
                        "task_type": "post-training",
                        "stages": stages,
                        "stage_index": 0,
                        "stage_checkpoints": {},
                        "active_task_type": stages[0].get("task", "sft") if stages else "sft",
                        "hyperparameters": dict(stages[0].get("hyperparameters", {})) if stages else {},
                    }
                    if _pt_uc:
                        plan.setdefault("hyperparameters", {})["use_case"] = _pt_uc
                    await emit_status(
                        mission_id, "Loaded post-training pipeline stages",
                        event_type="info",
                        value=f"{len(stages)} stages · {plan['active_task_type']}",
                    )
                    await self._save_plan(mission_id, plan)
                    did_replan = False
                else:
                    await emit_status(mission_id, "Generating training plan…", event_type="info")
                    plan = await self._agent.plan(
                        mission.goal, mission.task_type, mission.target_metric
                    )
                    if mission.current_plan and "recipe" in mission.current_plan:
                        plan["recipe"] = mission.current_plan["recipe"]
                    plan = self._seed_plan_algorithm(plan, mission.goal)
                    if mission.current_plan and "stages" in mission.current_plan:
                        plan["stages"] = mission.current_plan["stages"]
                        plan["stage_index"] = mission.current_plan.get("stage_index", 0)
                        plan["stage_checkpoints"] = mission.current_plan.get("stage_checkpoints", {})
                        plan["active_task_type"] = mission.current_plan.get("active_task_type", "sft")
                    await self._save_plan(mission_id, plan)
                    did_replan = True
                    await emit_status(
                        mission_id, "Plan ready",
                        event_type="success",
                        value=f"{plan.get('algorithm', '?')} · {plan.get('task_type', '?')}",
                    )

                # If the LLM plan inferred a different task_type than what's stored
                # (e.g. mission was created with default "rl" without a task_type parameter),
                # persist the correction only when the mission was created with default "rl"
                # and is not an explicitly configured remote task type.
                if mission.task_type in _FINETUNE_REMOTE_TASK_TYPES:
                    plan["task_type"] = mission.task_type
                elif current_iteration == 0:
                    plan_task_type = plan.get("task_type", "").lower()
                    if plan_task_type and plan_task_type != mission.task_type:
                        if mission.task_type == "rl":
                            async with AsyncSessionLocal() as _s:
                                async with _s.begin():
                                    await _s.execute(
                                        update(Mission)
                                        .where(Mission.id == mission_id)
                                        .values(task_type=plan_task_type)
                                    )
                            mission.task_type = plan_task_type
                            manifest = generate_manifest(
                                mission_id=mission_id,
                                goal=mission.goal,
                                task_type=plan_task_type,
                                target_metric=mission.target_metric or {},
                                path_verify=bool(
                                    (plan or {}).get("path_verify")
                                    or ((plan or {}).get("hyperparameters") or {}).get("path_verify")
                                ),
                            )
                            self._save_manifest(mission_id, manifest)
                            logger.info(
                                "LoopStateMachine: task_type corrected %s→%s for mission=%s",
                                "rl", plan_task_type, mission_id,
                            )
                        else:
                            plan["task_type"] = mission.task_type

                # ── CRITIC REVIEW (Step 7.1) ──────────────────────────────
                # Only run on genuine replans (iter 0, or after algo switch that
                # generates a wholly new plan). Skip on resume/pivot — the plan was
                # already reviewed and the change is targeted, not a full replan.
                if self._critic is not None and did_replan:
                    critique = await self._critic.review(plan, mission.goal, revision=0)
                    await emit_critique(mission_id, critique.to_dict())
                    for rev in range(1, CRITIC_MAX_REVISIONS + 1):
                        if critique.approved:
                            break
                        await emit_status(
                            mission_id, "Critic requesting revision",
                            event_type="warn",
                            value=f"score={critique.overall_score:.1f} revision {rev}/{CRITIC_MAX_REVISIONS}",
                        )
                        plan = await self._agent.revise_plan(plan, critique.feedback)
                        if mission.current_plan and "recipe" in mission.current_plan and "recipe" not in plan:
                            plan["recipe"] = mission.current_plan["recipe"]
                        plan = self._seed_plan_algorithm(plan, mission.goal)
                        # Critic revise can drift task_type (e.g. rerank→ml); re-lock
                        # any non-rl mission (remote finetune + local embed/rerank).
                        if mission.task_type and mission.task_type != "rl":
                            plan["task_type"] = mission.task_type
                        if mission.current_plan and "recipe" in mission.current_plan and "recipe" not in plan:
                            plan["recipe"] = mission.current_plan["recipe"]
                        await self._save_plan(mission_id, plan)
                        critique = await self._critic.review(plan, mission.goal, revision=rev)
                        await emit_critique(mission_id, critique.to_dict())
                    status = "approved" if critique.approved else "proceeding despite low score"
                    await emit_status(
                        mission_id, f"Critic: {status}",
                        event_type="success" if critique.approved else "warn",
                        value=f"score={critique.overall_score:.1f}",
                    )

                # ── IMPLEMENTING ─────────────────────────────────────────
                await self._transition(mission_id, MissionStatus.RUNNING)
                # _PLAN_SCHEMA doesn't include target_metric, so the LLM never puts it in the plan.
                # Inject it from the mission before code generation so the callback template
                # gets the correct target_metric_name (e.g. "lines_cleared", not "mean_reward").
                plan["target_metric"] = mission.target_metric or {}
                # Re-lock before codegen — critic revise previously only locked remote
                # finetune types, so local embed/rerank drifted to ml and got a
                # sklearn wrapper instead of the ST train script.
                if mission.task_type and mission.task_type != "rl":
                    plan["task_type"] = mission.task_type

                if mission.current_plan and "recipe" in mission.current_plan and "recipe" not in plan:
                    plan["recipe"] = mission.current_plan["recipe"]
                # Keep AstraData / AstraEval bind axes across Lead Agent replan.
                self._ensure_flywheel_axes(plan, mission.current_plan)
                if not plan.get("recipe"):
                    from backend.agent.code_generator import default_recipe_for_task
                    _uc = ""
                    _hp = plan.get("hyperparameters") if isinstance(plan.get("hyperparameters"), dict) else {}
                    _uc = str(_hp.get("use_case") or "").strip()
                    if not _uc and isinstance(mission.current_plan, dict):
                        _cp_hp = mission.current_plan.get("hyperparameters") or {}
                        if isinstance(_cp_hp, dict):
                            _uc = str(_cp_hp.get("use_case") or "").strip()
                    _default_rcp = default_recipe_for_task(
                        mission.task_type or plan.get("task_type") or "", _uc or None,
                    )
                    if _default_rcp:
                        plan["recipe"] = _default_rcp
                # Product UseCasePlugin: mission-create field / goal marker / Lead Agent.
                # Prefer plan HP, else seed from prepare_mission_params, else goal markers.
                self._ensure_plan_use_case(plan, mission)

                # Inject trainer_type for envs that use a custom training loop.
                if self._should_force_actor_critic(
                    plan.get("env_id", ""), plan.get("algorithm", ""),
                    plan.get("trainer_type", ""), mission.goal,
                ):
                    plan["trainer_type"] = "actor_critic"
                else:
                    _lookahead_tt = self._lookahead_trainer_type_for(
                        plan.get("env_id", ""), plan.get("algorithm", ""),
                        plan.get("trainer_type", ""), mission.goal,
                    )
                    if _lookahead_tt:
                        plan["trainer_type"] = _lookahead_tt

                # A named recipe may declare its trainer (e.g. the stage-2
                # autodidactic value net). Carry it onto the plan so codegen and
                # train_config.json see the same trainer type.
                if not plan.get("trainer_type"):
                    _rcp_tt = self._recipe_trainer_type(
                        plan.get("recipe"), plan.get("env_id", ""), plan.get("algorithm", ""),
                    )
                    if _rcp_tt:
                        plan["trainer_type"] = _rcp_tt

                if plan.get("algorithm"):
                    _canon = canonicalize_algorithm(plan["algorithm"])
                    if _canon:
                        plan["algorithm"] = _canon

                if did_replan:
                    plan = self._clamp_fresh_plan(plan)
                    # Re-persist immediately: the plan was already saved above
                    # (pre-clamp, pre-trainer_type-injection), and the only other
                    # save point is the end-of-iteration catch-all — which for a
                    # long-running iteration leaves the DB/API-visible plan
                    # showing stale unclamped hyperparameters for the entire
                    # training run, not just a brief window. Every other mutation
                    # site in this file (pivots, reverts) already re-saves
                    # immediately after changing `plan`; this brings the fresh/
                    # critic-revised path in line with that convention.
                    await self._save_plan(mission_id, plan)

                if (
                    not _skip_launch
                    and plan is not None
                    and self._should_restore_undersized_arch(
                        pivot_engine.escalation_level(),
                        plan.get("hyperparameters", {}).get("policy_kwargs"),
                        pivot_engine.best_policy_kwargs(),
                    )
                ):
                    # Resume must heal before codegen — post-eval restore is too
                    # late after a restart (601c2404 loaded [512] and began
                    # generating train.py). Do not rewrite a live sandbox.
                    await self._revert_to_search_best_checkpoint(
                        mission_id, plan, pivot_engine, current_iteration,
                        undersized=True, detector_was_armed=pivot_engine._pivot_applied,
                    )

                error_history: list[str] = []   # accumulated errors for this script
                if _skip_launch:
                    # Reattaching to an already-running sandbox — no new script
                    # is needed (or used) unless this iteration's sandbox later
                    # errors out and needs healing. Generated lazily below in
                    # that case only, instead of unconditionally up front.
                    script_path = None
                else:
                    await emit_status(mission_id, "Generating training script…", event_type="info")
                    _last_checkpoint_path = _last_checkpoint_path or await self._load_last_checkpoint_path(mission_id)
                    # Same-stage resume: prefer mid-run resume_checkpoint_file /
                    # resume_adapter over the metric-beat tip (zero-copy over SSH).
                    _warm = select_warm_start_adapter(plan, _last_checkpoint_path)
                    _new_iters = apply_resume_iters_to_plan(plan) if plan else None
                    if _new_iters is not None:
                        await self._save_plan(mission_id, plan)
                        logger.info(
                            "LoopStateMachine: resume_step shortens iters to %s for mission=%s "
                            "(warm_start=%s)",
                            _new_iters, mission_id, _warm,
                        )
                    script_path = await self._codegen.generate_training_script(
                        mission_id, plan, current_iteration, warm_start_adapter=_warm,
                    )
                    await emit_status(mission_id, "Training script ready", event_type="success")

                # EXECUTE_CODE approval gate (supervised/guided modes) — already
                # approved when the sandbox we're reattaching to was originally launched.
                if not _skip_launch and mission.autonomy_mode in ("supervised", "guided"):
                    await emit_status(mission_id, "Awaiting approval to execute script", event_type="warn")
                    approved, is_auto = await self._request_approval(
                        mission_id, GateType.EXECUTE_CODE,
                        payload={"script_path": script_path},
                        allow_inline_auto_approve=mission.autonomy_mode == "supervised",
                    )
                    if not approved:
                        logger.info("LoopStateMachine: EXECUTE_CODE gate rejected — aborting")
                        await emit_status(mission_id, "Execution rejected by user", event_type="error")
                        await self._transition(
                            mission_id, MissionStatus.FAILED,
                            error_log=f"{ERROR_EXECUTION_REJECTED} EXECUTE_CODE gate rejected",
                        )
                        return
                    approval_note = "auto-approve" if is_auto else "manual-approve"
                    await emit_status(mission_id, f"Execution approved: {approval_note}", event_type="success")

                # ── SANDBOXING ────────────────────────────────────────────
                log_path = self._sandbox.get_log_path(mission_id)
                _mission_task_type = (
                    mission.task_type
                    if mission.task_type in _FINETUNE_REMOTE_TASK_TYPES
                    else (plan.get("task_type") or mission.task_type)
                )
                log_offset = (
                    0 if _mission_task_type in _FINETUNE_REMOTE_TASK_TYPES
                    else (os.path.getsize(log_path) if os.path.isfile(log_path) else 0)
                )
                tel_path = os.path.join(settings.data_path, "missions", mission_id, "telemetry.jsonl")
                tel_offset = os.path.getsize(tel_path) if os.path.isfile(tel_path) else 0
                if _skip_launch:
                    # Sandbox is already running (reattached by SandboxManager.recover()
                    # during boot-time state recovery) — don't launch a new one.
                    _s_id = getattr(self._sandbox, "get_sandbox_id", lambda m: None)(mission_id)
                    await emit_status(
                        mission_id, "Reattached to running sandbox after service restart",
                        event_type="info",
                        value=f"sandbox_id={_s_id}",
                    )
                    # Tail offset skips history for live metrics; back-fill
                    # unread sandbox.log lines as type=log for the Event Stream.
                    if _mission_task_type in _FINETUNE_REMOTE_TASK_TYPES:
                        await self._catch_up_sandbox_log_stream(mission_id)
                    _skip_launch = False
                else:
                    await self._model_manager.before_sandbox_launch(plan.get("sandbox_memory_gb", 8.0))
                    await emit_status(mission_id, "Launching training sandbox…", event_type="info")
                    if _mission_task_type in _FINETUNE_REMOTE_TASK_TYPES:
                        try:
                            from backend.agent.code_generator import _resolve_hyperparams as _rhp
                            _hp_push = _rhp(
                                plan.get("recipe") or _mission_task_type,
                                plan.get("hyperparameters") or {},
                            )
                            _fd_push = str(_hp_push.get("finetune_dir") or "").strip()
                            if _fd_push:
                                self._push_ensemble_finetune_scripts(_fd_push)
                        except Exception as _push_exc:
                            logger.warning(
                                "LoopStateMachine: pre-launch finetune script push "
                                "failed mission=%s: %s",
                                mission_id, _push_exc,
                            )
                    _remote_ckpt_dir = (
                        finetune_checkpoint_dir(_mission_task_type, plan, mission_id, current_iteration)
                        if _mission_task_type in _FINETUNE_REMOTE_TASK_TYPES
                        else None
                    )
                    pid, container_id = self._sandbox.launch(
                        mission_id, script_path,
                        env_vars={"ASTRA_MISSION_ID": mission_id},
                        memory_limit_gb=plan.get("sandbox_memory_gb", 8.0),
                        task_type=_mission_task_type,
                        remote_checkpoint_dir=_remote_ckpt_dir,
                    )
                    _remote_pid_for_save = None
                    if _mission_task_type in _FINETUNE_REMOTE_TASK_TYPES:
                        _sandbox_id_str = getattr(self._sandbox, "get_sandbox_id", lambda m: None)(mission_id)
                        _remote_pid_for_save = int(_sandbox_id_str) if _sandbox_id_str else None
                        _sandbox_msg = f"host={settings.sandbox_host} remote_pid={_sandbox_id_str}"
                    else:
                        _sandbox_msg = f"pid={pid}"
                    await self._save_sandbox_ids(mission_id, pid, container_id, remote_pid=_remote_pid_for_save)
                    await emit_status(mission_id, "Sandbox running", event_type="info", value=_sandbox_msg)

                # ── EXECUTING ────────────────────────────────────────────
                await self._transition(mission_id, MissionStatus.RUNNING)
                error_output = await self._wait_for_sandbox(
                    mission_id, log_offset, task_type=_mission_task_type,
                    current_iteration=current_iteration, plan=plan,
                )

                if error_output:
                    error_count += 1
                    error_history.append(error_output)
                    if error_count > MAX_RETRIES:
                        logger.error("LoopStateMachine: max retries exceeded — failing mission")
                        await emit_status(mission_id, "Max retries exceeded", event_type="error")
                        await self._transition(
                            mission_id, MissionStatus.FAILED,
                            error_log=f"{ERROR_MAX_RETRIES} sandbox errors exceeded {MAX_RETRIES}",
                        )
                        return
                    if _ENVIRONMENTAL_ERROR_RE.search(error_output):
                        # Resource exhaustion on the training host. Not a script
                        # defect, so healing cannot address it and every retry
                        # costs a full iteration to hit the same wall.
                        _hint = (
                            "Resource exhaustion on the training host — the training "
                            "script is an os.execv wrapper, so rewriting it cannot fix "
                            "this. Check what else holds memory on the sandbox host "
                            "(on the Mac Mini, `curl localhost:11434/api/ps` — Ollama "
                            "keeps teacher models resident after use and they are not "
                            "unloaded when a mission ends)."
                        )
                        logger.error(
                            "LoopStateMachine: environmental failure mission=%s — failing "
                            "without healing. %s", mission_id, _hint,
                        )
                        await emit_status(
                            mission_id, "Training host out of resources", event_type="error",
                            value=_hint,
                        )
                        await self._transition(
                            mission_id, MissionStatus.FAILED,
                            error_log=f"{_hint}\n\n{error_output[-2000:]}",
                        )
                        return
                    logger.warning("LoopStateMachine: sandbox error (attempt %d/%d) — healing", error_count, MAX_RETRIES)
                    await emit_status(
                        mission_id, "Sandbox error — healing script",
                        event_type="warn",
                        value=f"attempt {error_count}/{MAX_RETRIES}",
                    )
                    if script_path is None:
                        # Resumed sandbox errored without this iteration ever
                        # having generated a script (skipped on reattach) —
                        # generate one now so the healer has something to patch.
                        await emit_status(mission_id, "Generating training script…", event_type="info")
                        _last_checkpoint_path = _last_checkpoint_path or await self._load_last_checkpoint_path(mission_id)
                        _warm = select_warm_start_adapter(plan, _last_checkpoint_path)
                        apply_resume_iters_to_plan(plan) if plan else None
                        script_path = await self._codegen.generate_training_script(
                            mission_id, plan, current_iteration, warm_start_adapter=_warm,
                        )
                        await emit_status(mission_id, "Training script ready", event_type="success")
                    script_path = await self._healer.fix_script(
                        script_path, error_output, error_count,
                        prior_errors=error_history[:-1],
                        mission_id=mission_id,
                        domain=plan.get("domain"),
                        env_id=plan.get("env_id"),
                    )
                    continue   # retry from sandboxing

                self._model_manager.after_sandbox_exit()
                error_count = 0
                await emit_status(mission_id, "Training complete", event_type="success")
                # Finished this sandbox run: keep resume_adapter (latest tip) but
                # drop step/total/mid-save pointer so a later pivot does not
                # inherit shortened iters or warm-start from a numbered mid-save instead of best/.
                if plan is not None:
                    plan.pop("resume_step", None)
                    plan.pop("resume_ckpt_step", None)
                    plan.pop("resume_total_iters", None)
                    plan.pop("resume_checkpoint_file", None)
                    # Restore recipe iters if we had shortened them for resume.
                    _stages = plan.get("stages") or []
                    _idx = plan.get("stage_index", 0)
                    if _stages and isinstance(_idx, int) and _idx < len(_stages):
                        _orig = (_stages[_idx].get("hyperparameters") or {}).get("iters")
                        if _orig is not None:
                            plan.setdefault("hyperparameters", {})["iters"] = _orig
                    try:
                        await self._save_plan(mission_id, plan)
                    except Exception:
                        pass

                # ── EVALUATING ────────────────────────────────────────────
                await self._transition(mission_id, MissionStatus.EVALUATING)
                await emit_status(mission_id, "Evaluating results…", event_type="info")
                eval_result = await self._evaluator.evaluate(mission_id, plan)
                current_metrics = eval_result.get("metrics", {})
                # Merge in mean_reward from sandbox telemetry (training signal only).
                # Goal metrics must come from dedicated eval, not training rolling means.
                sandbox_metrics = self._read_telemetry_metrics(mission_id, tel_offset)
                mean_reward_from_sandbox = sandbox_metrics.get("mean_reward")
                if mean_reward_from_sandbox is not None:
                    current_metrics.setdefault("mean_reward", mean_reward_from_sandbox)
                if plan.get("task_type") in ("sft", "cpt", "mlx_lora", "post-training"):
                    for sft_key in ("eval_loss", "perplexity", "train_loss", "pass_rate"):
                        if sft_key in sandbox_metrics:
                            current_metrics[sft_key] = sandbox_metrics[sft_key]
                if plan.get("task_type") == "rpt":
                    for rpt_key in ("reward_rate", "train_loss", "loss"):
                        if rpt_key in sandbox_metrics:
                            current_metrics[rpt_key] = sandbox_metrics[rpt_key]
                if plan.get("task_type") == "embed":
                    for emb_key in ("triplet_acc", "train_loss", "loss"):
                        if emb_key in sandbox_metrics:
                            current_metrics[emb_key] = sandbox_metrics[emb_key]
                if plan.get("task_type") == "rerank":
                    for rk in ("rerank_acc", "train_loss", "loss"):
                        if rk in sandbox_metrics:
                            current_metrics[rk] = sandbox_metrics[rk]
                if plan.get("task_type") == "hstu":
                    for hk in ("hr_at_10", "ndcg_at_10", "train_loss", "loss"):
                        if hk in sandbox_metrics:
                            current_metrics[hk] = sandbox_metrics[hk]
                if plan.get("task_type") == "lstm":
                    for lk in ("mae", "mae_ratio", "naive_mae", "rmse", "train_loss", "loss"):
                        if lk in sandbox_metrics:
                            current_metrics[lk] = sandbox_metrics[lk]
                _eval_tt = (plan.get("task_type") or mission.task_type or "").lower()
                if _eval_tt in ("ml", "tabular", "classification", "regression", "vision", "nlp"):
                    for _mk, _mv in sandbox_metrics.items():
                        current_metrics.setdefault(_mk, _mv)
                if plan.get("task_type") in _FINETUNE_REMOTE_TASK_TYPES:
                    getattr(self, "_live_mean_reward_step", {}).pop(mission_id, None)
                    _live_mr = getattr(self, "_live_mean_reward_best", {}).pop(mission_id, None)
                    if _live_mr is None:
                        _live_mr = self._mean_reward_from_log(mission_id)
                    if _live_mr is not None:
                        _prev_mr = current_metrics.get("mean_reward")
                        current_metrics["mean_reward"] = (
                            max(float(_prev_mr), _live_mr) if _prev_mr is not None else _live_mr
                        )

                # For non-mean_reward goal metrics: run dedicated eval episodes if the
                # benchmark didn't supply the value, then always write to telemetry so the
                # MetricGap sparkline receives it.
                # Post-training: use the active stage bar (eval_loss on CPT/SFT), not
                # the terminal mission.target_metric (brier/ece/nll on RLCD).
                metric_name = next(
                    iter(pivot_target_metric(mission.target_metric, plan)), None
                )
                # dpo/grpo baseline-floor bookkeeping (see the floor block below).
                # Bound here so the checkpoint-chaining guard can read them
                # regardless of which eval branch ran.
                _was_floored = False
                _raw_goal_val: Optional[float] = None
                _prev_best = pivot_engine.best_metric_value()
                # Chaining must compare against prior iterations only. After a
                # mid-run restart, live Pass rate: lines for the current
                # iteration are replayed into pivot history and can inflate
                # _prev_best above this iteration's final score — then
                # last_checkpoint_path never advances (ede50372 iter1).
                _prev_best_for_chain = pivot_engine.best_metric_value_before(current_iteration)
                if metric_name and metric_name != "mean_reward":
                    _mission_task_type_for_eval = (
                        mission.task_type
                        if mission.task_type in _FINETUNE_REMOTE_TASK_TYPES
                        else plan.get("task_type")
                    )
                    # Authoritative suite gates always run (even if telemetry already
                    # scraped the same metric name during training).
                    if _mission_task_type_for_eval == "hstu":
                        await emit_status(
                            mission_id, f"Evaluating {metric_name} via AstraEval…",
                            event_type="info",
                        )
                        self._ensure_flywheel_axes(plan, mission.current_plan)
                        goal_val = await asyncio.to_thread(
                            self._run_hstu_suite, mission_id, plan, current_iteration
                        )
                        if goal_val is None:
                            goal_val = current_metrics.get("hr_at_10")
                        if goal_val is None:
                            goal_val = self._hstu_hr_at_10_from_log(mission_id)
                        if goal_val is not None:
                            current_metrics[metric_name] = goal_val
                    elif _mission_task_type_for_eval == "lstm":
                        await emit_status(
                            mission_id, f"Evaluating {metric_name} via AstraEval…",
                            event_type="info",
                        )
                        self._ensure_flywheel_axes(plan, mission.current_plan)
                        suite_metrics = await asyncio.to_thread(
                            self._run_lstm_suite, mission_id, plan, current_iteration
                        )
                        if suite_metrics:
                            current_metrics.update(suite_metrics)
                            goal_val = suite_metrics.get(metric_name, suite_metrics.get("mae"))
                        else:
                            goal_val = current_metrics.get("mae")
                            if goal_val is None:
                                goal_val = self._lstm_mae_from_log(mission_id)
                            if current_metrics.get("mae_ratio") is None:
                                ratio = self._lstm_mae_ratio_from_log(mission_id)
                                if ratio is not None:
                                    current_metrics["mae_ratio"] = ratio
                        if goal_val is not None:
                            current_metrics[metric_name] = goal_val
                            current_metrics.setdefault("mae", goal_val)
                    elif (
                        _mission_task_type_for_eval in ("rft", "star")
                        and (plan.get("suite_id") or plan.get("eval_suite"))
                    ):
                        await emit_status(
                            mission_id, f"Evaluating {metric_name} via AstraEval…",
                            event_type="info",
                        )
                        self._ensure_flywheel_axes(plan, mission.current_plan)
                        goal_val = await asyncio.to_thread(
                            self._run_routing_suite, mission_id, plan, current_iteration
                        )
                        if goal_val is None:
                            # bare_eval crash / Mini script drift must not erase a
                            # real in-training Pass rate (star smoke 205b3021 spun
                            # forever with score=None while live hit 1.0).
                            _live = getattr(self, "_live_pass_rate_best", {}).pop(
                                mission_id, None
                            )
                            if _live is not None:
                                logger.warning(
                                    "LoopStateMachine: routing suite/bare_eval "
                                    "returned no score mission=%s — falling back "
                                    "to live Pass rate %.3f",
                                    mission_id, _live,
                                )
                                goal_val = _live
                        if goal_val is not None:
                            current_metrics[metric_name] = goal_val
                    elif self._gym_suite_id_from_plan(plan):
                        await emit_status(
                            mission_id, f"Evaluating {metric_name} via AstraEval…",
                            event_type="info",
                        )
                        self._ensure_flywheel_axes(plan, mission.current_plan)
                        goal_val = await asyncio.to_thread(
                            self._run_gym_suite, mission_id, plan, current_iteration
                        )
                        if goal_val is None:
                            # Suite failure must not strand the loop — fall back.
                            goal_val = await asyncio.to_thread(
                                self._run_goal_metric_eval, mission_id, plan, metric_name
                            )
                        if goal_val is not None:
                            current_metrics[metric_name] = goal_val
                    elif metric_name not in current_metrics:
                        await emit_status(
                            mission_id, f"Evaluating {metric_name}…", event_type="info"
                        )
                        if _mission_task_type_for_eval == "embed":
                            # Prefer telemetry; fall back to sandbox.log scrape
                            # (local SubprocessSandbox has no live SSH tail).
                            goal_val = current_metrics.get("triplet_acc")
                            if goal_val is None:
                                goal_val = self._embed_triplet_acc_from_log(mission_id)
                        elif _mission_task_type_for_eval == "rerank":
                            goal_val = current_metrics.get("rerank_acc")
                            if goal_val is None:
                                goal_val = self._rerank_acc_from_log(mission_id)
                        elif _mission_task_type_for_eval == "mlx_lora":
                            # Local LoRA uses the SFT runner. Goal is lowest Val loss.
                            goal_val = current_metrics.get("eval_loss")
                            if goal_val is None:
                                goal_val = self._mlx_val_loss_from_log(mission_id)
                            if goal_val is not None:
                                current_metrics["eval_loss"] = goal_val
                        elif _mission_task_type_for_eval == "prompt":
                            # A prompt run IS the eval — the generated script
                            # writes a variant and execs bare_eval on it — so the
                            # score is already in this mission's own log. Checked
                            # BEFORE the finetune-remote branch because "prompt"
                            # is a member of that set: it dispatches remotely, but
                            # there is no adapter to re-score afterwards, and
                            # _run_bare_eval would score the production adapter
                            # path instead of the variant this mission produced.
                            goal_val = self._prompt_variant_metric(mission_id)
                            _split = getattr(self, "_bare_eval_split", {}).pop(mission_id, None)
                            if _split is not None:
                                for _dn, _dv in (("pass_rate_static", _split.static),
                                                 ("pass_rate_mcp", _split.mcp),
                                                 ("pass_rate_prellm", _split.prellm),
                                                 ("pass_rate_blended", _split.blended)):
                                    if _dv is not None:
                                        await self._append_telemetry_metric(
                                            mission_id, _dn, _dv, current_iteration)
                        elif _mission_task_type_for_eval in _FINETUNE_REMOTE_TASK_TYPES:
                            if _mission_task_type_for_eval in ("sft", "cpt"):
                                goal_val = current_metrics.get("eval_loss")
                                if goal_val is None:
                                    # Fast 1-iter smokes can exit between SSH tail polls —
                                    # fall back to the lowest Val loss logged in sandbox.log.
                                    goal_val = self._mlx_val_loss_from_log(mission_id)
                                if goal_val is not None:
                                    current_metrics["eval_loss"] = goal_val
                            elif _mission_task_type_for_eval == "rpt":
                                # Held-out prefix accuracy from train_rpt.py.
                                # bare_eval scores routing JSON; RPT's label is the corpus.
                                goal_val = current_metrics.get("reward_rate")
                                if goal_val is None:
                                    goal_val = getattr(self, "_live_reward_rate_best", {}).pop(
                                        mission_id, None,
                                    )
                            elif _mission_task_type_for_eval == "rlcd":
                                # Mission gate is trainer Brier / ECE / NLL.
                                # Pass rate stays a diagnostic print.
                                calib = self._rlcd_calib_from_log(mission_id)
                                for _ck, _cv in calib.items():
                                    current_metrics[_ck] = _cv
                                goal_val = calib.get(metric_name) if metric_name else calib.get("brier")
                            elif (
                                _mission_task_type_for_eval == "grpo"
                                and plan.get("learner_id") == "mlx_grpo_generic"
                            ):
                                # Task-specific Pass rate from mlx_grpo_generic
                                # (e.g. Query Understanding). Routing bare_eval
                                # scores Conductor JSON plans, not these tasks.
                                goal_val = getattr(self, "_live_pass_rate_best", {}).pop(mission_id, None)
                                if goal_val is None:
                                    pct = self._local_acc_from_log(mission_id, _PASS_RATE_RE)
                                    goal_val = None if pct is None else pct / 100.0
                            elif _mission_task_type_for_eval == "post-training":
                                active_t = plan.get("active_task_type", "sft")
                                if active_t in ("sft", "cpt"):
                                    goal_val = current_metrics.get("eval_loss")
                                    if goal_val is None:
                                        goal_val = self._mlx_val_loss_from_log(mission_id)
                                    if goal_val is not None:
                                        current_metrics["eval_loss"] = goal_val
                                elif active_t == "rlcd":
                                    # Post-training RLCD stage uses trainer post-T
                                    # Brier / ECE / NLL from sandbox.log, not routing bare_eval.
                                    calib = self._rlcd_calib_from_log(mission_id)
                                    for _ck, _cv in calib.items():
                                        current_metrics[_ck] = _cv
                                    goal_val = calib.get(metric_name) if metric_name else calib.get("brier")
                                else:
                                    goal_val = await asyncio.to_thread(
                                        self._run_bare_eval, mission_id, plan, current_iteration
                                    )
                            else:
                                goal_val = await asyncio.to_thread(
                                    self._run_bare_eval, mission_id, plan, current_iteration
                                )
                                # Emit FailSlice when suite axes are stamped even if
                                # we still used legacy bare_eval for non-rft workers.
                                if plan.get("suite_id") or plan.get("eval_suite"):
                                    try:
                                        self._emit_fail_slice_from_bare(
                                            mission_id, plan, goal_val
                                        )
                                    except Exception as _fs_exc:
                                        logger.warning(
                                            "FailSlice emit failed mission=%s: %s",
                                            mission_id, _fs_exc,
                                        )
                            if goal_val is None:
                                # The official post-training eval failed/crashed
                                # (e.g. missing checkpoint, transient SSH error) —
                                # fall back to the best live-tailed pass_rate seen
                                # during this iteration's training run, so a crash
                                # right after a successful run doesn't erase real,
                                # already-observed progress. dpo/grpo only: for
                                # distill that value is the STATIC held-out rate,
                                # a different population AND a different scale
                                # from the blended 78-case goal.
                                _live = getattr(self, "_live_pass_rate_best", {}).pop(mission_id, None)
                                goal_val = None if _mission_task_type_for_eval in ("distill", "rft", "opd", "star") else _live
                            if _mission_task_type_for_eval in ("distill", "rft", "opd"):
                                # Held-out is now a PROGRESS SIGNAL ONLY. Recorded
                                # so a run's within-training trajectory stays
                                # visible, never read back to gate chaining or set
                                # a best.
                                _ho = self._distill_held_out_metric(mission_id)
                                if _ho is not None:
                                    await self._append_telemetry_metric(
                                        mission_id, "pass_rate_heldout", _ho, current_iteration
                                    )
                            # Record the static/MCP split alongside the blended
                            # goal. Diagnostics only — nothing reads these back
                            # to make a decision. Without them a run that trades
                            # MCP cases for static ones (distill iter2 did
                            # exactly that: -3 static, +3 MCP) shows up as a
                            # flat blended line with no indication anything moved.
                            _split = getattr(self, "_bare_eval_split", {}).pop(mission_id, None)
                            if _split is not None:
                                if _split.blended_total:
                                    if not hasattr(self, "_distill_blended_total"):
                                        self._distill_blended_total: dict = {}
                                    self._distill_blended_total[mission_id] = _split.blended_total
                                for _diag_name, _diag_val in (
                                    ("pass_rate_static", _split.static),
                                    ("pass_rate_mcp", _split.mcp),
                                    # Cases production answers WITHOUT the model.
                                    # Recorded because grpo_v9_min/best scored
                                    # 15/17 here while scoring worst of four on
                                    # the goal metric — a checkpoint optimised
                                    # into the stratum that does not matter.
                                    ("pass_rate_prellm", _split.prellm),
                                    # The historical 78-case denominator, kept so
                                    # a run stays comparable to pre-2026-09-08
                                    # numbers. Never a decision input.
                                    ("pass_rate_blended", _split.blended),
                                ):
                                    if _diag_val is not None:
                                        await self._append_telemetry_metric(
                                            mission_id, _diag_name, _diag_val, current_iteration
                                        )
                        else:
                            goal_val = await asyncio.to_thread(
                                self._run_goal_metric_eval, mission_id, plan, metric_name
                            )
                        if goal_val is not None:
                            current_metrics[metric_name] = goal_val
                    _cap_task = (
                        plan.get("active_task_type", "sft")
                        if mission.task_type == "post-training"
                        else mission.task_type
                    )
                    _path_verify_eval = bool(
                        (plan or {}).get("path_verify")
                        or ((plan or {}).get("hyperparameters") or {}).get("path_verify")
                    )
                    if _cap_task in ("sft", "cpt", "mlx_lora") and not _path_verify_eval:
                        await asyncio.to_thread(
                            self._collect_capability_metrics,
                            mission_id,
                            plan,
                            current_iteration,
                            current_metrics,
                            ensemble_routing=self._ensemble_routing_capability(plan),
                        )
                    goal_val = current_metrics.get(metric_name)
                    _active_t_for_floor = plan.get("active_task_type") if plan.get("task_type") == "post-training" else plan.get("task_type")
                    if goal_val is not None and _active_t_for_floor in ("dpo", "grpo", "agrpo", "distill", "rft", "opd", "star"):
                        # Record the true observed value to telemetry so the
                        # Metric History chart stays honest…
                        await self._append_telemetry_metric(
                            mission_id, metric_name, goal_val, current_iteration
                        )
                        from backend.agent.code_generator import _resolve_hyperparams
                        _eval_hp = _resolve_hyperparams(
                            plan.get("recipe") or plan.get("task_type"), plan.get("hyperparameters", {})
                        )
                        try:
                            _spe = int(_eval_hp.get("steps_per_eval", 0))
                        except (TypeError, ValueError):
                            _spe = 0
                        _baseline, _reliable = self._dpo_run_diagnostics(
                            mission_id, _spe,
                            task_type=plan.get("task_type", "dpo"),
                            focus_case_count=_focus_case_count(_eval_hp),
                        )
                        if plan.get("task_type") in ("distill", "rft", "opd", "star"):
                            # Same warm-start bare_eval path as distill/rft —
                            # OPD's goal metric is also model-routed bare_eval.
                            # Baseline from the warm-start's OWN bare_eval, same
                            # tool and same 78 cases as the goal metric. Measured
                            # once per mission and cached; None (floor disabled)
                            # if that measurement failed, because no floor beats
                            # a floor against the wrong population.
                            _baseline = await asyncio.to_thread(
                                self._warm_start_bare_eval, mission_id, plan
                            )
                        _raw_goal_val = goal_val
                        if plan.get("task_type") in ("distill", "rft", "opd", "star"):
                            _margin = self._distill_floor_margin(
                                getattr(self, "_distill_blended_total", {}).get(mission_id)
                            )
                        else:
                            _margin = DPO_BASELINE_FLOOR_MARGIN
                        if _baseline is not None and (
                            not _reliable
                            or goal_val < _baseline - _margin
                        ):
                            _was_floored = True
                            if not _reliable:
                                if plan.get("task_type") in ("distill", "rft", "opd", "star"):
                                    _min_ex = _min_train_examples_for_run(
                                        _focus_case_count(_eval_hp)
                                    )
                                    _why = (
                                        f"training example count below reliability floor "
                                        f"(<{_min_ex}) — held-out score treated as unreliable"
                                    )
                                else:
                                    _why = (
                                        "best-checkpoint tracker never ran "
                                        f"(<{_spe} training steps) — scored the overfit "
                                        "final adapter"
                                    )
                            else:
                                _why = (
                                    f"raw {goal_val:.3f} < warm-start baseline "
                                    f"{_baseline:.3f} (margin {_margin:.3f})"
                                )
                            if _prev_best is None:
                                # First evaluated iteration regressed. There is no
                                # chained checkpoint whose score the mission "still
                                # has in hand" — the warm-start is the recipe's own
                                # adapter, kept as long as this iteration's output is
                                # not chained (guard below). Flooring the value here
                                # would fabricate an all-time best that no saved
                                # checkpoint can reproduce (real incident: mission
                                # 15a1d093 iter 0 → phantom best 0.788 anchored to a
                                # 0.682 checkpoint). Record the raw value instead.
                                _why += " — no prior best to protect, recording raw"
                            else:
                                # Floor to the score the chained checkpoint already
                                # holds (never above the prior best, in case on-disk
                                # eval drifted the baseline up).
                                _floored = min(_baseline, _prev_best)
                                goal_val = _floored
                                current_metrics[metric_name] = _floored
                            logger.warning(
                                "LoopStateMachine: dpo/grpo iter %d mission=%s regressed — %s "
                                "(recorded=%.3f, will not chain checkpoint)",
                                current_iteration, mission_id, _why, goal_val,
                            )
                            await emit_status(
                                mission_id,
                                "DPO result floored to warm-start baseline — training regressed this iteration",
                                event_type="warn", value=_why, iteration=current_iteration,
                            )
                        logger.info(
                            "LoopStateMachine: goal metric mission=%s %s raw=%.3f recorded=%.3f "
                            "baseline=%s reliable=%s iter=%d",
                            mission_id, metric_name, _raw_goal_val, goal_val,
                            f"{_baseline:.3f}" if _baseline is not None else None,
                            _reliable, current_iteration,
                        )
                    elif goal_val is not None:
                        # RLCD (and other non-floored finetune tasks) land here.
                        # Without this, _raw_goal_val stays None and the chaining
                        # guard below never saves last_checkpoint_path — so the
                        # next iteration re-emits --no-adapter and throws away
                        # the prior best (mission ede50372 iter0→iter1).
                        _raw_goal_val = goal_val
                        await self._append_telemetry_metric(
                            mission_id, metric_name, goal_val, current_iteration
                        )
                        logger.info(
                            "LoopStateMachine: goal metric mission=%s %s=%.3f iter=%d",
                            mission_id, metric_name, goal_val, current_iteration,
                        )
                elif metric_name == "mean_reward" and plan.get("task_type") in _FINETUNE_REMOTE_TASK_TYPES:
                    goal_val = current_metrics.get("mean_reward")
                    if goal_val is not None:
                        _raw_goal_val = float(goal_val)
                        await self._append_telemetry_metric(
                            mission_id, "mean_reward", _raw_goal_val, current_iteration
                        )
                        logger.info(
                            "LoopStateMachine: goal metric mission=%s mean_reward=%.4f iter=%d",
                            mission_id, _raw_goal_val, current_iteration,
                        )

                _current_policy_kwargs = plan.get("hyperparameters", {}).get("policy_kwargs")
                pivot_engine.record(current_iteration, current_metrics, policy_kwargs=_current_policy_kwargs)
                await self._save_best_policy_kwargs(mission_id, pivot_engine.best_policy_kwargs())
                self._sync_regression_plan_fields(plan, pivot_engine)
                try:
                    self._write_local_experiment_manifest(
                        mission_id,
                        plan,
                        iteration=current_iteration,
                        current_metrics=current_metrics,
                        best_metric=pivot_engine.best_metric_value(),
                    )
                except Exception:
                    pass
                # Chain dpo/grpo warm-start adapter forward only when this iteration's
                # own training genuinely beat the prior best — not every
                # raw output (training within one iteration has repeatedly been
                # observed to degrade pass_rate from its own starting point, see
                # mission 7fd88324), and never when the result was floored (the
                # floored score belongs to the warm-start, not to this iteration's
                # checkpoint — chaining it anyway anchors the mission to a regressed
                # adapter while the DB shows a best it can't reproduce; real
                # incident: mission 15a1d093). Gated on the raw value vs the prior
                # best rather than best_metric_iteration() so a floored phantom in
                # the history can't block a real improvement. A tie does NOT chain:
                # 6f4204c7 iter1 and iter2 both scored 0.926 in-loop, the tie
                # forwarded the warm-start to iter2, and independent bare_eval
                # then showed iter1 at 51/54 and iter2 at 48/54. Keep the
                # checkpoint that first set the best.
                active_t = plan.get("active_task_type") if plan.get("task_type") == "post-training" else plan.get("task_type")
                _chain_metric = next(
                    iter(pivot_target_metric(mission.target_metric, plan)), ""
                )
                _chain_lower = metric_is_lower_better(_chain_metric)
                _chain_improved = (
                    _raw_goal_val is not None
                    and (
                        _prev_best_for_chain is None
                        or (
                            _raw_goal_val < _prev_best_for_chain
                            if _chain_lower
                            else _raw_goal_val > _prev_best_for_chain
                        )
                    )
                )
                if (
                    active_t in ("dpo", "grpo", "agrpo", "distill", "rft", "opd", "rlcd", "star")
                    and not _was_floored
                    and _raw_goal_val is not None
                    and (_chain_lower or _raw_goal_val > 0.0)
                    and _chain_improved
                ):
                    from backend.agent.code_generator import _resolve_hyperparams
                    _hp_for_chain = _resolve_hyperparams(plan.get("recipe") or active_t, plan.get("hyperparameters", {}))
                    if plan.get("task_type") == "post-training":
                        stage_idx = plan.get("stage_index", 0)
                        _bare_rel_for_chain = f"adapters/astra_{mission_id[:8]}_stage{stage_idx+1}_{active_t}_iter{current_iteration}"
                    else:
                        _bare_rel_for_chain = f"adapters/astra_{mission_id[:8]}_iter{current_iteration}"
                    _last_checkpoint_path = await asyncio.to_thread(
                        self._resolve_adapter_or_bare,
                        _hp_for_chain.get("finetune_dir", ""), _bare_rel_for_chain,
                    )
                    await self._save_last_checkpoint_path(mission_id, _last_checkpoint_path)
                    logger.info(
                        "LoopStateMachine: new best — chaining %s warm-start adapter to %s for mission=%s",
                        active_t, _last_checkpoint_path, mission_id,
                    )
                elif (
                    active_t == "prompt"
                    and _raw_goal_val is not None
                    and _raw_goal_val > 0.0
                    and (_prev_best is None or _raw_goal_val >= _prev_best)
                ):
                    from backend.agent.code_generator import _resolve_hyperparams
                    _hp_for_chain = _resolve_hyperparams(
                        plan.get("recipe") or "prompt", plan.get("hyperparameters", {}),
                    )
                    _last_checkpoint_path = (
                        f"{_hp_for_chain.get('finetune_dir', '')}/adapters/"
                        f"astra_{mission_id[:8]}_iter{current_iteration}/conductor_variant.md"
                    )
                    await self._save_last_checkpoint_path(mission_id, _last_checkpoint_path)
                    logger.info(
                        "LoopStateMachine: new best — saving prompt variant checkpoint to %s for mission=%s",
                        _last_checkpoint_path, mission_id,
                    )
                elif (
                    active_t in ("sft", "cpt", "mlx_lora")
                    and current_metrics.get("eval_loss") is not None
                    and (_prev_best is None or current_metrics["eval_loss"] <= _prev_best)
                ):
                    from backend.agent.code_generator import _resolve_hyperparams
                    _hp_for_chain = _resolve_hyperparams(
                        plan.get("recipe") or "sft", plan.get("hyperparameters", {}),
                    )
                    _finetune_dir = _hp_for_chain.get("finetune_dir", "/Users/kewang/finetune")
                    if plan.get("task_type") == "post-training":
                        stage_idx = plan.get("stage_index", 0)
                        _bare_rel = f"adapters/astra_{mission_id[:8]}_stage{stage_idx+1}_{active_t}_iter{current_iteration}"
                    else:
                        _bare_rel = f"adapters/astra_{mission_id[:8]}_iter{current_iteration}"
                    _last_checkpoint_path = await asyncio.to_thread(
                        self._resolve_adapter_or_bare,
                        _finetune_dir, _bare_rel,
                    )
                    await self._save_last_checkpoint_path(mission_id, _last_checkpoint_path)
                    logger.info(
                        "LoopStateMachine: new best — saving sft adapter checkpoint to %s for mission=%s",
                        _last_checkpoint_path, mission_id,
                    )
                current_val = current_metrics.get(metric_name) if metric_name else None
                await self._save_best_metric(
                    mission_id,
                    pivot_engine.best_metric_value(),
                    best_iteration=pivot_engine.best_metric_iteration(),
                )
                await self._save_current_metric(mission_id, current_val)
                self._save_iteration_checkpoint(mission_id, current_iteration)

                # ── POST-PIVOT REGRESSION CHECK ───────────────────────────
                # If an arch/algo pivot made things materially worse after
                # PLATEAU_WINDOW iters, restore the pre-pivot checkpoint and
                # resume from the good baseline. The failed pivot still counts
                # toward escalation/convergence; otherwise pivot→revert cycles
                # can run forever without reaching the stop threshold.
                _pivot_reverted = False
                _was_pivot_applied = pivot_engine._pivot_applied
                _undersized_arch = self._should_restore_undersized_arch(
                    pivot_engine.escalation_level(),
                    plan.get("hyperparameters", {}).get("policy_kwargs"),
                    pivot_engine.best_policy_kwargs(),
                )
                if pivot_engine.should_revert_pivot() or _undersized_arch:
                    await self._revert_to_search_best_checkpoint(
                        mission_id, plan, pivot_engine, current_iteration,
                        undersized=_undersized_arch,
                        detector_was_armed=_was_pivot_applied,
                    )
                    skip_replan_in_memory = False
                    _pivot_reverted = True
                elif _was_pivot_applied and not pivot_engine._pivot_applied:
                    # Recovery confirmed — should_revert_pivot cleared _pivot_applied
                    plan.pop("_arch_pivot_iteration", None)
                    self._sync_regression_plan_fields(plan, pivot_engine)
                    await self._save_pivot_pre_best(mission_id, None)

                # ── MANIFEST CHECK ────────────────────────────────────────
                # Fine-tune adapters live under Mini finetune_dir/adapters/…;
                # sync them into mission_dir/checkpoints/ so the generator's
                # ``checkpoints/best/`` artifact glob can pass (empty local
                # dir after reattach with a missed save_dir parse was the
                # GRPO smoke false-pivot on 52f4fc8a).
                if _mission_task_type in _FINETUNE_REMOTE_TASK_TYPES:
                    await asyncio.to_thread(
                        self._ensure_finetune_artifacts_synced,
                        mission_id, plan, current_iteration, mission_dir,
                    )
                manifest = self._load_or_create_manifest(mission_id, mission, plan=plan)
                manifest = self._manifest_evaluator.evaluate(
                    manifest, _metrics_for_manifest(current_metrics, pivot_engine),
                    mission_dir, sandbox_ok=True,
                )
                self._save_manifest(mission_id, manifest)
                summary = manifest.summary()
                await emit_status(
                    mission_id, "Requirements checked",
                    event_type="info",
                    value=f"{summary['passed']}/{summary['total']} passed",
                )

                # All requirements met AND all declared target metrics achieved → done
                if mission.task_type == "post-training" and plan.get("stages"):
                    stages = plan.get("stages", [])
                    stage_index = plan.get("stage_index", 0)
                    current_stage = stages[stage_index] if stage_index < len(stages) else {}
                    stage_target_metric = current_stage.get("target_metric", {})

                    stage_target_met = True
                    if stage_target_metric:
                        for tm_name, tm_thresh in stage_target_metric.items():
                            if not _threshold_met(tm_name, tm_thresh, current_metrics, pivot_engine):
                                stage_target_met = False
                                break
                    if stage_target_met and plan.get("active_task_type", "sft") in ("sft", "cpt"):
                        if not self._capability_gate_ok(
                            mission_id, current_metrics,
                            ensemble_routing=self._ensemble_routing_capability(plan),
                        ):
                            stage_target_met = False

                    if stage_target_met and manifest.is_complete():
                        if stage_index < len(stages) - 1:
                            # ── INTERMEDIATE STAGE ADVANCEMENT ──
                            next_stage_index = stage_index + 1
                            next_stage = stages[next_stage_index]

                            # Record stage checkpoint
                            stage_checkpoints = plan.setdefault("stage_checkpoints", {})
                            stage_checkpoints[f"stage_{stage_index+1}"] = _last_checkpoint_path

                            # Advance plan state
                            plan["stage_index"] = next_stage_index
                            plan["active_task_type"] = next_stage.get("task")
                            plan["recipe"] = next_stage.get("recipe")
                            plan["hyperparameters"] = next_stage.get("hyperparameters", {})
                            # Mid-stage resume cursor belongs to the completed stage only.
                            clear_resume_cursor(plan)
                            mission.current_plan = plan
                            await self._save_plan(mission_id, plan)

                            await emit_status(
                                mission_id,
                                f"Stage {stage_index+1}/{len(stages)} ({current_stage.get('task')}) passed! "
                                f"Advancing to Stage {next_stage_index+1}/{len(stages)} ({next_stage.get('task')})",
                                event_type="success",
                                value=f"checkpoint={_last_checkpoint_path}",
                            )
                            logger.info(
                                "LoopStateMachine: stage %d passed (checkpoint=%s), advancing to stage %d (%s) for mission=%s",
                                stage_index + 1, _last_checkpoint_path, next_stage_index + 1, next_stage.get("task"), mission_id,
                            )

                            # Terminate completed sandbox for this stage
                            self._terminate_sandbox(mission_id, f"stage_{stage_index+1}_complete")

                            # Reset pivot engine for fresh search in the next stage
                            # (stage bar, not terminal mission.target_metric).
                            pivot_engine = PivotEngine(
                                pivot_target_metric(mission.target_metric, plan)
                            )

                            # Regenerate requirement manifest for the next stage
                            manifest = generate_manifest(
                                mission_id=mission_id,
                                goal=mission.goal,
                                task_type=next_stage.get("task", "grpo"),
                                target_metric=next_stage.get("target_metric") or {},
                                path_verify=bool(
                                    plan.get("path_verify")
                                    or (plan.get("hyperparameters") or {}).get("path_verify")
                                ),
                            )
                            self._save_manifest(mission_id, manifest)

                            # Set flags to continue loop directly with updated in-memory plan
                            skip_replan_in_memory = True
                            current_iteration += 1
                            continue
                        else:
                            # ── FINAL STAGE: CHECK OVERALL MISSION TARGET ──
                            terminal_target_met = True
                            if mission.target_metric:
                                for tm_name, tm_thresh in mission.target_metric.items():
                                    if not _threshold_met(tm_name, tm_thresh, current_metrics, pivot_engine):
                                        terminal_target_met = False
                                        break
                            if terminal_target_met:
                                stage_checkpoints = plan.setdefault("stage_checkpoints", {})
                                stage_checkpoints[f"stage_{stage_index+1}"] = _last_checkpoint_path
                                await self._save_plan(mission_id, plan)
                                best = pivot_engine.best_metric_value()
                                logger.info(
                                    "LoopStateMachine: All %d post-training stages complete! Goal achieved! mission=%s metrics=%s",
                                    len(stages), mission_id, current_metrics,
                                )
                                await emit_status(
                                    mission_id,
                                    f"Goal achieved! All {len(stages)} post-training stages completed successfully.",
                                    event_type="success",
                                    value=str(best),
                                )
                                await self._transition(mission_id, MissionStatus.COMPLETED)
                                await self._crystallize(mission_id, plan, best)
                                self._terminate_sandbox(mission_id, "completion")
                                return
                else:
                    # Path-verify smokes: artifact + clean sandbox is enough
                    # (arXiv:2612.16742 / Phase 152 — do not loop on unreachable 0.01 bars).
                    _path_verify = bool(
                        (plan or {}).get("path_verify")
                        or ((plan or {}).get("hyperparameters") or {}).get("path_verify")
                    )
                    target_met = True
                    if not _path_verify and mission.target_metric:
                        for tm_name, tm_thresh in mission.target_metric.items():
                            if not _threshold_met(tm_name, tm_thresh, current_metrics, pivot_engine):
                                target_met = False
                                break
                    if (
                        target_met
                        and not _path_verify
                        and mission.task_type in ("sft", "cpt", "mlx_lora")
                    ):
                        if not self._capability_gate_ok(
                            mission_id, current_metrics,
                            ensemble_routing=self._ensemble_routing_capability(plan),
                        ):
                            target_met = False

                    if manifest.is_complete() and target_met:
                        best = pivot_engine.best_metric_value()
                        summary = manifest.summary()
                        if _path_verify:
                            logger.info(
                                "LoopStateMachine: path_verify complete mission=%s %d/%d reqs metrics=%s",
                                mission_id, summary["passed"], summary["total"], current_metrics,
                            )
                            await emit_status(
                                mission_id,
                                f"Path verify complete · {summary['passed']}/{summary['total']}",
                                event_type="success",
                                value=f"{summary['passed']}/{summary['total']}",
                            )
                        else:
                            logger.info(
                                "LoopStateMachine: manifest complete and target met! mission=%s metrics=%s",
                                mission_id, current_metrics,
                            )
                            await emit_status(
                                mission_id, "Goal achieved!", event_type="success",
                                value=str(best),
                            )
                        await self._transition(mission_id, MissionStatus.COMPLETED)
                        if not _path_verify:
                            await self._crystallize(mission_id, plan, best)
                        self._terminate_sandbox(mission_id, "completion")
                        return

                # ── CONVERGENCE CHECK ─────────────────────────────────────
                # Target not reached, but the search has exhausted every lever it
                # has: escalation is maxed (pivot_count past ESCALATION_FORCE_NOVEL)
                # and no new all-time best for STALL_ITERS_WITHOUT_BEST recorded
                # iterations. Continuing just burns compute — stop, keep the best
                # checkpoint, and crystallize what was learned. Real incident: DPO
                # mission ce2828f4 ran 600+ iterations / 20 days stuck at best=0.833
                # vs target=0.85, every pivot a structural no-op, with no terminal
                # state to catch it.
                _conv_algo = (
                    canonicalize_algorithm(plan.get("algorithm", "PPO")) or plan.get("algorithm", "PPO")
                    if plan else "PPO"
                )
                _conv_locked = bool(plan) and self._is_algorithm_locked(mission.goal, _conv_algo)
                if pivot_engine.is_converged(algorithm_locked=_conv_locked):
                    best = pivot_engine.best_metric_value()
                    logger.warning(
                        "LoopStateMachine: mission=%s converged below target — best=%s unbeaten for "
                        "%d recorded iters at max escalation (pivot_count=%d locked=%s); stopping",
                        mission_id, best, pivot_engine.iters_since_best(), pivot_engine.pivot_count,
                        _conv_locked,
                    )
                    await self._save_best_metric(
                        mission_id, best,
                        best_iteration=pivot_engine.best_metric_iteration(),
                    )
                    await emit_status(
                        mission_id,
                        "Converged below target — stopping (every pivot lever exhausted)",
                        event_type="warn", value=f"best={best}", iteration=current_iteration,
                    )
                    await self._transition(
                        mission_id, MissionStatus.STALLED,
                        error_log=(
                            f"{ERROR_CONVERGED_BELOW_TARGET} best={best} unbeaten for "
                            f"{pivot_engine.iters_since_best()} iters "
                            f"pivot_count={pivot_engine.pivot_count}"
                        ),
                    )
                    if not (
                        (plan or {}).get("path_verify")
                        or ((plan or {}).get("hyperparameters") or {}).get("path_verify")
                    ):
                        await self._crystallize(mission_id, plan, best)
                    self._terminate_sandbox(mission_id, "convergence stall")
                    return

                _unscored_iters = pivot_engine.consecutive_unscored_iters()
                _is_pv = bool(
                    (plan or {}).get("path_verify")
                    or ((plan or {}).get("hyperparameters") or {}).get("path_verify")
                )
                if (
                    not _is_pv
                    and mission.target_metric
                    and _unscored_iters >= MAX_CONSECUTIVE_UNSCORED_ITERS
                ):
                    _um = next(iter(pivot_target_metric(mission.target_metric, plan)), "")
                    logger.warning(
                        "LoopStateMachine: mission=%s stalled — %d consecutive iterations "
                        "produced no value for target metric '%s'; stopping",
                        mission_id, _unscored_iters, _um,
                    )
                    await emit_status(
                        mission_id,
                        f"Stalled — {_unscored_iters} consecutive iterations produced no '{_um}' metric",
                        event_type="warn", value="no_eval_metric", iteration=current_iteration,
                    )
                    await self._transition(
                        mission_id, MissionStatus.STALLED,
                        error_log=(
                            f"no_eval_metric: {_unscored_iters} consecutive iterations "
                            f"produced no value for target metric '{_um}'"
                        ),
                    )
                    self._terminate_sandbox(mission_id, "no_eval_metric stall")
                    return

                # ── MISSION STATE (Step 7.5) ──────────────────────────────
                mission_state.update(
                    mission_id,
                    iteration=current_iteration,
                    plan=plan,
                    metrics=current_metrics,
                )

                # ── REFINING ─────────────────────────────────────────────
                pivot_reason = None
                if not _pivot_reverted and pivot_engine.needs_pivot():
                    escalation = pivot_engine.escalation_level()
                    current_algo = (
                        canonicalize_algorithm(plan.get("algorithm", "PPO")) or plan.get("algorithm", "PPO")
                    )
                    plan["algorithm"] = current_algo
                    # Detect if the user's goal explicitly names an algorithm.
                    # If so, never switch algorithms — remap level 2 to reward shaping.
                    algo_locked = self._is_algorithm_locked(mission.goal, current_algo)
                    try:
                        pivot = await self._agent.propose_pivot(
                            current_metrics,
                            pivot_engine.history_snapshot(),
                            escalation_level=escalation,
                            current_algorithm=current_algo,
                            algorithm_locked=algo_locked,
                            current_policy_kwargs=plan.get("hyperparameters", {}).get("policy_kwargs"),
                            current_hyperparameters={
                                k: v for k, v in plan.get("hyperparameters", {}).items()
                                if k != "policy_kwargs"
                            } or None,
                            current_env_kwargs=plan.get("env_kwargs") or None,
                            best_policy_kwargs=pivot_engine.best_policy_kwargs(),
                            best_metric_value=pivot_engine.best_metric_value(),
                            best_metric_iteration=pivot_engine.best_metric_iteration(),
                            tried_architectures=plan.get("all_arches_tried") or None,
                            env_id=plan.get("env_id") or "",
                        )
                    except Exception as exc:
                        # A malformed LLM response (e.g. invalid JSON that survived
                        # _generate_structured's own retries) must not kill the whole
                        # mission — confirmed via a real incident where this crashed
                        # a 370-iteration run. Fall back to a no-op pivot dict, which
                        # flows through the existing "no-op pivot detected" branch
                        # below exactly like a real pivot proposing zero changes
                        # would: escalates the pivot count and continues training
                        # with the current plan, instead of aborting.
                        logger.error(
                            "LoopStateMachine: propose_pivot failed for mission=%s (escalation=%d): %s — "
                            "treating as no-op pivot this cycle",
                            mission_id, escalation, exc,
                        )
                        await emit_status(
                            mission_id, "Pivot proposal failed — continuing with current plan",
                            event_type="warn", value=str(exc)[:200], iteration=current_iteration,
                        )
                        pivot = {"reason": "pivot proposal failed", "adjustments": {}}
                    pivot_engine.record_pivot()
                    await self._save_pivot_count(mission_id, pivot_engine.pivot_count)
                    pivot = self._normalize_pivot(pivot)
                    adjustments = self._clamp_rl_adjustments(
                        pivot.get("adjustments", {}), plan.get("task_type", "rl")
                    )
                    # dpo/grpo dispatch is recipe-authoritative (code_generator.
                    # _resolve_hyperparams): the ONLY pivot levers that survive to
                    # the training command are the preference-pair sampling knobs.
                    # Strip everything else the LLM proposed — env_kwargs, net_arch,
                    # algorithm switches, stray hyperparameters — so the stored plan
                    # and the pivot telemetry don't advertise changes that never
                    # actually happen (real incident: mission 15a1d093 iter 4 pivot
                    # logged Snake reward-shaping env_kwargs on a DPO mission).
                    if plan.get("task_type") in ("dpo", "grpo", "agrpo", "distill", "rft", "opd", "rlcd", "prompt"):
                        _safelist = _FINETUNE_PIVOT_KEYS_BY_TASK.get(plan.get("task_type"), frozenset())
                        # Choice-facing empty-rationale RLCD: no sampling levers —
                        # num_generations must remain 1 (live readout posts "").
                        _empty_rationale = bool(
                            (plan.get("hyperparameters") or {}).get("empty_rationale")
                        )
                        if plan.get("task_type") == "rlcd" and _empty_rationale:
                            _safelist = frozenset()
                        _dropped = {k for k in adjustments if k not in _safelist}
                        if _dropped:
                            logger.warning(
                                "LoopStateMachine: dropping non-safelist pivot keys for %s: %s",
                                plan.get("task_type"), sorted(_dropped),
                            )
                        # Per-task ranges (code_generator._FINETUNE_PIVOT_RANGES_BY_TASK)
                        # — not the flat _FINETUNE_PIVOT_RANGES table, which still has
                        # temp≤1.5 and let OPD pivots on 7b6c78a6 push past the 1.0
                        # ceiling Phase 89 set in the recipe clamp.
                        from backend.agent.code_generator import _clamp_finetune_pivot_hp
                        adjustments = _clamp_finetune_pivot_hp(
                            plan.get("task_type"),
                            {k: v for k, v in adjustments.items() if k in _safelist},
                            empty_rationale=_empty_rationale,
                        )
                        for _stray in ("env_kwargs", "policy_kwargs", "algorithm"):
                            pivot.pop(_stray, None)
                    # Drop keys that aren't valid for the current algorithm so
                    # PPO-specific params (ent_coef, vf_coef) never land in a DQN pivot.
                    _valid_pivot_keys = CodeGenerator.valid_algo_keys(current_algo)
                    if _valid_pivot_keys:
                        _invalid = {k for k in adjustments if k not in _valid_pivot_keys}
                        if _invalid:
                            logger.warning(
                                "LoopStateMachine: dropping %d invalid pivot keys for %s: %s",
                                len(_invalid), current_algo, sorted(_invalid),
                            )
                            adjustments = {k: v for k, v in adjustments.items() if k in _valid_pivot_keys}

                    # Filter out HP adjustments identical to current values.
                    # Compare as float to handle LLM returning "0.0005" (str) vs 0.0005 (float).
                    def _hp_changed(k: str, proposed) -> bool:
                        current = plan["hyperparameters"].get(k)
                        if current is None:
                            return True
                        try:
                            return float(current) != float(proposed)
                        except (TypeError, ValueError):
                            return current != proposed

                    real_adjustments = {
                        k: v for k, v in adjustments.items()
                        if _hp_changed(k, v)
                    }
                    # Never switch algorithms when the user explicitly named one in the goal.
                    # Unnamed goals: a "switch" to an alias of the current algo (SB3 PPO → PPO)
                    # is not a switch — force a real different trainer once at level 2+.
                    proposed_algo, algo_changed = self._resolve_pivot_algorithm(
                        goal=mission.goal,
                        current_algorithm=current_algo,
                        proposed_algorithm=pivot.get("algorithm"),
                        escalation=escalation,
                        tried_algorithms=plan.get("all_algos_tried") or [],
                        env_id=plan.get("env_id") or "",
                        task_type=plan.get("task_type", "rl"),
                        trainer_type=plan.get("trainer_type") or "",
                    )
                    if algo_changed:
                        pivot["algorithm"] = proposed_algo
                    elif (
                        algo_locked
                        and pivot.get("algorithm")
                        and canonicalize_algorithm(pivot.get("algorithm")) != current_algo
                    ):
                        logger.info(
                            "LoopStateMachine: ignoring algo switch %s→%s — algorithm locked by goal",
                            current_algo, pivot.get("algorithm"),
                        )
                    _proposed_pky = self._clamp_net_arch(pivot.get("policy_kwargs"))
                    _current_pky = plan.get("hyperparameters", {}).get("policy_kwargs")
                    # Algorithm-locked goals (e.g. "Train a … PPO agent") cannot switch
                    # trainers. Forcing novel net_arch at L1/L4 then skips warm-start
                    # (exact shape match) — mission 22e4753e: 23 cold starts, solve_rate
                    # stuck at {0, 0.05}. Under lock, only HP + pivot-writable env_kwargs.
                    _proposed_pky = self._drop_arch_if_algorithm_locked(
                        algo_locked, _proposed_pky, _current_pky,
                    )
                    if _proposed_pky is None:
                        pivot.pop("policy_kwargs", None)
                    _gated_pky = self._gate_arch_proposal(
                        escalation,
                        _proposed_pky,
                        _current_pky,
                        pivot_engine.best_policy_kwargs(),
                    )
                    if _proposed_pky and _gated_pky is None:
                        logger.warning(
                            "LoopStateMachine: dropping net_arch %s at escalation=%d "
                            "(level 0 is HP-only, or shrink vs best %s)",
                            _proposed_pky, escalation, pivot_engine.best_policy_kwargs(),
                        )
                        pivot.pop("policy_kwargs", None)
                    _proposed_pky = _gated_pky
                    _recent_arches = plan.get("recent_arches", [])
                    # At deep-plateau escalation, also reject anything from the FULL
                    # mission history (not just the last-5 oscillation window) — the
                    # whole point of level 4 is forcing genuine novelty; re-proposing
                    # an architecture tried 20 pivots ago is exactly what it exists
                    # to prevent (see PivotEngine.ESCALATION_FORCE_NOVEL).
                    _all_tried = plan.get("all_arches_tried", []) if escalation >= 4 else []
                    _arch_oscillation = bool(
                        _proposed_pky and (_proposed_pky in _recent_arches or _proposed_pky in _all_tried)
                    )
                    if _arch_oscillation:
                        logger.warning(
                            "LoopStateMachine: arch oscillation detected — proposed %s already tried "
                            "(recent=%s%s); suppressing",
                            _proposed_pky, _recent_arches,
                            f", full_history={_all_tried}" if escalation >= 4 else "",
                        )
                        # Deep plateau (level 4): blocking a bad repeat isn't enough on
                        # its own — a real incident showed the LLM re-proposing the
                        # identical already-abandoned architecture 11 pivots in a row
                        # despite an explicit prompt instruction not to, stalling the
                        # mission on pure suppression with no forward progress. Pick a
                        # genuinely untried architecture deterministically instead of
                        # just discarding the proposal and hoping the next LLM attempt
                        # does better. Only supported for RL's list-style net_arch
                        # (SB3); DPO/GRPO's dict-style net_arch isn't in scope — no
                        # evidence of the same repeated-oscillation failure there.
                        # Skip the force when algorithm-locked (would only cold-start).
                        _forced_arch = None
                        if not algo_locked:
                            _forced_arch = self._pick_untried_net_arch(
                                list(_recent_arches) + list(_all_tried), _current_pky
                            )
                        if _forced_arch is not None:
                            logger.info(
                                "LoopStateMachine: deep-plateau fallback — forcing untried "
                                "net_arch=%s after repeated oscillation", _forced_arch,
                            )
                            _proposed_pky = {"net_arch": _forced_arch}
                            _arch_oscillation = False
                        else:
                            _proposed_pky = None
                            pivot.pop("policy_kwargs", None)
                    arch_changed = bool(
                        _proposed_pky and
                        _proposed_pky != _current_pky and
                        not _arch_oscillation
                    )
                    # Downstream code reads pivot["policy_kwargs"] directly — keep it in
                    # sync with the clamped/deep-plateau-forced value computed above.
                    if _proposed_pky is not None:
                        pivot["policy_kwargs"] = _proposed_pky
                    # Apply env_kwargs through the preserve helper so recipe-owned keys
                    # (Rubik scramble_moves) cannot change; compare post-clamp result.
                    _applied_env = None
                    if pivot.get("env_kwargs"):
                        _applied_env = self._apply_pivot_env_kwargs(
                            plan.get("env_kwargs") or {},
                            pivot["env_kwargs"],
                            plan.get("env_id", ""),
                        )
                    env_kwargs_changed = bool(
                        _applied_env is not None and _applied_env != (plan.get("env_kwargs") or {})
                    )

                    # No-op pivot: nothing actually changed — force escalation and skip
                    if not real_adjustments and not algo_changed and not arch_changed and not env_kwargs_changed:
                        logger.warning(
                            "LoopStateMachine: no-op pivot detected (all proposed values identical to current) — "
                            "escalating pivot count without applying; escalation=%d", escalation,
                        )
                        pivot_engine.record_pivot()  # double-count to escalate faster
                        await self._save_pivot_count(mission_id, pivot_engine.pivot_count)
                        await emit_status(
                            mission_id, "Pivot skipped — no changes proposed",
                            event_type="warn",
                            value=f"escalation now {pivot_engine.escalation_level()}",
                            iteration=current_iteration,
                        )
                        pivot_reason = None  # don't regenerate code
                    else:
                        # Snapshot before mutating so display shows old→new correctly
                        old_hps = {k: plan["hyperparameters"].get(k) for k in real_adjustments}
                        # Before any arch/algo change: arm regression detector
                        # Before any arch change: arm regression against this trainer's
                        # best. Do not arm on an algorithm switch — the new trainer's
                        # first scores will lose to the old peak (8bb85cc5).
                        if arch_changed and not algo_changed:
                            plan["_pre_pivot_hps"] = dict(plan.get("hyperparameters", {}))
                            plan["_pre_pivot_best_score"] = pivot_engine.search_best_value()
                            plan["_pre_pivot_algorithm"] = current_algo
                            plan["_arch_pivot_iteration"] = current_iteration
                            pivot_engine.record_arch_pivot_baseline()
                            self._sync_regression_plan_fields(plan, pivot_engine)
                            await self._save_pivot_pre_best(mission_id, pivot_engine._pre_pivot_best)
                        elif algo_changed:
                            await self._save_pivot_pre_best(mission_id, None)
                        plan["hyperparameters"].update(real_adjustments)
                        if arch_changed:
                            # Track the outgoing arch so future pivots back to it are suppressed
                            _recent = list(plan.get("recent_arches", []))
                            if _current_pky is not None and _current_pky not in _recent:
                                _recent.append(_current_pky)
                            plan["recent_arches"] = _recent[-5:]
                            # Uncapped full-mission history — distinct from recent_arches
                            # (last 5, for immediate-oscillation suppression). Used to give
                            # a level-4 deep-plateau pivot the complete "already tried and
                            # failed" list, not just what's happened recently.
                            _all_tried_now = list(plan.get("all_arches_tried", []))
                            if _current_pky is not None and _current_pky not in _all_tried_now:
                                _all_tried_now.append(_current_pky)
                            plan["all_arches_tried"] = _all_tried_now
                            plan["hyperparameters"]["policy_kwargs"] = pivot["policy_kwargs"]
                            # Reset best_score.txt so the new architecture can save its own
                            # checkpoint. Without this, the old peak score blocks best_model.zip
                            # from ever being written by the new architecture.
                            best_score_path = os.path.join(
                                settings.data_path, "missions", mission_id,
                                "checkpoints", "best_score.txt",
                            )
                            try:
                                with open(best_score_path, "w") as _f:
                                    _f.write("-inf")
                                logger.info(
                                    "LoopStateMachine: reset best_score.txt after net_arch pivot for mission=%s",
                                    mission_id,
                                )
                            except Exception as _e:
                                logger.warning("LoopStateMachine: could not reset best_score.txt: %s", _e)
                        if algo_changed:
                            logger.info(
                                "LoopStateMachine: algorithm switch %s → %s",
                                current_algo, pivot["algorithm"],
                            )
                            _tried_algos = list(plan.get("all_algos_tried") or [])
                            if current_algo and current_algo not in _tried_algos:
                                _tried_algos.append(current_algo)
                            plan["all_algos_tried"] = _tried_algos
                            plan["algorithm"] = pivot["algorithm"]
                            # Drop leftover reward shaping / PPO-prior HPs from the
                            # previous trainer and restart the escalation ladder.
                            self._reset_search_after_algorithm_switch(
                                plan, pivot_engine, pivot["algorithm"],
                            )
                            await self._save_pivot_count(mission_id, 0)
                            # Same-pivot env_kwargs are almost always the wrong env
                            # (Snake keys on a Seaquest switch). Skip them.
                            env_kwargs_changed = False
                            # Reset best_score so the new algorithm can save its own checkpoint
                            best_score_path = os.path.join(
                                settings.data_path, "missions", mission_id,
                                "checkpoints", "best_score.txt",
                            )
                            try:
                                with open(best_score_path, "w") as _f:
                                    _f.write("-inf")
                                logger.info(
                                    "LoopStateMachine: reset best_score.txt after algo switch for mission=%s",
                                    mission_id,
                                )
                            except Exception as _e:
                                logger.warning("LoopStateMachine: could not reset best_score.txt: %s", _e)
                        if env_kwargs_changed and _applied_env is not None:
                            plan["env_kwargs"] = _applied_env
                            logger.info(
                                "LoopStateMachine: reward reshape applied: %s",
                                plan["env_kwargs"],
                            )
                        pivot_reason = pivot.get("reason", "plateau detected")
                        # Persist the pivot-modified plan so a restart resumes with
                        # the new HPs/algo/env_kwargs rather than re-planning fresh.
                        await self._save_plan(mission_id, plan)
                        skip_replan_in_memory = True
                        # Build a compact changes summary for the event stream
                        change_parts = []
                        if algo_changed:
                            change_parts.append(f"algo: {current_algo}→{pivot['algorithm']}")
                        if real_adjustments:
                            hp_strs = []
                            for k, v in real_adjustments.items():
                                old_v = old_hps.get(k)
                                hp_strs.append(f"{k}: {old_v}→{v}" if old_v is not None else f"{k}={v}")
                            change_parts.append(", ".join(hp_strs))
                        if arch_changed:
                            arch = pivot["policy_kwargs"].get("net_arch")
                            if arch:
                                change_parts.append(f"net_arch: {arch}")
                        if env_kwargs_changed and _applied_env is not None:
                            # Log post-clamp applied kwargs — not the raw LLM proposal
                            # (22e4753e logged scramble_moves=10 that never landed).
                            env_strs = [f"{k}={v}" for k, v in _applied_env.items()]
                            change_parts.append(f"env_kwargs: {{{', '.join(env_strs)}}}")
                        changes_summary = " | ".join(change_parts) if change_parts else "hyperparameter adjustment"
                        pivot_value = f"{pivot_reason} | changes: {changes_summary}"
                        logger.info(
                            "LoopStateMachine: pivot applied (escalation=%d): %s | algo=%s | adjustments: %s | policy_kwargs: %s",
                            escalation, pivot_reason, plan.get("algorithm"), real_adjustments, pivot.get("policy_kwargs"),
                        )
                        await emit_status(
                            mission_id, "Pivot triggered",
                            event_type="pivot",
                            value=pivot_value,
                            iteration=current_iteration,
                        )

                # Preserve current plan for next iteration — only re-plan when a
                # pivot fires (skip_replan_in_memory already True in that path)
                # or on the very first iteration (plan freshly generated above).
                if not skip_replan_in_memory:
                    skip_replan_in_memory = True

                # Always persist the current plan so a service restart loads the
                # most recent state (including env_kwargs from prior pivots).
                # Pivot iterations already call _save_plan above; this covers the
                # non-pivot case where env_kwargs / HPs haven't changed.
                if plan is not None:
                    await self._save_plan(mission_id, plan)

                # ── SESSION SUMMARY (Step 7.3) ────────────────────────────
                session_summary.write_session_summary(
                    mission_id=mission_id,
                    iteration=current_iteration,
                    goal=mission.goal,
                    algorithm=plan.get("algorithm", "unknown"),
                    current_metrics=current_metrics,
                    manifest_summary=manifest.summary(),
                    pivot_applied=pivot_reason,
                )

                self._agent.flush_iteration_context()
                await self._increment_iteration(mission_id)
                current_iteration += 1

            except asyncio.CancelledError:
                self._terminate_sandbox(mission_id, "cancel")
                if self._user_cancelled:
                    logger.info(
                        "LoopStateMachine: mission=%s cancelled by user — marking failed",
                        mission_id,
                    )
                    await self._transition(
                        mission_id, MissionStatus.FAILED,
                        error_log=f"{ERROR_CANCELLED_BY_USER} stop requested",
                    )
                    return
                logger.info(
                    "LoopStateMachine: mission=%s cancelled (shutdown) — terminating sandbox and resetting to pending",
                    mission_id,
                )
                await self._transition(mission_id, MissionStatus.PENDING)
                raise  # propagate so asyncio knows the task is done

            except Exception as e:
                logger.exception("LoopStateMachine: unhandled error in mission=%s: %s", mission_id, e)
                self._terminate_sandbox(mission_id, "failure")
                await emit_status(mission_id, "Mission failed", event_type="error", value=str(e))
                await self._transition(
                    mission_id, MissionStatus.FAILED,
                    error_log=f"{ERROR_UNHANDLED} {e}",
                )
                return

    def _terminate_sandbox(self, mission_id: str, context: str) -> None:
        """Kill this mission's sandbox and drop it from the manager registry.

        Called on every loop exit — cancel, failure, and the two terminal-success
        paths (COMPLETED / STALLED). Without it, a completed mission's sandbox
        lingers in `SandboxManager._sandboxes` (keyed by mission_id, so nothing
        evicts it) and shows up as a phantom mission in the Nodes panel until the
        backend restarts. Best-effort — the training process has almost always
        already exited by the time we get here.
        """
        try:
            self._sandbox.terminate(mission_id)
        except Exception as exc:
            logger.warning(
                "LoopStateMachine: sandbox terminate on %s failed for mission=%s: %s",
                context, mission_id, exc,
            )

    # ── DB helpers ─────────────────────────────────────────────────────────────

    async def _cancel_stale_gates(self, mission_id: str) -> None:
        """Reject any pending approval gates left by a previous loop instance."""
        async with AsyncSessionLocal() as session:
            async with session.begin():
                result = await session.execute(
                    select(ApprovalGate).where(
                        ApprovalGate.mission_id == mission_id,
                        ApprovalGate.status == ApprovalStatus.PENDING.value,
                    )
                )
                stale = result.scalars().all()
                for gate in stale:
                    gate.status = ApprovalStatus.REJECTED.value
                    logger.info("LoopStateMachine: cancelled stale gate=%s for mission=%s", gate.id, mission_id)

    async def _load_mission(self, mission_id: str) -> Optional[Mission]:
        async with AsyncSessionLocal() as session:
            return await session.get(Mission, mission_id)

    #: Statuses that end a mission's run — reaching one stamps completed_at.
    #: PENDING (from a cancel) is deliberately absent: the mission resumes later.
    _TERMINAL_STATUSES = frozenset(
        {MissionStatus.COMPLETED, MissionStatus.FAILED, MissionStatus.STALLED}
    )

    async def _transition(
        self, mission_id: str, status: MissionStatus, error_log: Optional[str] = None,
    ) -> None:
        values: dict = {"status": status.value}
        if status in self._TERMINAL_STATUSES:
            values["completed_at"] = datetime.now(timezone.utc)
        if error_log is not None:
            # A terminal transition that knows WHY should say so. Missions that
            # died in a crash-loop historically left error_log null because each
            # crash re-planned instead of terminating (see the note in
            # _resolve_adapter_or_bare), which left no record of the cause.
            values["error_log"] = error_log
        async with AsyncSessionLocal() as session:
            async with session.begin():
                await session.execute(
                    update(Mission)
                    .where(Mission.id == mission_id)
                    .values(**values)
                )
        logger.info("LoopStateMachine: mission=%s → %s", mission_id, status.value)

    def _write_local_experiment_manifest(
        self,
        mission_id: str,
        plan: dict,
        *,
        iteration: Optional[int] = None,
        current_metrics: Optional[dict] = None,
        best_metric: Optional[float] = None,
    ) -> None:
        """Emit ``experiment_manifest.json`` under the mission checkpoints dir."""
        from astrarl.experiment_manifest import write_experiment_manifest

        ckpt_dir = os.path.join(
            settings.data_path, "missions", mission_id, "checkpoints",
        )
        hp = dict(plan.get("hyperparameters") or {})
        step_metrics: dict[str, Any] = {
            "iteration": iteration if iteration is not None else plan.get("iteration"),
            "best_metric": best_metric if best_metric is not None else plan.get("best_metric"),
        }
        if current_metrics:
            step_metrics["current_metrics"] = dict(current_metrics)
        from astrarl.experiment_manifest import build_criterion

        report_window = hp.get("report_window_steps")
        if report_window in (None, ""):
            report_window = hp.get("iters")
        write_experiment_manifest(
            ckpt_dir,
            recipe={
                "name": plan.get("recipe") or plan.get("recipe_name") or "",
                "task_type": plan.get("task_type") or "",
            },
            hyperparams=hp,
            dataset_id=str(plan.get("dataset_id") or hp.get("dataset_id") or ""),
            dataset_rev=plan.get("dataset_rev") or hp.get("dataset_rev") or "",
            suite_id=str(
                plan.get("eval_suite") or plan.get("suite_id") or hp.get("eval_suite") or ""
            ),
            suite_rev=plan.get("suite_rev") or hp.get("suite_rev") or "",
            warm_start_adapter=str(
                plan.get("resume_adapter")
                or plan.get("last_checkpoint_path")
                or hp.get("adapter")
                or ""
            ),
            learner_id=str(plan.get("learner_id") or ""),
            task_type=str(plan.get("task_type") or ""),
            step_metrics=step_metrics,
            criterion=build_criterion(
                reward_schema=str(hp.get("reward_schema") or ""),
                report_window_steps=report_window if report_window not in (None, "") else "",
                path_verify=bool(plan.get("path_verify") or hp.get("path_verify")),
                oracle_id=str(plan.get("suite_id") or hp.get("eval_suite") or ""),
            ),
            extra={
                "mission_id": mission_id,
                "report_window_steps": report_window,
            },
        )

    async def _save_plan(self, mission_id: str, plan: dict) -> None:
        async with AsyncSessionLocal() as session:
            async with session.begin():
                await session.execute(
                    update(Mission).where(Mission.id == mission_id).values(current_plan=plan)
                )

    async def _save_sandbox_ids(
        self,
        mission_id: str,
        pid: Optional[int],
        container_id: Optional[str],
        remote_pid: Optional[int] = None,
    ) -> None:
        async with AsyncSessionLocal() as session:
            async with session.begin():
                await session.execute(
                    update(Mission)
                    .where(Mission.id == mission_id)
                    .values(subprocess_pid=pid, container_id=container_id, remote_pid=remote_pid)
                )

    def _load_persisted_best(self, mission_id: str, mission) -> Optional[float]:
        """Return the best known metric from all available sources (min for loss, max for score)."""
        candidates = []
        metric_name = next(
            iter(pivot_target_metric(mission.target_metric, getattr(mission, "current_plan", None))), None
        )
        is_loss = bool(metric_name and metric_is_lower_better(metric_name))
        # best_score.txt is written by the training callback and always stores mean_reward.
        # Only use it when the target metric IS mean_reward; otherwise it would corrupt
        # custom targets like lines_cleared with a negative reward value.
        if metric_name in (None, "mean_reward"):
            score_file = os.path.join(
                settings.data_path, "missions", mission_id, "checkpoints", "best_score.txt"
            )
            try:
                candidates.append(float(open(score_file).read().strip()))
            except Exception:
                pass
        # Checkpoint metadata json (written by SFTTrainer or NLP post-training)
        meta_file = os.path.join(
            settings.data_path, "missions", mission_id, "checkpoints", "best", "checkpoint_metadata.json"
        )
        if os.path.isfile(meta_file) and metric_name:
            try:
                with open(meta_file) as f:
                    meta = json.load(f)
                    if metric_name in meta:
                        candidates.append(float(meta[metric_name]))
            except Exception:
                pass
        # From DB — for custom (non-mean_reward) targets only trust DB when an actual
        # goal metric eval has run (best_metric_iteration is set); without it the DB
        # value may have been seeded from training-time telemetry posts.
        try:
            if mission.best_metric_value:
                db_val = float(mission.best_metric_value)
                if metric_name == "mean_reward":
                    candidates.append(db_val)
                elif is_loss or (db_val >= 0 and mission.best_metric_iteration is not None):
                    candidates.append(db_val)
        except Exception:
            pass
        # Telemetry scan is only valid for mean_reward — for custom goal metrics like
        # lines_cleared or food_eaten the training script posts those as live training
        # signals (mean per N episodes), which would corrupt best_metric_value.
        # Custom goal metrics are authoritative only from _run_goal_metric_eval → DB.
        if metric_name == "mean_reward":
            all_telem = self._read_telemetry_metrics(mission_id, offset=0)
            if metric_name in all_telem:
                candidates.append(all_telem[metric_name])
        return (min(candidates) if is_loss else max(candidates)) if candidates else None

    def _load_goal_metric_history(self, mission_id: str, metric_name: str) -> list[dict]:
        """Read per-iteration goal metric values from telemetry.jsonl for history replay."""
        tel_path = os.path.join(settings.data_path, "missions", mission_id, "telemetry.jsonl")
        if not os.path.isfile(tel_path):
            return []
        entries: dict[int, float] = {}
        try:
            with open(tel_path) as f:
                for line in f:
                    try:
                        e = json.loads(line)
                    except Exception:
                        continue
                    if e.get("type") == "metric" and e.get("name") == metric_name:
                        it = e.get("iteration")
                        val = e.get("value")
                        if it is not None and val is not None:
                            # Keep the value from the last entry per iteration
                            entries[int(it)] = float(val)
        except Exception:
            return []
        return [{"iteration": it, metric_name: val} for it, val in sorted(entries.items())]

    def _save_iteration_checkpoint(self, mission_id: str, iteration: int) -> None:
        """Copy best_model.{zip,pth} → iter/checkpoint_iter_{N}.{zip,pth} and prune old ones."""
        import glob
        checkpoint_dir = os.path.join(settings.data_path, "missions", mission_id, "checkpoints")
        # Support both SB3 (.zip) and PyTorch Actor-Critic (.pth) best models
        best_pth = os.path.join(checkpoint_dir, "best_model.pth")
        best_zip = os.path.join(checkpoint_dir, "best_model.zip")
        if os.path.exists(best_pth):
            best_src, ext = best_pth, ".pth"
        elif os.path.exists(best_zip):
            best_src, ext = best_zip, ".zip"
        else:
            return
        iter_dir = os.path.join(checkpoint_dir, "iter")
        os.makedirs(iter_dir, exist_ok=True)
        dest = os.path.join(iter_dir, f"checkpoint_iter_{iteration}{ext}")
        try:
            shutil.copy2(best_src, dest)
            logger.info(
                "LoopStateMachine: saved checkpoint_iter_%d for mission=%s", iteration, mission_id
            )
        except Exception as _e:
            logger.warning("LoopStateMachine: could not save iter checkpoint: %s", _e)
            return
        # Prune checkpoints beyond the rolling window (match both extensions)
        try:
            all_iter = sorted(
                glob.glob(os.path.join(iter_dir, f"checkpoint_iter_*{ext}")),
                key=lambda p: int(os.path.basename(p).replace("checkpoint_iter_", "").replace(ext, "")),
            )
            for old in all_iter[:-ITER_CHECKPOINT_WINDOW]:
                os.remove(old)
                logger.info("LoopStateMachine: pruned %s", os.path.basename(old))
        except Exception as _e:
            logger.warning("LoopStateMachine: could not prune iter checkpoints: %s", _e)

    async def _save_best_metric(
        self,
        mission_id: str,
        value: Optional[float],
        best_iteration: Optional[int] = None,
    ) -> None:
        if value is None:
            return
        updates: dict = {"best_metric_value": str(value)}
        if best_iteration is not None:
            updates["best_metric_iteration"] = best_iteration
        async with AsyncSessionLocal() as session:
            async with session.begin():
                await session.execute(
                    update(Mission).where(Mission.id == mission_id).values(**updates)
                )

    async def _save_current_metric(self, mission_id: str, value: Optional[float]) -> None:
        if value is None:
            return
        async with AsyncSessionLocal() as session:
            async with session.begin():
                await session.execute(
                    update(Mission)
                    .where(Mission.id == mission_id)
                    .values(current_metric_value=str(value))
                )

    async def _save_pivot_count(self, mission_id: str, count: int) -> None:
        async with AsyncSessionLocal() as session:
            async with session.begin():
                await session.execute(
                    update(Mission)
                    .where(Mission.id == mission_id)
                    .values(pivot_escalation_count=count)
                )

    async def _save_pivot_pre_best(self, mission_id: str, value: Optional[float]) -> None:
        async with AsyncSessionLocal() as session:
            async with session.begin():
                await session.execute(
                    update(Mission)
                    .where(Mission.id == mission_id)
                    .values(pivot_pre_best=str(value) if value is not None else None)
                )

    async def _save_best_policy_kwargs(self, mission_id: str, kwargs: Optional[dict]) -> None:
        if kwargs is None:
            return
        async with AsyncSessionLocal() as session:
            async with session.begin():
                await session.execute(
                    update(Mission)
                    .where(Mission.id == mission_id)
                    .values(best_policy_kwargs=kwargs)
                )

    async def _save_last_checkpoint_path(self, mission_id: str, path: Optional[str]) -> None:
        if path is None:
            return
        async with AsyncSessionLocal() as session:
            async with session.begin():
                await session.execute(
                    update(Mission)
                    .where(Mission.id == mission_id)
                    .values(last_checkpoint_path=path)
                )

    async def _load_last_checkpoint_path(self, mission_id: str) -> Optional[str]:
        async with AsyncSessionLocal() as session:
            result = await session.execute(
                select(Mission.last_checkpoint_path).where(Mission.id == mission_id)
            )
            return result.scalar_one_or_none()

    # Whole-word patterns for algorithms the user can name in a goal.
    # Longer/more-specific labels first so LOOKAHEAD_DQN does not also match DQN.
    _NAMED_ALGO_PATTERNS: list = [
        ("LOOKAHEAD_DQN", r"\bLOOKAHEAD[_\s-]?DQN\b"),
        ("LOOKAHEAD_PPO", r"\bLOOKAHEAD[_\s-]?PPO\b"),
        ("LOOKAHEAD_A2C", r"\bLOOKAHEAD[_\s-]?A2C\b"),
        ("ActorCritic", r"\bactor[_\s-]?critic\b"),
        ("PPO", r"\b(?:SB3\s+)?PPO\b"),
        ("DQN", r"\b(?:SB3\s+)?DQN\b"),
        ("A2C", r"\b(?:SB3\s+)?A2C\b"),
        ("SAC", r"\bSAC\b"),
        ("TD3", r"\bTD3\b"),
    ]

    _DISCRETE_SWITCH_ALGOS = ("DQN", "PPO", "A2C")
    _CONTINUOUS_SWITCH_ALGOS = ("SAC", "TD3")

    @staticmethod
    def _is_algorithm_locked(goal: str, current_algorithm: str) -> bool:
        """Return True if the goal explicitly names the current algorithm.

        When a user writes "Train a Snake-v0 DQN agent …", switching to PPO
        would violate their intent. Aliases ("SB3 PPO") collapse to the same
        trainer as the canonical name so a PPO-titled mission stays locked.
        """
        named = LoopStateMachine._named_algorithm_in_goal(goal)
        if not named:
            return False
        current = canonicalize_algorithm(current_algorithm) or current_algorithm
        return bool(current) and named == current

    @classmethod
    def _named_algorithm_in_goal(cls, goal: str) -> Optional[str]:
        """Return the canonical algorithm the goal names, or None if unnamed."""
        if not goal:
            return None
        for canon, pattern in cls._NAMED_ALGO_PATTERNS:
            if re.search(pattern, goal, re.IGNORECASE):
                return canon
        return None

    @staticmethod
    def _looks_like_learner_id(use_case: str) -> bool:
        """Lead Agent sometimes stamps learner_id (mlx_dpo) into use_case — reject."""
        uc = (use_case or "").strip().lower()
        if not uc:
            return False
        if uc.startswith("mlx_"):
            return True
        if uc in {
            "sb3_ppo", "sb3_dqn", "sb3_sac", "sb3_td3",
            "actor_critic", "hstu", "lstm",
        }:
            return True
        return False

    @classmethod
    def _ensure_plan_use_case(cls, plan: dict, mission) -> None:
        """Bind product plugin from create/goal onto plan.hyperparameters before codegen.

        Create-time / goal markers always win over Lead Agent. Real incident:
        smoke goal text mentions astratune.make(\"mlx_dpo\") and the planner
        wrote use_case=mlx_dpo, which Mini then tried to import as a product
        module (e81bc959).
        """
        from backend.services.mission_service import (
            infer_use_case_from_goal,
            _inject_use_case_into_plan,
        )

        seeded = None
        cp = mission.current_plan if isinstance(getattr(mission, "current_plan", None), dict) else None
        if cp:
            cp_hp = cp.get("hyperparameters") if isinstance(cp.get("hyperparameters"), dict) else {}
            seeded = str(cp_hp.get("use_case") or "").strip() or None
            if not seeded:
                for stage in cp.get("stages") or []:
                    if not isinstance(stage, dict):
                        continue
                    shp = stage.get("hyperparameters") if isinstance(stage.get("hyperparameters"), dict) else {}
                    seeded = str(shp.get("use_case") or "").strip() or None
                    if seeded:
                        break
        if not seeded:
            seeded = infer_use_case_from_goal(getattr(mission, "goal", None) or "")
        if seeded and not cls._looks_like_learner_id(seeded):
            _inject_use_case_into_plan(plan, seeded)
            return
        hp = plan.get("hyperparameters") if isinstance(plan.get("hyperparameters"), dict) else {}
        planned = str(hp.get("use_case") or "").strip()
        if planned and cls._looks_like_learner_id(planned):
            hp = dict(hp)
            hp.pop("use_case", None)
            plan["hyperparameters"] = hp

    @classmethod
    def _seed_plan_algorithm(cls, plan: dict, goal: str) -> dict:
        """On a fresh plan: honor a named algo; otherwise take the env recipe.

        Real incident: untitled Seaquest missions ("… RL agent …") let the
        Lead Agent default to "SB3 PPO" even though minatar_seaquest_dqn_v1
        is DQN. Unnamed goals should start from the recipe, not the PPO prior
        in the planning prompt.
        """
        if (plan.get("task_type") or "rl") != "rl":
            if plan.get("algorithm"):
                canon = canonicalize_algorithm(plan["algorithm"])
                if canon:
                    plan["algorithm"] = canon
            return plan
        named = cls._named_algorithm_in_goal(goal)
        if named:
            plan["algorithm"] = named
            return cls._apply_recipe_hyperparameters(plan)
        env_id = plan.get("env_id") or ""
        recipe_algo = canonicalize_algorithm(
            (_load_recipe_for_env(env_id, recipe=plan.get("recipe")) or {}).get("algorithm") or ""
        )
        if recipe_algo:
            plan["algorithm"] = recipe_algo
        elif plan.get("algorithm"):
            canon = canonicalize_algorithm(plan["algorithm"])
            if canon:
                plan["algorithm"] = canon
        return cls._apply_recipe_hyperparameters(plan)

    @classmethod
    def _apply_finetune_recipe_plan(cls, plan: dict) -> dict:
        """Force recipe YAML HPs + learner_id onto a finetune plan.

        Lead Agent / critic must not invent LoRA knobs for recipe-dispatched
        dpo/grpo/sft missions. Preserves create-time ``use_case`` and any
        orchestrator-only keys the recipe did not pin (e.g. FailSlice focus).
        """
        recipe_name = str(plan.get("recipe") or "").strip()
        if not recipe_name:
            return plan
        recipe = _load_recipe_for_env(recipe_name, recipe=recipe_name) or {}
        if not recipe:
            recipe = _load_recipe_for_env(recipe_name) or {}
        if not recipe:
            return plan
        prev_hp = plan.get("hyperparameters") if isinstance(plan.get("hyperparameters"), dict) else {}
        use_case = str((prev_hp or {}).get("use_case") or "").strip()
        hp = dict(recipe.get("hyperparameters") or {})
        if use_case:
            hp["use_case"] = use_case
        for _k in ("focus_cases", "force_gold_cases", "cases"):
            if _k in (recipe.get("hyperparameters") or {}):
                continue
            if prev_hp.get(_k):
                hp[_k] = prev_hp[_k]
        plan["hyperparameters"] = hp
        if recipe.get("task_type"):
            plan["task_type"] = recipe["task_type"]
        for _k in ("learner_id", "gym_id", "env_id", "algorithm"):
            if recipe.get(_k):
                plan[_k] = recipe[_k]
        return plan

    @classmethod
    def _apply_recipe_hyperparameters(cls, plan: dict) -> dict:
        """Replace plan HPs with the matching recipe, or strip foreign-algo keys.

        Real incident: a locked Seaquest DQN mission kept the Lead Agent's PPO
        prior (`learning_rate=0.001`, `n_steps`) because `_seed_plan_algorithm`
        only wrote `algorithm` and `_resolve_hyperparams` treats plan as base.
        """
        if (plan.get("task_type") or "rl") != "rl":
            return plan
        algorithm = (
            canonicalize_algorithm(plan.get("algorithm") or "")
            or plan.get("algorithm")
            or ""
        )
        recipe_hp = _recipe_hyperparameters_for(
            plan.get("env_id") or "", algorithm, plan.get("recipe"),
        )
        if recipe_hp is not None:
            plan["hyperparameters"] = recipe_hp
            return plan
        return cls._strip_plan_foreign_hyperparameters(plan)

    @classmethod
    def _strip_plan_foreign_hyperparameters(cls, plan: dict) -> dict:
        """Drop other-algo constructor keys; keep same-algo pivots and policy_kwargs."""
        if (plan.get("task_type") or "rl") != "rl":
            return plan
        algorithm = (
            canonicalize_algorithm(plan.get("algorithm") or "")
            or plan.get("algorithm")
            or ""
        )
        plan["hyperparameters"] = _strip_foreign_hp_keys(
            dict(plan.get("hyperparameters") or {}), algorithm,
        )
        return plan

    @classmethod
    def _pick_switch_algorithm(
        cls,
        current_algorithm: str,
        tried_algorithms: list,
        env_id: str = "",
    ) -> Optional[str]:
        """First discrete (or continuous) SB3 algo not yet tried this mission."""
        current = canonicalize_algorithm(current_algorithm) or current_algorithm
        tried = {canonicalize_algorithm(a) or a for a in tried_algorithms}
        tried.add(current)
        recipe_algo = canonicalize_algorithm(
            (_load_recipe_for_env(env_id) or {}).get("algorithm") or ""
        )
        if current in cls._CONTINUOUS_SWITCH_ALGOS:
            candidates = list(cls._CONTINUOUS_SWITCH_ALGOS)
        else:
            candidates = list(cls._DISCRETE_SWITCH_ALGOS)
        ordered: list[str] = []
        if recipe_algo in candidates and recipe_algo != current:
            ordered.append(recipe_algo)
        for algo in candidates:
            if algo not in ordered:
                ordered.append(algo)
        for algo in ordered:
            if algo not in tried:
                return algo
        return None

    @classmethod
    def _resolve_pivot_algorithm(
        cls,
        *,
        goal: str,
        current_algorithm: str,
        proposed_algorithm: Optional[str],
        escalation: int,
        tried_algorithms: Optional[list] = None,
        env_id: str = "",
        task_type: str = "rl",
        trainer_type: str = "",
    ) -> tuple[str, bool]:
        """Return (algorithm to use, whether this is a real trainer switch).

        Unlocked level-2+ pivots that propose the same trainer under an alias
        (SB3 PPO → PPO) are rewritten to a different algorithm, once, matching
        `_pick_untried_net_arch` for architectures.
        """
        current = canonicalize_algorithm(current_algorithm) or current_algorithm or "PPO"
        proposed = canonicalize_algorithm(proposed_algorithm or "") if proposed_algorithm else ""
        locked = cls._is_algorithm_locked(goal, current)
        if locked:
            return current, False
        real_proposal = bool(proposed and proposed != current)
        if real_proposal:
            return proposed, True
        vanilla_rl = (task_type or "rl") == "rl" and not trainer_type
        tried = list(tried_algorithms or [])
        distinct = {canonicalize_algorithm(a) or a for a in tried}
        distinct.add(current)
        # Level 2: one forced switch off the starting trainer (alias no-ops).
        # Level 3+: force the next untried canonical trainer so a failed PPO
        # run can still reach A2C (8bb85cc5: HUD said "switch" but algo stuck).
        should_force = vanilla_rl and (
            (escalation >= 2 and len(distinct) < 2)
            or escalation >= 3
        )
        if should_force:
            forced = cls._pick_switch_algorithm(current, tried, env_id)
            if forced:
                logger.info(
                    "LoopStateMachine: forcing algorithm switch %s → %s "
                    "(escalation=%d, proposed=%r was not a different trainer)",
                    current, forced, escalation, proposed_algorithm,
                )
                return forced, True
        return current, False

    @staticmethod
    def _recipe_trainer_type(recipe: Optional[str], env_id: str, algorithm: str) -> str:
        """trainer_type declared by the mission's named recipe, or "" if none.

        Only a recipe that matches env_id and algorithm counts (see
        _load_named_rl_recipe), so an algorithm switch falls back to defaults.
        """
        if not recipe:
            return ""
        from backend.agent.code_generator import _load_named_rl_recipe
        return str(_load_named_rl_recipe(recipe, env_id, algorithm).get("trainer_type") or "")

    @classmethod
    def _should_force_actor_critic(cls, env_id: str, algorithm: str, trainer_type: str, goal: str) -> bool:
        """Tetris-v0 defaults to the custom Actor-Critic get_next_states()
        trainer — Phase 17 found it empirically much stronger for this task
        (reference PPO maxed at ~45 lines_cleared vs 121 for Actor-Critic) —
        but ONLY when the user didn't explicitly request a specific algorithm.

        Real incident: this override was previously unconditional, silently
        discarding an explicit "Train a Tetris-v0 DQN agent..."/"...PPO
        agent..." request 100% of the time, with the mission goal, UI, and
        crystallized recipe all still claiming whatever algorithm was asked
        for. Tetris-v0's Discrete(40) action space is fully SB3-compatible
        (confirmed directly against envs/tetris_env.py) — there's no
        technical reason an explicit choice can't be honored; better
        empirical performance from the default doesn't justify ignoring a
        direct request. Reuses _is_algorithm_locked()'s same goal-text
        detection (already used elsewhere for pivot algorithm-switch
        guarding) to recognize "the user explicitly named this algorithm."
        """
        if env_id != "Tetris-v0" or trainer_type:
            return False
        return not (algorithm and cls._is_algorithm_locked(goal, algorithm))

    @classmethod
    def _lookahead_trainer_type_for(cls, env_id: str, algorithm: str, trainer_type: str, goal: str) -> Optional[str]:
        """Return "lookahead_dqn"/"lookahead_ppo"/"lookahead_a2c" when an
        explicit DQN/PPO/A2C request for Tetris-v0 should be routed to the
        matching lookahead-augmented custom trainer, or None otherwise.

        Real incident: vanilla SB3 DQN/PPO/A2C structurally cannot compete on
        Tetris-v0 — confirmed live across 130+ DQN pivots, dozens of PPO/A2C
        pivots, all plateaued at lines_cleared≈0-1, vs. the custom Actor-
        Critic trainer hitting 394 in 3 iterations. Root cause isn't fixable
        by hyperparameter/observation tuning: Actor-Critic's get_next_states()
        gives it exact, piece-aware knowledge of every placement's outcome
        before choosing (1-ply search); DQN/PPO/A2C pick blind among 40 raw
        action indices with no such knowledge, no matter how much the
        observation or reward is improved.

        Routes to a lookahead-augmented custom trainer instead of vanilla
        SB3 — same get_next_states() action-selection spine as Actor-Critic
        (proven to work), but each keeps its own real learning-algorithm
        identity: DQN gets an off-policy replay buffer + target network (the
        existing Actor-Critic trainer doesn't even have one), PPO gets
        on-policy batched rollouts with GAE(λ) advantages and multi-epoch
        clipped value updates, A2C gets on-policy single-epoch synchronous
        advantage updates. None gets a stochastic policy head — once actions
        are chosen by exhaustive lookahead, there's no role for a probability
        distribution over 40 raw indices; what makes each recognizably itself
        is how its value function is trained, not a literal policy network.
        This still honors "asked to use DQN, use DQN" — the algorithm choice
        is preserved, it's no longer structurally hopeless.
        """
        if env_id != "Tetris-v0" or trainer_type:
            return None
        if algorithm not in ("DQN", "PPO", "A2C"):
            return None
        if not cls._is_algorithm_locked(goal, algorithm):
            return None
        return f"lookahead_{algorithm.lower()}"

    @staticmethod
    def _recipe_env_kwargs(env_id: str, algorithm: str = "", recipe: Optional[str] = None) -> dict:
        """Recipe env_kwargs for env+algorithm, or {} if the recipe has none.

        Used to wipe leftover reward shaping when switching trainers so a
        Seaquest DQN run does not inherit Snake death_penalty from Level 3.
        """
        recipe = _load_recipe_for_env(env_id, algorithm, recipe) or {}
        return dict(recipe.get("env_kwargs") or {})

    def _reset_search_after_algorithm_switch(
        self, plan: dict, pivot_engine: PivotEngine, new_algorithm: str,
    ) -> None:
        """Replace env_kwargs + HPs with recipe defaults and restart escalation."""
        env_id = plan.get("env_id") or ""
        plan["algorithm"] = canonicalize_algorithm(new_algorithm) or new_algorithm
        plan["env_kwargs"] = self._clamp_env_kwargs(
            self._recipe_env_kwargs(env_id, new_algorithm, plan.get("recipe")), env_id,
        )
        self._apply_recipe_hyperparameters(plan)
        recipe_hp = _recipe_hyperparameters_for(env_id, new_algorithm, plan.get("recipe"))
        if recipe_hp is None:
            # Seaquest (and other env-keyed DQN yamls) do not match PPO/A2C, so
            # apply_recipe only strips keys and leaves a DQN-shaped plan. Seed
            # SB3 constructor defaults instead (8bb85cc5: PPO + buffer_size).
            defaults = default_sb3_hyperparameters(new_algorithm)
            if defaults:
                prev = dict(plan.get("hyperparameters") or {})
                hps = dict(defaults)
                if prev.get("total_timesteps") is not None:
                    hps["total_timesteps"] = prev["total_timesteps"]
                plan["hyperparameters"] = hps
        pivot_engine.restore_pivot_count(0)
        pivot_engine.begin_algorithm_search()
        plan["_search_origin_iteration"] = pivot_engine.search_origin_iteration()
        best = pivot_engine.best_metric_value()
        if best is not None:
            pivot_engine.restore_best_at_last_pivot(best)
        self._sync_regression_plan_fields(plan, pivot_engine)
        logger.info(
            "LoopStateMachine: algo switch reset env_kwargs=%s hps=%s pivot_count=0 origin=%s",
            plan["env_kwargs"],
            {k: plan.get("hyperparameters", {}).get(k) for k in ("learning_rate", "buffer_size", "n_steps")},
            plan.get("_search_origin_iteration"),
        )

    # Keys the recipe/curriculum own — pivots must not change them. Fresh-plan
    # clamp keeps them when already present; pivot apply re-attaches from the
    # pre-merge plan (see _apply_pivot_env_kwargs). Real incident 22e4753e:
    # Lead Agent proposed scramble_moves=5/10, telemetry logged it, clamp
    # stripped it from the merge, and codegen rehydrated 7 from the recipe —
    # operators thought depth had changed while train_config stayed at 7.
    _RECIPE_OWNED_ENV_KEYS: dict = {
        "RubiksCube-v0": frozenset({"scramble_moves"}),
    }

    @classmethod
    def _clamp_env_kwargs(cls, env_kwargs: dict, env_id: str = "") -> dict:
        """Clamp LLM-proposed env_kwargs to sane ranges and strip keys unknown
        to the target env so LLM cross-env hallucinations (e.g. Snake kwargs
        appearing in a Tetris plan) are silently dropped before they reach
        train_config.json.

        food_reward/death_penalty/survival_bonus ranges added after a real
        incident: only distance_weight was ever bounded, so successive pivots
        drifted death_penalty from -10 to -3 (weakened 3.3x) and survival_bonus
        from 0.01 to 0.05 (5x) with zero resistance — plausibly teaching the
        agent to prioritize just surviving over actively pursuing food, since
        dying barely hurt anymore and merely staying alive was well-rewarded.

        Recipe-owned keys (e.g. Rubik scramble_moves) are preserved when already
        present so a fresh plan keeps recipe depth; pivot proposals must go
        through _apply_pivot_env_kwargs so a proposed scramble cannot overwrite.
        """
        _KNOWN: dict = {
            "Snake-v0": {"food_reward", "death_penalty", "distance_weight", "survival_bonus"},
            "Tetris-v0": {"max_steps", "line_clear_multiplier", "piece_placement", "death_penalty"},
            "Game2048-v0": {"max_steps", "merge_multiplier", "empty_tile_bonus", "corner_bonus"},
            # scramble_moves is recipe-owned (not in this writable set).
            "RubiksCube-v0": {"max_steps", "solve_bonus", "step_penalty", "distance_weight", "shaping"},
            "MinAtar-Breakout-v0": {"max_steps", "brick_reward", "paddle_hit_reward", "death_penalty"},
            "MinAtar-v0": {"max_steps", "brick_reward", "paddle_hit_reward", "death_penalty"},
            "MinAtar-SpaceInvaders-v0": {"max_steps", "alien_kill_reward", "wave_clear_bonus", "death_penalty"},
            "MinAtar-Space-Invaders-v0": {"max_steps", "alien_kill_reward", "wave_clear_bonus", "death_penalty"},
            "MinAtar-Asteroids-v0": {"max_steps", "asteroid_hit_reward", "wave_clear_bonus", "death_penalty"},
            "MinAtar-Freeway-v0": {"max_steps", "cross_reward", "death_penalty", "terminate_on_collision"},
            "MinAtar-Freeway": {"max_steps", "cross_reward", "death_penalty", "terminate_on_collision"},
            "MinAtar-Seaquest-v0": {"max_steps", "enemy_kill_reward", "diver_pickup_reward", "diver_rescue_reward", "wave_clear_bonus", "death_penalty", "oxygen_max"},
            "MinAtar-Seaquest": {"max_steps", "enemy_kill_reward", "diver_pickup_reward", "diver_rescue_reward", "wave_clear_bonus", "death_penalty", "oxygen_max"},
            "MinAtar-Asterix-v0": {"max_steps", "gold_reward", "death_penalty", "ramping"},
            "MinAtar-Asterix": {"max_steps", "gold_reward", "death_penalty", "ramping"},
            "GridPacMan-v0": {"max_steps", "pellet_reward", "power_reward", "ghost_eat_reward", "clear_bonus", "death_penalty"},
            "PacMan-v0": {"max_steps", "pellet_reward", "power_reward", "ghost_eat_reward", "clear_bonus", "death_penalty"},
            "MultiTurnAgentGym-v0": {
                "max_steps", "turn_penalty", "step_reward", "completion_reward",
                "invalid_penalty", "obs_mode", "tool_failure_prob", "scenario_idx",
            },
            "AgentGym-v0": {
                "max_steps", "turn_penalty", "step_reward", "completion_reward",
                "invalid_penalty", "obs_mode", "tool_failure_prob", "scenario_idx",
            },
            "MultiTurnAgentGymText-v0": {
                "max_steps", "turn_penalty", "step_reward", "completion_reward",
                "invalid_penalty", "obs_mode", "tool_failure_prob", "scenario_idx",
            },
        }
        _RANGES = {
            "food_reward":    (5.0, 50.0),
            "death_penalty":  (-20.0, -1.0),
            "survival_bonus": (0.0, 0.2),
        }
        owned = cls._RECIPE_OWNED_ENV_KEYS.get(env_id, frozenset())
        preserved = {k: env_kwargs[k] for k in owned if k in env_kwargs}
        allowed = _KNOWN.get(env_id)
        out = {
            k: v for k, v in env_kwargs.items()
            if k in owned or allowed is None or k in allowed
        }
        if "distance_weight" in out:
            try:
                dw = float(out["distance_weight"])
            except (TypeError, ValueError):
                dw = 0.1
            if env_id == "RubiksCube-v0":
                # Rubik guidance anneals distance_weight to cut heuristic farming;
                # the old global max(0.1, …) Snake floor made every sub-0.1 pivot a no-op.
                out["distance_weight"] = max(0.0, min(1.0, dw))
            else:
                out["distance_weight"] = max(0.1, dw)
        if "shaping" in out and out["shaping"] not in ("sticker", "cubie"):
            out.pop("shaping")  # unknown mode would make the env constructor raise
        for k, (lo, hi) in _RANGES.items():
            if k in out:
                try:
                    out[k] = max(lo, min(hi, float(out[k])))
                except (TypeError, ValueError):
                    pass
        out.update(preserved)
        return out

    @classmethod
    def _apply_pivot_env_kwargs(cls, current: dict, proposed: dict, env_id: str = "") -> dict:
        """Merge a pivot's env_kwargs into the plan without overwriting recipe-owned keys.

        Returns the post-clamp dict that should be stored on the plan and logged
        in pivot telemetry (not the raw LLM proposal).
        """
        current = dict(current or {})
        proposed = dict(proposed or {})
        owned = cls._RECIPE_OWNED_ENV_KEYS.get(env_id, frozenset())
        preserved = {k: current[k] for k in owned if k in current}
        writable_proposed = {k: v for k, v in proposed.items() if k not in owned}
        merged = {**current, **writable_proposed}
        for k in owned:
            merged.pop(k, None)
        out = cls._clamp_env_kwargs(merged, env_id)
        out.update(preserved)
        return out

    @staticmethod
    def _clamp_net_arch(policy_kwargs: Optional[dict]) -> Optional[dict]:
        """Clamp LLM-proposed net_arch to sane size/depth bounds.

        Real incident class: gradient_steps drifted to 1000 with no bound,
        burning 10+ hours of CPU on one iteration — an oversized net_arch
        (e.g. [4096, 4096, 4096]) is the same failure mode (OOM / catastrophic
        slowdown) for architecture instead of training cadence, and was
        equally unbounded until now. Handles both net_arch shapes seen in this
        codebase: SB3-style list of layer widths (RL/PPO/DQN) and the DPO/GRPO
        shared-net dict ({"type": ..., "n_layers": N, "layer_size": M}).

        Real incident: a pivot proposed a THIRD, invalid shape — a list of
        dicts (`[{"n_layers": 3, "n_neurons": 256}, ...]`), apparently
        confusing the RL list convention with the DPO/GRPO dict convention.
        Since it's still a list, the old code took the list branch, and
        `int(size)` on a dict raised TypeError — caught by a bare
        `except: pass` that left the malformed list in `clamped` completely
        unchanged instead of rejecting it. That reached SB3's create_mlp()
        as `net_arch[0]` being a dict, crashing every relaunch with
        "TypeError: empty() received an invalid combination of arguments",
        stuck in a self-healing crash loop with no way out since the same
        broken plan value was retried every time. Now: any element that
        can't be coerced to an int drops net_arch entirely (falsy dict/{})
        instead of passing the garbage through — run()'s
        `_proposed_pky and ...` guards already treat a falsy value as
        "nothing proposed", so the pivot's other real changes still apply
        and architecture just stays whatever it already was.
        """
        if not policy_kwargs or "net_arch" not in policy_kwargs:
            return policy_kwargs
        arch = policy_kwargs["net_arch"]
        clamped = dict(policy_kwargs)
        if isinstance(arch, list):
            try:
                clamped["net_arch"] = [max(8, min(1024, int(size))) for size in arch[:6]]
            except (TypeError, ValueError):
                clamped.pop("net_arch", None)
        elif isinstance(arch, dict):
            out = dict(arch)
            try:
                if "n_layers" in out:
                    out["n_layers"] = max(1, min(6, int(out["n_layers"])))
                if "layer_size" in out:
                    out["layer_size"] = max(8, min(2048, int(out["layer_size"])))
            except (TypeError, ValueError):
                clamped.pop("net_arch", None)
            else:
                clamped["net_arch"] = out
        else:
            # Not a list or dict at all (e.g. a bare string/number) — same
            # "never pass garbage through" rule.
            clamped.pop("net_arch", None)
        return clamped

    @staticmethod
    def _net_arch_list(policy_kwargs: Optional[dict]) -> Optional[list]:
        """SB3 list-style net_arch, or None for missing/dict-style nets."""
        if not isinstance(policy_kwargs, dict):
            return None
        arch = policy_kwargs.get("net_arch")
        if not isinstance(arch, list) or not arch:
            return None
        try:
            return [int(x) for x in arch]
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _is_strictly_smaller_net_arch(proposed: list, reference: list) -> bool:
        """True if proposed is shallower and/or thinner, and not larger on the other axis."""
        pd, pu = len(proposed), sum(proposed)
        rd, ru = len(reference), sum(reference)
        return (pd <= rd and pu <= ru) and (pd < rd or pu < ru)

    @staticmethod
    def _drop_arch_if_algorithm_locked(
        algo_locked: bool,
        proposed_pky: Optional[dict],
        current_pky: Optional[dict],
    ) -> Optional[dict]:
        """Under algorithm lock, refuse net_arch changes that would cold-start.

        Same-as-current proposals pass through. Real incident 22e4753e: PPO-locked
        deep Rubik mission forced novel arches at L4 and skipped warm-start every
        time.
        """
        if not proposed_pky:
            return None
        if algo_locked and proposed_pky != current_pky:
            logger.info(
                "LoopStateMachine: dropping net_arch %s — algorithm locked by goal "
                "(warm-start-preserving; HP/env_kwargs only)",
                proposed_pky,
            )
            return None
        return proposed_pky

    @classmethod
    def _gate_arch_proposal(
        cls,
        escalation: int,
        proposed_pky: Optional[dict],
        current_pky: Optional[dict],
        best_pky: Optional[dict],
    ) -> Optional[dict]:
        """Drop net_arch the ladder does not yet allow.

        Level 0 is HP-only. Below level 4, refuse a strictly smaller list-style
        net than the best (else current) architecture. Real incident: 601c2404
        at esc=1 applied [128] over a 43-score [400, 300] DQN; partial
        warm-start copied 0/8 tensors and eval collapsed to 3.
        """
        if not proposed_pky:
            return None
        if proposed_pky == current_pky:
            return proposed_pky
        if escalation < 1:
            return None
        if escalation >= 4:
            return proposed_pky
        proposed = cls._net_arch_list(proposed_pky)
        if proposed is None:
            return proposed_pky
        ref = cls._net_arch_list(best_pky) or cls._net_arch_list(current_pky)
        if ref and cls._is_strictly_smaller_net_arch(proposed, ref):
            return None
        return proposed_pky

    async def _revert_to_search_best_checkpoint(
        self,
        mission_id: str,
        plan: dict,
        pivot_engine: PivotEngine,
        current_iteration: int,
        *,
        undersized: bool,
        detector_was_armed: bool,
    ) -> Optional[int]:
        """Copy search-best zip onto best_model and align plan net_arch with it."""
        _checkpoint_dir = os.path.join(
            settings.data_path, "missions", mission_id, "checkpoints"
        )
        _pre_hps = plan.pop("_pre_pivot_hps", None)
        _pre_score = plan.pop("_pre_pivot_best_score", None)
        _pre_algo = plan.pop("_pre_pivot_algorithm", None)
        _best_iter = pivot_engine.search_best_iteration()
        if _best_iter is not None and _best_iter < 0:
            _best_iter = None
        _best_pth = os.path.join(_checkpoint_dir, "best_model.pth")
        _best_zip = os.path.join(_checkpoint_dir, "best_model.zip")
        _ckpt_ext = ".pth" if os.path.exists(_best_pth) else ".zip"
        _best_model = _best_pth if _ckpt_ext == ".pth" else _best_zip
        _iter_ckpt = (
            os.path.join(_checkpoint_dir, "iter", f"checkpoint_iter_{_best_iter}{_ckpt_ext}")
            if _best_iter is not None else None
        )
        _restore_src = _iter_ckpt if _iter_ckpt and os.path.exists(_iter_ckpt) else None
        if _restore_src:
            try:
                shutil.copy2(_restore_src, _best_model)
                logger.info(
                    "LoopStateMachine: restored checkpoint from %s for mission=%s",
                    os.path.basename(_restore_src), mission_id,
                )
            except Exception as _e:
                logger.warning("LoopStateMachine: could not restore checkpoint: %s", _e)
        if _pre_score is not None:
            try:
                with open(os.path.join(_checkpoint_dir, "best_score.txt"), "w") as _f:
                    _f.write(str(_pre_score))
            except Exception as _e:
                logger.warning("LoopStateMachine: could not restore best_score.txt: %s", _e)
        if _pre_hps is not None:
            plan["hyperparameters"] = _pre_hps
        self._apply_best_arch_to_plan(plan, pivot_engine.best_policy_kwargs())
        if _pre_algo:
            _canon_pre = canonicalize_algorithm(_pre_algo) or _pre_algo
            _canon_now = canonicalize_algorithm(plan.get("algorithm") or "") or plan.get("algorithm")
            if _canon_pre != _canon_now:
                plan["algorithm"] = _canon_pre
                self._strip_plan_foreign_hyperparameters(plan)
        else:
            self._strip_plan_foreign_hyperparameters(plan)
        pivot_engine.revert_escalation()
        self._sync_regression_plan_fields(plan, pivot_engine)
        await self._save_pivot_count(mission_id, pivot_engine.pivot_count)
        await self._save_pivot_pre_best(mission_id, None)
        await self._save_plan(mission_id, plan)
        _revert_label = (
            f"iter {_best_iter}" if _best_iter is not None else "pre-pivot backup"
        )
        _revert_msg = (
            f"Restored best architecture (undersized net_arch) from {_revert_label}"
            if undersized and not detector_was_armed
            else f"Pivot reverted — restored checkpoint from {_revert_label}, resuming HP tuning"
        )
        await emit_status(
            mission_id,
            _revert_msg,
            event_type="warn",
            iteration=current_iteration,
        )
        return _best_iter

    @classmethod
    def _should_restore_undersized_arch(
        cls,
        escalation: int,
        current_pky: Optional[dict],
        best_pky: Optional[dict],
    ) -> bool:
        """True when the live plan is a strictly smaller net than the best zip.

        Phase 75 only blocks *future* shrinks. 601c2404 was already on [128]
        with a 43-score [256, 256] checkpoint; restart also zeroed the revert
        clock so should_revert_pivot never restored it.
        """
        if escalation >= 4:
            return False
        current = cls._net_arch_list(current_pky)
        best = cls._net_arch_list(best_pky)
        if not current or not best:
            return False
        return cls._is_strictly_smaller_net_arch(current, best)

    @staticmethod
    def _apply_best_arch_to_plan(plan: dict, best_pky: Optional[dict]) -> None:
        """Keep reverted HPs on the same net_arch as checkpoint_iter_{best}.

        Restoring _pre_pivot_hps alone can leave [400, 300] on a [256, 256]
        zip (601c2404: shrink snapshot was the failed larger net).
        """
        hps = plan.setdefault("hyperparameters", {})
        if best_pky:
            hps["policy_kwargs"] = best_pky
        elif best_pky == {}:
            hps.pop("policy_kwargs", None)

    @staticmethod
    def _sync_regression_plan_fields(plan: dict, pivot_engine) -> None:
        """Persist revert-window counters on the plan (survives uvicorn restart)."""
        if pivot_engine._pivot_applied:
            plan["_iters_since_pivot"] = pivot_engine._iters_since_pivot
            plan["_post_pivot_best"] = pivot_engine._post_pivot_best
        else:
            plan.pop("_iters_since_pivot", None)
            plan.pop("_post_pivot_best", None)
            plan.pop("_arch_pivot_iteration", None)

    # RL architectures to try, in order, when a deep-plateau pivot's proposal
    # keeps oscillating back to something already tried (see call site in
    # run()). Deliberately varied in both depth and width rather than simple
    # resizes of one shape, since the LLM was observed repeatedly proposing
    # near-identical resizes despite an explicit instruction not to.
    _CANDIDATE_NET_ARCHES: list = [
        [128], [512], [128, 128], [512, 512],
        [256, 128, 64], [512, 256, 128], [1024, 512], [64, 64, 64, 64],
    ]

    @classmethod
    def _pick_untried_net_arch(cls, tried_policy_kwargs: list, current_policy_kwargs: Optional[dict]) -> Optional[list]:
        """Return the first candidate net_arch (list form) not already in
        tried_policy_kwargs/current_policy_kwargs, or None if every candidate
        has been exhausted too. RL list-style net_arch only — DPO/GRPO's
        dict-style shared net isn't in scope (no evidence of the same
        repeated-oscillation failure there)."""
        tried: set = set()
        for pky in tried_policy_kwargs:
            if isinstance(pky, dict) and isinstance(pky.get("net_arch"), list):
                tried.add(tuple(pky["net_arch"]))
        if isinstance(current_policy_kwargs, dict) and isinstance(current_policy_kwargs.get("net_arch"), list):
            tried.add(tuple(current_policy_kwargs["net_arch"]))
        for candidate in cls._CANDIDATE_NET_ARCHES:
            if tuple(candidate) not in tried:
                return candidate
        return None

    @staticmethod
    def _normalize_pivot(pivot: dict) -> dict:
        """Fix common LLM schema deviations in pivot responses.

        The LLM sometimes nests HP adjustments under adjustments.hyperparameters
        and env_kwargs under adjustments.env_kwargs instead of as flat scalars
        in adjustments and a top-level env_kwargs key. Flatten those here so
        the rest of the pipeline always sees a consistent structure.
        """
        raw = pivot.get("adjustments", {})
        nested_hps = raw.get("hyperparameters") if isinstance(raw.get("hyperparameters"), dict) else None
        nested_env = raw.get("env_kwargs") if isinstance(raw.get("env_kwargs"), dict) else None
        # LLM sometimes puts policy_kwargs inside adjustments instead of top-level.
        # Promote it so the arch-change path sees it and best_model.zip is not
        # overwritten with a mismatched architecture.
        nested_pky = raw.get("policy_kwargs") if isinstance(raw.get("policy_kwargs"), dict) else None

        if nested_hps is not None or nested_env is not None or nested_pky is not None:
            # Rebuild adjustments: scalar HP keys only — no nested dicts
            flat = {k: v for k, v in raw.items() if k not in ("hyperparameters", "env_kwargs", "policy_kwargs")}
            if nested_hps:
                flat.update(nested_hps)
            pivot = {**pivot, "adjustments": flat}
            # Promote nested env_kwargs to top-level if not already set
            if nested_env and not pivot.get("env_kwargs"):
                pivot = {**pivot, "env_kwargs": nested_env}
            # Promote nested policy_kwargs to top-level if not already set
            if nested_pky and not pivot.get("policy_kwargs"):
                pivot = {**pivot, "policy_kwargs": nested_pky}

        # Unwrap doubly-nested net_arch: LLM sometimes returns
        # policy_kwargs: {net_arch: {net_arch: [...]}} instead of {net_arch: [...]}.
        pky = pivot.get("policy_kwargs")
        if isinstance(pky, dict):
            inner = pky.get("net_arch")
            if isinstance(inner, dict) and "net_arch" in inner:
                pivot = {**pivot, "policy_kwargs": {"net_arch": inner["net_arch"]}}

        return pivot

    @staticmethod
    def _clamp_finetune_sampling(key: str, value):
        """Clamp a finetune-remote pivot knob to its prompt-declared range.
        Non-numeric or unknown keys pass through unchanged; k_collect /
        num_generations / iters are rounded to ints."""
        rng = _FINETUNE_PIVOT_RANGES.get(key)
        if rng is None:
            return value
        try:
            v = float(value)
        except (TypeError, ValueError):
            return value
        v = max(rng[0], min(rng[1], v))
        return int(round(v)) if key in ("k_collect", "num_generations", "iters") else v

    @staticmethod
    def _clamp_rl_adjustments(adjustments: dict, task_type: str) -> dict:
        """Clamp LLM-proposed pivot hyperparameters to safe RL ranges."""
        if task_type != "rl":
            return adjustments
        _RANGES = {
            "learning_rate":  (1e-5,  1e-2),
            "n_steps":        (1024,  4096),
            "batch_size":     (64,    512),
            "n_epochs":       (3,     20),
            "gamma":          (0.90,  0.999),
            "gae_lambda":     (0.80,  0.99),
            "clip_range":     (0.1,   0.4),
            "clip_range_vf":  (0.1,   0.4),
            "ent_coef":       (0.0,   0.1),
            "vf_coef":        (0.1,   1.0),
            "max_grad_norm":  (0.3,   1.0),
            "target_kl":      (0.01,  0.05),
            # DQN exploration — floors prevent a pivot from silently collapsing
            # real exploration to near-zero. Real incident: exploration_initial_eps
            # drifted down to 0.01 over successive pivots (near-pure-greedy from
            # the very start of training) and exploration_fraction back down to
            # 0.3, which — combined with _inject_curriculum's cumulative
            # total_timesteps across phases (reset_num_timesteps=False for
            # phases 1+) — decays epsilon to its floor before the curriculum's
            # hardest phase even begins. Both silently passed through unclamped
            # since DQN keys were never added to this table (added for PPO only).
            "exploration_initial_eps": (0.5,   1.0),
            "exploration_fraction":    (0.4,   0.8),
            "exploration_final_eps":   (0.05,  0.2),
            # DQN training cadence — real incident: a pivot drifted train_freq=1
            # (train after every single env step) combined with gradient_steps=1000
            # (1000 gradient updates per training call) — ~8000x the intended
            # compute per env step vs a sane default (train_freq=8,
            # gradient_steps=1), burning 10+ hours of CPU on a single iteration
            # without finishing. gradient_steps is the real multiplier and gets
            # the tightest bound; the other three are bounded to prevent
            # complementary extremes (e.g. learning_starts consuming the whole
            # iteration's step budget on pure random exploration with no
            # training at all, or target_update_interval/tau freezing the
            # target network for practically the whole run).
            "train_freq":              (1,     16),
            "gradient_steps":          (1,     4),
            "learning_starts":         (1000,  50000),
            "target_update_interval":  (100,   5000),
            "tau":                     (0.005, 1.0),
        }
        clamped = {}
        for k, v in adjustments.items():
            if k in _RANGES and isinstance(v, (int, float)):
                lo, hi = _RANGES[k]
                clamped[k] = max(lo, min(hi, v))
            else:
                clamped[k] = v
        # batch_size must not exceed n_steps
        if "batch_size" in clamped and "n_steps" in clamped:
            clamped["batch_size"] = min(clamped["batch_size"], clamped["n_steps"])
        if clamped != adjustments:
            logger.info("LoopStateMachine: clamped pivot adjustments %s → %s", adjustments, clamped)
        return clamped

    @classmethod
    def _clamp_fresh_plan(cls, plan: dict) -> dict:
        """Apply the same safety clamps pivots already get to a brand-new
        (or critic-revised) plan's hyperparameters/policy_kwargs/env_kwargs.

        Real incident: `_clamp_rl_adjustments()`/`_clamp_net_arch()`/
        `_clamp_env_kwargs()` only ever ran on PIVOT proposals — a fresh
        full re-plan's hyperparameters were never validated at all, even
        though the exact same LLM can produce the exact same unsafe values
        here. A live Snake-v0 PPO mission's full re-plan set `n_steps=128`
        with `n_epochs=100` (a rollout 16x smaller than the tuned recipe
        default, reused for over 3x more epochs than the pivot clamp's own
        upper bound allows) with zero guardrail, producing unstable
        mean_reward — the exact same class of runaway/unsafe value these
        clamps already exist to prevent for pivots, just reached through a
        different code path (initial/critic-revised plan generation instead
        of a mid-mission pivot).

        Deliberately only applies to genuine vanilla-SB3 missions (RL task
        type, no `trainer_type` already set) — `actor_critic`/`lookahead_*`
        trainers use fundamentally different, deliberately-small
        hyperparameter conventions (e.g. `lookahead_a2c`'s `n_steps=5`) that
        these SB3-PPO-tuned ranges would incorrectly clamp.
        """
        if plan.get("task_type", "rl") != "rl" or plan.get("trainer_type"):
            return plan
        hp = plan.get("hyperparameters", {})
        flat_hp = {k: v for k, v in hp.items() if k != "policy_kwargs"}
        clamped_hp = cls._clamp_rl_adjustments(flat_hp, plan.get("task_type", "rl"))
        if "policy_kwargs" in hp:
            clamped_hp["policy_kwargs"] = cls._clamp_net_arch(hp["policy_kwargs"])
        plan = {**plan, "hyperparameters": clamped_hp}
        if plan.get("env_kwargs"):
            plan["env_kwargs"] = cls._clamp_env_kwargs(plan["env_kwargs"], plan.get("env_id", ""))
        return plan

    async def _increment_iteration(self, mission_id: str) -> None:
        async with AsyncSessionLocal() as session:
            async with session.begin():
                mission = await session.get(Mission, mission_id)
                if mission:
                    await session.execute(
                        update(Mission)
                        .where(Mission.id == mission_id)
                        .values(current_iteration=(mission.current_iteration or 0) + 1)
                    )

    # ── Manifest helpers ───────────────────────────────────────────────────────

    def _manifest_path(self, mission_id: str) -> str:
        return os.path.join(settings.data_path, "missions", mission_id, "requirements.json")

    def _load_or_create_manifest(
        self, mission_id: str, mission: Mission, plan: Optional[dict] = None
    ) -> RequirementManifest:
        path = self._manifest_path(mission_id)
        current_plan = plan or mission.current_plan or {}
        task_type_for_manifest = mission.task_type
        target_metric_for_manifest = mission.target_metric or {}
        if mission.task_type == "post-training" and current_plan and current_plan.get("stages"):
            stage_idx = current_plan.get("stage_index", 0)
            stages = current_plan.get("stages", [])
            if stage_idx < len(stages):
                curr_stage = stages[stage_idx]
                task_type_for_manifest = curr_stage.get("task", "sft")
                target_metric_for_manifest = curr_stage.get("target_metric") or target_metric_for_manifest

        if os.path.isfile(path):
            try:
                manifest = RequirementManifest.load(path)
                changed = False
                for req in manifest.requirements:
                    if req.check_type == "metric_threshold" and req.metric_name in target_metric_for_manifest:
                        tm_val = float(target_metric_for_manifest[req.metric_name])
                        if req.threshold != tm_val:
                            req.threshold = tm_val
                            op_word = "at most" if req.operator == "<=" else "at least"
                            req.description = f"{req.metric_name} {op_word} {tm_val} on validation set"
                            if req.passed:
                                req.passed = False
                                req.passed_at = None
                                req.evidence = None
                            changed = True
                if changed:
                    manifest.save(path)
                return manifest
            except Exception as exc:
                logger.warning("LoopStateMachine: could not load manifest for %s: %s — regenerating", mission_id, exc)
        path_verify = bool(
            current_plan.get("path_verify")
            or (current_plan.get("hyperparameters") or {}).get("path_verify")
        )
        manifest = generate_manifest(
            mission_id=mission_id,
            goal=mission.goal,
            task_type=task_type_for_manifest,
            target_metric=target_metric_for_manifest,
            path_verify=path_verify,
        )
        manifest.save(path)
        return manifest

    def _save_manifest(self, mission_id: str, manifest: RequirementManifest) -> None:
        manifest.save(self._manifest_path(mission_id))

    # ── Goal metric evaluation ─────────────────────────────────────────────────

    def _run_goal_metric_eval(self, mission_id: str, plan: dict, metric_name: str) -> Optional[float]:
        """Run deterministic rollouts with the best checkpoint and return MAX goal metric.

        Returns the best single-episode value across 10 episodes — reflects the agent's
        peak capability rather than its average, which is what "achieve X" goals require.
        Called in a thread (via asyncio.to_thread) so it doesn't block the event loop.
        """
        import sys
        import numpy as np

        env_id = plan.get("env_id", "")
        algorithm = canonicalize_algorithm(plan.get("algorithm", "PPO")) or "PPO"
        checkpoint_dir = os.path.join(settings.data_path, "missions", mission_id, "checkpoints")

        # Stage-2 search eval: a recipe-written value net (value_net.pt) plus
        # eval_search: beam in train_config.json scores beam-search solve rate
        # at the base scramble depth. The search reads the simulator state, so
        # this measures search + learned value, not the policy.
        _vn_path = os.path.join(checkpoint_dir, "value_net.pt")
        _tc_path = os.path.join(checkpoint_dir, "train_config.json")
        if os.path.isfile(_vn_path) and os.path.isfile(_tc_path):
            try:
                import json as _json
                import torch
                with open(_tc_path) as _f:
                    _tc = _json.load(_f)
                if _tc.get("eval_search") == "beam" and metric_name == "solve_rate":
                    project_root = os.path.abspath(os.path.join(settings.data_path, ".."))
                    if project_root not in sys.path:
                        sys.path.insert(0, project_root)
                    from envs.rubiks_search import beam_solve_rate, make_value_net
                    _net = make_value_net()
                    _net.load_state_dict(torch.load(_vn_path, map_location="cpu"))
                    _net.eval()
                    _depth = int((_tc.get("env_kwargs") or {}).get("scramble_moves", 7))
                    _rate = beam_solve_rate(
                        _net, _depth,
                        episodes=int(plan.get("hyperparameters", {}).get("eval_episodes", 20)),
                        beam_width=int(_tc.get("beam_width", 256)),
                        max_steps=int(_tc.get("beam_max_steps", 12)),
                    )
                    logger.info("LoopStateMachine: beam goal eval mission=%s depth=%d solve_rate=%.3f",
                                mission_id, _depth, _rate)
                    return float(_rate)
            except Exception as exc:
                logger.warning("LoopStateMachine: beam goal eval error: %s", exc)
                return None

        # Prefer actor_critic .pth; fall back to SB3 .zip
        ckpt_pth = os.path.join(checkpoint_dir, "best_model.pth")
        ckpt_zip = os.path.join(checkpoint_dir, "best_model.zip")
        if os.path.isfile(ckpt_pth):
            checkpoint_path = ckpt_pth
        elif os.path.isfile(ckpt_zip):
            checkpoint_path = ckpt_zip
        else:
            checkpoint_path = os.path.join(checkpoint_dir, "last_model.zip")
        if not os.path.isfile(checkpoint_path):
            logger.warning("LoopStateMachine: no checkpoint for goal metric eval mission=%s", mission_id)
            return None

        eval_episodes = int(plan.get("hyperparameters", {}).get("eval_episodes", 10))

        try:
            project_root = os.path.abspath(os.path.join(settings.data_path, ".."))
            if project_root not in sys.path:
                sys.path.insert(0, project_root)

            from envs.register import register_for_env_id
            register_for_env_id(env_id)

            import gymnasium as gym
            import json as _json

            _cfg_path = os.path.join(checkpoint_dir, "train_config.json")
            _env_kwargs: dict = {}
            _eval_lookahead = 0
            if os.path.isfile(_cfg_path):
                with open(_cfg_path) as _f:
                    _cfg = _json.load(_f)
                _env_kwargs = _cfg.get("env_kwargs") or {}
                _eval_lookahead = int(_cfg.get("eval_lookahead") or 0)

            # Actor-critic path: use get_next_states() greedy eval
            if checkpoint_path.endswith(".pth"):
                import torch
                from envs.actor_critic_net import ActorCriticNet, Game2048ValueNet
                sys.modules["__main__"].ActorCriticNet = ActorCriticNet
                sys.modules["__main__"].Game2048ValueNet = Game2048ValueNet
                model = torch.load(checkpoint_path, weights_only=False)
                model.eval()
                env = gym.make(env_id, **_env_kwargs)
                values = []
                for _ in range(eval_episodes):
                    obs, _ = env.reset()
                    done = False
                    ep_val = 0.0
                    while not done:
                        next_states = env.unwrapped.get_next_states()
                        if next_states:
                            with torch.no_grad():
                                action = max(
                                    next_states,
                                    key=lambda a: model(
                                        torch.tensor(next_states[a], dtype=torch.float32).unsqueeze(0)
                                    ).item()
                                )
                        else:
                            action = 0
                        obs, _, terminated, truncated, info = env.step(action)
                        done = terminated or truncated
                        if done:
                            ep_val = float(info.get(metric_name, 0))
                    values.append(ep_val)
                env.close()
                if metric_name in ("task_success", "pass_rate", "success_rate", "solve_rate"):
                    return float(np.mean(values)) if values else None
                return float(max(values)) if values else None

            # SB3 path
            from stable_baselines3 import PPO, SAC, A2C, DQN, TD3
            algo_cls = {"PPO": PPO, "SAC": SAC, "A2C": A2C, "DQN": DQN, "TD3": TD3}.get(algorithm.upper(), PPO)
            env = gym.make(env_id, **_env_kwargs)
            model = algo_cls.load(checkpoint_path, env=env)

            def _rollouts(use_lookahead: bool) -> list:
                out = []
                for _ in range(eval_episodes):
                    obs, _ = env.reset()
                    done = False
                    ep_val = 0.0
                    while not done:
                        if use_lookahead:
                            action = env.unwrapped.lookahead_action(_eval_lookahead)
                        else:
                            action, _ = model.predict(obs, deterministic=True)
                        obs, _, terminated, truncated, info = env.step(action)
                        done = terminated or truncated
                        if done:
                            ep_val = float(info.get(metric_name, 0))
                    out.append(ep_val)
                return out

            # Recipes with eval_lookahead score the search (1- or 2-ply greedy over
            # the simulator). Log the policy-only rate beside it so the two stay separate.
            use_lookahead = _eval_lookahead in (1, 2) and hasattr(env.unwrapped, "lookahead_action")
            values = _rollouts(use_lookahead)
            if use_lookahead:
                policy_values = _rollouts(False)
                logger.info(
                    "LoopStateMachine: goal eval mission=%s %s lookahead(depth=%d)=%.3f policy_only=%.3f",
                    mission_id, metric_name, _eval_lookahead,
                    float(np.mean(values)) if values else 0.0,
                    float(np.mean(policy_values)) if policy_values else 0.0,
                )

            env.close()
            if metric_name in ("task_success", "pass_rate", "success_rate", "solve_rate"):
                return float(np.mean(values)) if values else None
            return float(max(values)) if values else None
        except Exception as exc:
            logger.warning("LoopStateMachine: goal metric eval error: %s", exc)
            return None

    def _dpo_run_diagnostics(
        self,
        mission_id: str,
        steps_per_eval: int,
        task_type: str = "dpo",
        focus_case_count: Optional[int] = None,
    ) -> tuple[Optional[float], bool]:
        """Parse this iteration's fine-tune training log for
        (warm_start_baseline, eval_is_reliable).

        warm_start_baseline: the "Baseline: X% (n/total)" pass rate dpo_train.py
          prints from the warm-start adapter before any training step — the score
          the mission already has in hand (the warm-start adapter file itself is
          never modified by training). None if not found in the log.

        eval_is_reliable: False when the run trained for fewer steps than
          steps_per_eval, so dpo_train.py's in-training best-checkpoint eval never
          fired once, no <save-dir>/best/ was written, and the only adapter left
          to score is the fully overfit final-epoch one. Real incident: a
          converged routing model yields only ~11 preference pairs → 11 steps <
          steps_per_eval=15 → every iteration scored the overfit adapter at ~0.47
          despite an 0.833 warm-start, for 600+ iterations, because the
          2026-08-02 steps_per_eval tightening silently stopped taking effect
          once pair counts dropped below it.

          Prefer ``Eval every N steps`` from the train log over the plan/recipe
          HP — reattach can rehydrate a newer smoke YAML (e.g. SPE=999) while the
          live argv still used 15. Path-verify smokes set SPE ≥
          ``_END_ONLY_EVAL_SPE`` so mid-train suite evals never run; that is
          reliable when ``=== Final Eval ===`` printed a Pass rate (not the
          pairs-collapsed incident).

          That step-count gate is meaningless for `distill`: distill_train.py
          samples batches with replacement for a fixed --iters, so it always
          reports total_steps=500 no matter how few teacher labels actually
          succeeded — a run with 2 usable training examples looks identical to a
          healthy one, overfits them, and reports a fake-high held-out score.
          For distill/rft/opd/star the gate is the training-example count instead
          ("N examples ready for training"), floored via
          ``_min_train_examples_for_run(focus_case_count)`` — absolute 10 for
          full-suite runs, scaled down when the recipe sets ``focus_cases``.
        """
        log_path = self._sandbox.get_log_path(mission_id)
        if not os.path.isfile(log_path):
            return None, True
        try:
            with open(log_path, "r", errors="replace") as f:
                text = f.read()
        except Exception as exc:
            logger.warning(
                "LoopStateMachine: could not read log for dpo diagnostics mission=%s: %s",
                mission_id, exc,
            )
            return None, True
        # Live trainer stdout wins over plan HP (recipe edits / reattach drift).
        _spe_m = _EVAL_EVERY_STEPS_RE.search(text)
        if _spe_m:
            try:
                steps_per_eval = int(_spe_m.group(1))
            except ValueError:
                pass
        baseline: Optional[float] = None
        m = _DPO_BASELINE_RE.search(text)
        if m:
            try:
                baseline = float(m.group(1)) / 100.0
            except ValueError:
                baseline = None
        if task_type in ("distill", "rft", "opd", "star"):
            # DEAD PATH as of 2026-09-06, kept only to serve the reliability
            # gate below. distill/rft/opd/star goal metric is now bare_eval over
            # all cases, so its floor baseline comes from _warm_start_bare_eval —
            # the same tool on the same population — not from this log at all.
            # The blended figure under the "Baseline:" anchor is the ~12-case
            # held-out number; flooring a 78-case goal against it would compare
            # across populations, which is the bug class this whole change
            # exists to close. Parsed and discarded so the drift fingerprint and
            # the example-count gate keep working.
            _blended = self._blended_under_anchor(text, m) if m else None
            # Remember the held-out blended denominator so the floor margin can
            # be scaled to one case of movement (see _distill_floor_margin).
            _bm = _DISTILL_BLENDED_LINE_RE.search(text, m.end()) if m else None
            if _bm:
                if not hasattr(self, "_distill_blended_total"):
                    self._distill_blended_total: dict = {}
                try:
                    self._distill_blended_total[mission_id] = int(_bm.group(2))
                except (ValueError, IndexError):
                    pass
            # Never used as the baseline any more — see above.
            baseline = None
        reliable = True
        if task_type in ("distill", "rft", "opd", "star"):
            # Suppress the baseline comparison if the underlying case list moved
            # since the last iteration — the held-out split reshuffles with it,
            # so this iteration's score and the stored baseline are no longer the
            # same population.
            m = _DISTILL_CASE_SPLIT_RE.search(text)
            if m:
                try:
                    _total = int(m.group(1)) + int(m.group(2))
                except ValueError:
                    _total = None
                if _total is not None:
                    if not hasattr(self, "_eval_case_total"):
                        self._eval_case_total: dict = {}
                    _prev_total = self._eval_case_total.get(mission_id)
                    self._eval_case_total[mission_id] = _total
                    if _prev_total is not None and _prev_total != _total:
                        logger.warning(
                            "LoopStateMachine: eval_cases.yaml changed mid-mission=%s "
                            "(%d → %d cases) — held-out split reshuffled, suppressing "
                            "the baseline comparison for this iteration",
                            mission_id, _prev_total, _total,
                        )
                        return None, True
            m = _DISTILL_EXAMPLES_RE.search(text)
            if m:
                try:
                    _n_examples = int(m.group(1))
                except ValueError:
                    return baseline, True
                _min_examples = _min_train_examples_for_run(focus_case_count)
                reliable = _n_examples >= _min_examples
                if not reliable:
                    logger.warning(
                        "LoopStateMachine: distill/rft/opd/star run trained on only %d "
                        "example(s) (< %d%s) mission=%s — held-out score treated "
                        "as unreliable",
                        _n_examples, _min_examples,
                        (
                            f", focus_cases={focus_case_count}"
                            if focus_case_count else ""
                        ),
                        mission_id,
                    )
            return baseline, reliable
        m = _DPO_TOTAL_STEPS_RE.search(text)
        if m and steps_per_eval > 0:
            try:
                total_steps = int(m.group(1))
            except ValueError:
                return baseline, True
            if total_steps >= steps_per_eval:
                reliable = True
            elif steps_per_eval >= _END_ONLY_EVAL_SPE:
                # Deliberate baseline+final-only smoke (SPE ≫ total_steps).
                reliable = _FINAL_EVAL_PASS_RE.search(text) is not None
            else:
                # Classic: pairs collapsed below SPE — mid-train best never ran.
                reliable = False
        return baseline, reliable

    def _ensure_finetune_artifacts_synced(
        self,
        mission_id: str,
        plan: dict,
        current_iteration: int,
        mission_dir: str,
    ) -> None:
        """Rsync Mini adapter dir → ``mission_dir/checkpoints/`` for manifest
        ``file_exists`` (``checkpoints/best/``). No-op if already populated or
        host/paths missing."""
        local_best = os.path.join(mission_dir, "checkpoints", "best")
        if os.path.isdir(local_best) and any(os.scandir(local_best)):
            return
        if not settings.sandbox_host:
            return
        from backend.agent.code_generator import _resolve_hyperparams

        task_type = plan.get("active_task_type") if plan.get("task_type") == "post-training" else plan.get("task_type")
        hp = _resolve_hyperparams(plan.get("recipe") or task_type or "", plan.get("hyperparameters") or {})
        finetune_dir = hp.get("finetune_dir") or ""
        if not finetune_dir:
            return
        if plan.get("task_type") == "post-training":
            stage_idx = plan.get("stage_index", 0)
            active_t = plan.get("active_task_type", "sft")
            bare_rel = f"adapters/astra_{mission_id[:8]}_stage{stage_idx + 1}_{active_t}_iter{current_iteration}"
        else:
            bare_rel = f"adapters/astra_{mission_id[:8]}_iter{current_iteration}"
        remote = f"{finetune_dir.rstrip('/')}/{bare_rel}/"
        local_ckpt = os.path.join(mission_dir, "checkpoints")
        os.makedirs(local_ckpt, exist_ok=True)
        try:
            result = subprocess.run(
                ["rsync", "-az", f"{settings.sandbox_host}:{remote}", f"{local_ckpt}/"],
                capture_output=True, text=True, timeout=120,
            )
        except Exception as exc:
            logger.warning(
                "LoopStateMachine: finetune artifact sync failed mission=%s: %s",
                mission_id, exc,
            )
            return
        if result.returncode != 0:
            logger.warning(
                "LoopStateMachine: finetune artifact rsync rc=%s mission=%s stderr=%s",
                result.returncode, mission_id, (result.stderr or "")[:300],
            )
            return
        logger.info(
            "LoopStateMachine: synced finetune adapters %s → %s for mission=%s",
            remote, local_ckpt, mission_id,
        )
        # End-only SPE / GRPO can leave remote without best/; promote final adapters
        # so manifest file_exists(checkpoints/best/) still passes after path-verify.
        local_best = os.path.join(local_ckpt, "best")
        final_adapters = os.path.join(local_ckpt, "adapters.safetensors")
        if (
            (not os.path.isdir(local_best) or not any(os.scandir(local_best)))
            and os.path.isfile(final_adapters)
        ):
            os.makedirs(local_best, exist_ok=True)
            for name in ("adapters.safetensors", "adapter_config.json", "checkpoint_metadata.json"):
                src = os.path.join(local_ckpt, name)
                if os.path.isfile(src):
                    shutil.copy2(src, os.path.join(local_best, name))
            logger.info(
                "LoopStateMachine: promoted final adapters → %s for mission=%s",
                local_best, mission_id,
            )

    def _resolve_adapter_or_bare(self, finetune_dir: str, bare_rel_dir: str) -> str:
        """Return bare_rel_dir + '/best' if dpo_train.py actually wrote a best/
        checkpoint for this run on the remote host, else bare_rel_dir itself.

        dpo_train.py only creates <save-dir>/best/ when it tracks a
        best-during-training checkpoint that beats the final epoch's own
        output; when the final epoch's checkpoint is itself the best seen,
        no best/ subdir is written at all. Confirmed via filesystem audit on
        mac-mini: roughly half of mission ce2828f4's 113 checkpoint dirs have
        no best/. Callers that hardcoded ".../best" unconditionally (both
        here and in the chaining decision below) crashed dpo_train.py
        instantly with FileNotFoundError the first time a best/-less
        iteration became the mission's new best — silently looping the
        mission for ~7h/558 iterations with no checkpoint ever produced and
        error_log left null, since each crash just triggered a re-plan
        instead of surfacing. A local rsync'd mirror can't answer this
        reliably either: rsync never runs with --delete, so a stale best/
        from an earlier iteration's sync can outlive the remote directory
        that produced it — this must check the remote host directly."""
        if not settings.sandbox_host:
            return bare_rel_dir
        check_cmd = (
            f"test -f {finetune_dir}/{bare_rel_dir}/best/adapters.safetensors && echo yes || "
            f"(test -f {finetune_dir}/{bare_rel_dir}/final/adapters.safetensors && echo final || echo no)"
        )
        try:
            result = subprocess.run(
                ["ssh", settings.sandbox_host, check_cmd],
                capture_output=True, text=True, timeout=30,
            )
        except Exception as exc:
            logger.warning(
                "LoopStateMachine: adapter existence check failed for %s (%s) — "
                "falling back to bare checkpoint dir", bare_rel_dir, exc,
            )
            return bare_rel_dir
        tag = result.stdout.strip()
        if tag in ("yes", "best"):
            return os.path.join(bare_rel_dir, "best")
        if tag == "final":
            logger.info(
                "LoopStateMachine: no best/ checkpoint for %s — using final/ directory", bare_rel_dir,
            )
            return os.path.join(bare_rel_dir, "final")
        logger.info(
            "LoopStateMachine: no best/ or final/ subfolder for %s — using bare directory", bare_rel_dir,
        )
        return bare_rel_dir

    @staticmethod
    def _distill_floor_margin(blended_total: Optional[int]) -> float:
        """Floor margin for distill, widened to tolerate one case of movement.

        distill's held-out slice is small (~23 cases) and its MCP stratum is
        exactly 1 case, so a single case flipping moves the blended rate by
        ~1/total — about 4.3 points at 23, well past the 3-point
        DPO_BASELINE_FLOOR_MARGIN. At the fixed margin, ordinary one-case noise
        reads as a regression and floors the iteration; a floored iteration is a
        non-result that never chains, so the mission would stall on noise alone.
        Scale the margin to just over one case so only a genuine multi-case drop
        floors. Never narrower than the dpo/grpo default.
        """
        if not blended_total:
            return DPO_BASELINE_FLOOR_MARGIN
        return max(DPO_BASELINE_FLOOR_MARGIN, 1.05 / blended_total)

    @staticmethod
    def _blended_under_anchor(text: str, anchor: "re.Match") -> Optional[float]:
        """Blended rate from the indented breakdown directly under ``anchor``.

        distill_train.py prints the breakdown immediately beneath each
        "Baseline:" / "Pass rate:" line, so the blended figure belonging to a
        given anchor is the first indented "blended:" line after it. Scanning
        the whole log instead would pick up whichever eval happened to print
        first, which is only the same thing when the log holds exactly one.
        """
        m = _DISTILL_BLENDED_LINE_RE.search(text, anchor.end())
        if not m:
            return None
        try:
            return float(m.group(3)) / 100.0
        except (ValueError, IndexError):
            return None

    def _prompt_variant_metric(self, mission_id: str) -> Optional[float]:
        """A prompt mission's goal metric, read from its OWN log.

        Unlike every other remote task type, a prompt run is not a training run
        followed by a separate scoring pass — the run IS the scoring pass. The
        generated script writes a variant and execs bare_eval on it, so the
        "Model-routed:" line in this mission's log is already the authoritative
        number over the same 54 cases every recipe ceiling is set against. There
        is nothing to re-score afterwards, and calling _run_bare_eval would score
        the production ADAPTER path rather than the variant prompt this mission
        produced.
        """
        log_path = self._sandbox.get_log_path(mission_id)
        if not os.path.isfile(log_path):
            return None
        try:
            with open(log_path, "r", errors="replace") as f:
                text = f.read()
        except Exception as exc:
            logger.warning(
                "LoopStateMachine: could not read prompt log mission=%s: %s", mission_id, exc,
            )
            return None
        report = _parse_bare_eval_report(text)
        if report.goal is None:
            logger.warning(
                "LoopStateMachine: no Model-routed line in prompt log mission=%s — the "
                "variant eval did not complete, or bare_eval's output shape changed",
                mission_id,
            )
            return None
        if report.static is not None or report.mcp is not None:
            if not hasattr(self, "_bare_eval_split"):
                self._bare_eval_split = {}
            self._bare_eval_split[mission_id] = report
        return report.goal

    def _distill_held_out_metric(self, mission_id: str) -> Optional[float]:
        """distill's goal metric = the held-out pass rate distill_train.py itself
        reports ("Best pass rate during training: X%"), read from this iteration's
        synced training log.

        NOT a full-set bare_eval.py run: distill_train.py trains on the train
        split, so the full case set includes training cases (leakage), and its
        full-set number (~0.89) never matches the held-out "Baseline:" line
        _dpo_run_diagnostics reads (~1.0 once a checkpoint saturates the small
        held-out set) — that mismatch floored every iteration and doom-looped
        mission b790c69d for ~9h. Reading the same held-out number keeps the
        goal metric and the floor baseline on one population.
        """
        log_path = self._sandbox.get_log_path(mission_id)
        if not os.path.isfile(log_path):
            return None
        try:
            with open(log_path, "r", errors="replace") as f:
                text = f.read()
        except Exception as exc:
            logger.warning(
                "LoopStateMachine: could not read distill log mission=%s: %s", mission_id, exc,
            )
            return None
        m = _DISTILL_BEST_BLENDED_RE.search(text)
        if m:
            try:
                return float(m.group(1)) / 100.0
            except ValueError:
                pass
        # Fall back to the blended breakdown under the LAST "Pass rate:" anchor
        # (the final held-out eval). Note this describes the final adapter, not
        # the best/ checkpoint that gets chained — they differ whenever the peak
        # was not the last step — so it is a degraded answer, not an equivalent
        # one. Never fall back to the "Pass rate:" headline itself: that is the
        # static rate, and returning it as a blended-scale goal metric is the
        # population mismatch this whole path exists to prevent.
        anchors = list(_PASS_RATE_RE.finditer(text))
        if anchors:
            blended = self._blended_under_anchor(text, anchors[-1])
            if blended is not None:
                logger.warning(
                    "LoopStateMachine: distill log has no 'Best blended pass rate during "
                    "training' line mission=%s — falling back to the final eval's blended "
                    "rate, which describes the final adapter rather than best/", mission_id,
                )
                return blended
        logger.warning(
            "LoopStateMachine: no held-out pass rate in distill log mission=%s", mission_id,
        )
        return None

    def _warm_start_bare_eval(self, mission_id: str, plan: dict) -> Optional[float]:
        """bare_eval of the recipe's warm-start adapter, measured once per
        mission and cached.

        The Phase 36 floor compares an iteration's goal metric against the
        warm-start's own score, and that comparison is only meaningful if both
        come from the same population. While distill's goal was the held-out
        slice, the baseline could be read free from the training log's
        "Baseline:" line. Now that the goal is bare_eval over all 78 cases, the
        log's baseline is the wrong population — it is the ~12-case held-out
        number, and flooring a 78-case goal against it would compare across
        populations exactly as the pre-2026-09-05 code did.

        So measure the warm-start the same way the goal is measured. It costs
        one extra bare_eval per MISSION (not per iteration) — ~15-25 min against
        ~2h of training — and it is the only way to floor like-for-like. Cached
        on the instance: a mission that re-plans or resumes must not pay it
        twice, and the warm-start cannot change mid-mission (it is recipe-locked
        and chaining only moves last_checkpoint_path, which is not what this
        scores).
        """
        if not hasattr(self, "_warm_start_score"):
            self._warm_start_score: dict = {}
        if mission_id in self._warm_start_score:
            return self._warm_start_score[mission_id]

        from backend.agent.code_generator import _resolve_hyperparams
        hp = _resolve_hyperparams(plan.get("recipe") or plan.get("task_type", ""), plan.get("hyperparameters", {}))
        adapter = hp.get("adapter", "")
        if hp.get("no_adapter", False):
            # Cold start BY DESIGN: LoRA weights are freshly initialised, so
            # there is no prior artifact whose score the mission "still has in
            # hand" and nothing for the Phase 36 floor to protect. The run
            # establishes a baseline rather than being measured against one.
            # Distinguished from the misconfiguration case below so a reader
            # can tell an intended cold start from a recipe missing its adapter.
            logger.info(
                "LoopStateMachine: cold start mission=%s — no warm-start to measure, "
                "floor disabled by design (this run establishes the baseline)", mission_id,
            )
            self._warm_start_score[mission_id] = None
            return None
        if not adapter:
            logger.warning(
                "LoopStateMachine: no warm-start adapter in recipe mission=%s and "
                "no_adapter not set — baseline floor disabled. If this recipe is a "
                "cold start, declare no_adapter: true so the intent is explicit",
                mission_id,
            )
            self._warm_start_score[mission_id] = None
            return None

        logger.info(
            "LoopStateMachine: measuring warm-start %s for mission=%s (once per mission)",
            adapter, mission_id,
        )
        score = self._run_bare_eval(mission_id, plan, 0, adapter_override=adapter)
        self._warm_start_score[mission_id] = score
        if score is None:
            logger.warning(
                "LoopStateMachine: warm-start bare_eval failed mission=%s — floor "
                "disabled rather than compared against a different population",
                mission_id,
            )
        return score

    @staticmethod
    def _local_ensemble_finetune_dir() -> Optional[str]:
        """Host path to Ensemble ``finetune/`` from ``ASTRA_PRODUCT_RECIPES``."""
        try:
            from backend.services.recipe_paths import parse_product_recipes
            packs = parse_product_recipes()
            recipes_dir = packs.get("ensemble") or ""
            if not recipes_dir:
                return None
            # astra_recipes → repo root → finetune/
            root = os.path.dirname(recipes_dir.rstrip(os.sep))
            candidate = os.path.join(root, "finetune")
            return candidate if os.path.isdir(candidate) else None
        except Exception:
            return None

    def _push_ensemble_finetune_scripts(self, finetune_dir: str) -> None:
        """Best-effort scp of local bare_eval/star onto Mini before remote eval/train.

        ``sync_mini_training.sh`` lands files under ``~/finetune/finetune/``, but
        bare_eval is invoked as ``cd ~/finetune && python bare_eval.py``. A stale
        flat copy importing ``grpo_train`` makes every suite score ``None``.
        """
        local = self._local_ensemble_finetune_dir()
        host = (settings.sandbox_host or "").strip()
        if not local or not host or not finetune_dir:
            return
        # Flat + nested: suite eval uses flat bare_eval.py; plugins use finetune/.
        names = (
            "bare_eval.py",
            "generate_once.py",
            "star.py",
            "grpo.py",
            "_repo_paths.py",
            "_platform_preflight.py",
            "prepare_finetune_data.py",
            "routing_oracle.py",
        )
        for name in names:
            src = os.path.join(local, name)
            if not os.path.isfile(src):
                continue
            for remote_rel in (name, os.path.join("finetune", name)):
                remote = f"{host}:{finetune_dir.rstrip('/')}/{remote_rel}"
                try:
                    subprocess.run(
                        ["scp", "-q", src, remote],
                        capture_output=True, text=True, timeout=60, check=False,
                    )
                except Exception as exc:
                    logger.warning(
                        "LoopStateMachine: scp %s → %s failed: %s", name, remote, exc
                    )

    def _run_bare_eval(
        self, mission_id: str, plan: dict, current_iteration: int,
        adapter_override: Optional[str] = None,
        no_adapter: bool = False,
    ) -> Optional[float]:
        """Post-training authoritative pass_rate check for finetune-remote
        missions,
        via product bare_eval.py — the real adapter-discriminating
        eval tool (docs/FINETUNE.md: run_eval.py is saturated and doesn't
        distinguish between adapters; bare_eval.py is the one that does).

        USED FOR DISTILL TOO as of 2026-09-06. It previously was not, on the
        reasoning that bare_eval scores the full case set and distill trains on
        part of it — so the score is inflated by training cases. That reasoning
        was right about the leak and wrong about which number to prefer: the
        held-out slice it was replaced with turned out to be BIASED, not merely
        optimistic. Mission 6470e2db scored 11/12 (91.7%) held-out and 61/78
        (78.2%) on bare_eval with the same weights — a 13-point gap that 12
        cases at 8.3 points each cannot produce by variance. A leaky number over
        the real population beats an unbiased-looking one over a slice that does
        not represent it, because the leak is a known, bounded, constant offset
        and the sampling bias is none of those. Held-out is now a progress
        signal only (pass_rate_heldout telemetry) and never gates chaining.

        ``adapter_override`` scores an arbitrary adapter path instead of this
        iteration's checkpoint — used to measure the warm-start once per mission
        so the baseline floor compares like-for-like (see
        _warm_start_bare_eval).

        Runs on the Mac Mini over SSH (~12 min per docs); analogous to
        _run_goal_metric_eval for RL missions, which this task type can't use
        (no Gym env, no SB3/actor_critic checkpoint file — adapters are
        .safetensors, not .zip/.pth).

        adapter_rel is iteration-scoped (see finetune_checkpoint_dir()'s
        docstring) — the mission-level-only path this used to hardcode meant
        every iteration's --save-dir write clobbered whatever the previous
        iteration had left there, so this eval could silently score a
        different iteration's checkpoint than the one that had just finished.
        """
        from backend.agent.code_generator import _resolve_hyperparams

        task_type = plan.get("task_type", "")
        hp = _resolve_hyperparams(plan.get("recipe") or task_type, plan.get("hyperparameters", {}))
        finetune_dir = hp.get("finetune_dir", "")
        prompt_template = hp.get("prompt_template", "")
        python_bin = hp.get("python_bin", "")
        if not (finetune_dir and prompt_template and python_bin and settings.sandbox_host):
            logger.warning(
                "LoopStateMachine: missing finetune_dir/prompt_template/python_bin/"
                "sandbox_host for bare_eval mission=%s", mission_id,
            )
            return None

        # Refresh Mini copies so suite eval does not run a stale grpo_train import.
        self._push_ensemble_finetune_scripts(str(finetune_dir))

        if adapter_override:
            adapter_rel = adapter_override
        else:
            if task_type == "post-training":
                stage_idx = plan.get("stage_index", 0)
                active_t = plan.get("active_task_type", "sft")
                bare_rel = f"adapters/astra_{mission_id[:8]}_stage{stage_idx+1}_{active_t}_iter{current_iteration}"
            else:
                bare_rel = f"adapters/astra_{mission_id[:8]}_iter{current_iteration}"
            adapter_rel = self._resolve_adapter_or_bare(finetune_dir, bare_rel)
        model_name = hp.get("base_model") or hp.get("model") or plan.get("model") or ""
        model_flag = f"--model {model_name} " if model_name else ""
        adapter_flag = "--no-adapter" if no_adapter else f"--adapter {adapter_rel}"
        cmd = (
            f"cd {finetune_dir} && {python_bin} bare_eval.py "
            f"{model_flag}{adapter_flag} --prompt-template {prompt_template}"
        )
        try:
            result = subprocess.run(
                ["ssh", settings.sandbox_host, cmd],
                # 30 min was sized for an adapter-guided 12B (~15-25 min). A
                # measured raw 12B on conductor_gemma.md took 69 min — untrained
                # models generate long completions and hit eval_max_tokens on
                # most cases. Since this call is now the goal metric rather than
                # a cross-check, a timeout loses the iteration's only real
                # number, so allow for the slow case.
                capture_output=True, text=True, timeout=5400,
            )
        except Exception as exc:
            logger.warning("LoopStateMachine: bare_eval failed mission=%s: %s", mission_id, exc)
            return None

        report = _parse_bare_eval_report(result.stdout)

        # Stash the split for the caller to record as diagnostics. Keyed by
        # mission so a concurrent mission's report can't be misattributed.
        if report.static is not None or report.mcp is not None:
            if not hasattr(self, "_bare_eval_split"):
                self._bare_eval_split = {}
            self._bare_eval_split[mission_id] = report

        if report.goal is None:
            logger.warning(
                "LoopStateMachine: bare_eval produced no parseable pass rate mission=%s "
                "stdout_tail=%s stderr_tail=%s",
                mission_id, result.stdout[-500:], result.stderr[-500:],
            )
            return None
        return report.goal

    async def _append_telemetry_metric(
        self, mission_id: str, name: str, value: float, iteration: int
    ) -> None:
        """Write a metric event to telemetry.jsonl and broadcast to connected HUD clients."""
        import json as _json
        from backend.services.connection_manager import manager

        # Step used to be ``iteration * 500000`` so MetricChart could order
        # end-of-iter points on RL runs. MetricGap buckets by ``iteration`` now,
        # and dual-charting loss + pass_rate for fine-tunes treated those
        # synthetic millions as real x values (ghost points near 3.5M). Use the
        # mission iteration as step; mid-run tailed pass_rate keeps its own
        # 0..N counter via emit_metric.
        payload = {
            "type": "metric",
            "mission_id": mission_id,
            "name": name,
            "value": value,
            "step": iteration,
            "iteration": iteration,
        }
        path = os.path.join(settings.data_path, "missions", mission_id, "telemetry.jsonl")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "a") as f:
            f.write(_json.dumps(payload) + "\n")
        await manager.broadcast(mission_id, payload)

    # ── Sandbox polling ────────────────────────────────────────────────────────

    def _local_acc_from_log(self, mission_id: str, pattern: re.Pattern) -> Optional[float]:
        """Best accuracy scraped from the local sandbox.log (embed/rerank)."""
        log_path = self._sandbox.get_log_path(mission_id) if self._sandbox else ""
        if not log_path or not os.path.isfile(log_path):
            log_path = os.path.join(settings.data_path, "missions", mission_id, "sandbox.log")
        if not os.path.isfile(log_path):
            return None
        best: Optional[float] = None
        with open(log_path, "r", errors="replace") as f:
            for match in pattern.finditer(f.read()):
                acc = float(match.group(1))
                if best is None or acc > best:
                    best = acc
        return best

    def _rlcd_calib_from_log(self, mission_id: str) -> dict:
        """Calibration metrics from the lowest-Brier RLCD eval block.

        ``best/`` is the lowest-Brier checkpoint, so ECE / NLL / pass_rate come
        from that same printed block rather than mixing independent extrema.
        """
        log_path = self._sandbox.get_log_path(mission_id) if self._sandbox else ""
        if not log_path or not os.path.isfile(log_path):
            log_path = os.path.join(settings.data_path, "missions", mission_id, "sandbox.log")
        if not os.path.isfile(log_path):
            return {}
        text = open(log_path, "r", errors="replace").read()
        return parse_rlcd_calib_log(text)

    def _ensemble_routing_capability(self, plan: dict) -> bool:
        """Ensemble routing SFT uses bare_eval; platform / decision CPT·SFT use robustness.

        Decision recipes (``ensemble_decision_*``, ``decision_*``, RLCD) score
        ``decision_prompt`` / Brier — not Conductor JSON — so they must not hit
        routing bare_eval as the SFT/CPT capability gate.
        """
        plan = plan or {}
        recipe = str(plan.get("recipe") or "")
        if plan.get("task_type") == "post-training" or plan.get("stages"):
            stages = plan.get("stages") or []
            idx = plan.get("stage_index", 0)
            if isinstance(idx, int) and 0 <= idx < len(stages) and isinstance(stages[idx], dict):
                recipe = str(stages[idx].get("recipe") or recipe)
        if not recipe.startswith("ensemble_"):
            return False
        low = recipe.lower()
        if "decision" in low or "rlcd" in low:
            return False
        return True

    def _collect_capability_metrics(
        self,
        mission_id: str,
        plan: dict,
        current_iteration: int,
        current_metrics: dict,
        *,
        ensemble_routing: bool,
    ) -> None:
        """Run the capability slice and record the run baseline once."""
        if not hasattr(self, "_capability_baseline"):
            self._capability_baseline = {}
        key = "pass_rate" if ensemble_routing else "robustness_pass_rate"
        if mission_id not in self._capability_baseline:
            self._capability_baseline[mission_id] = self._measure_capability(
                mission_id, plan, current_iteration, ensemble_routing=ensemble_routing,
                baseline=True,
            )
        current = self._measure_capability(
            mission_id, plan, current_iteration, ensemble_routing=ensemble_routing,
            baseline=False,
        )
        if current is not None:
            current_metrics[key] = current
        baseline = self._capability_baseline.get(mission_id)
        if baseline is not None:
            current_metrics[f"{key}_baseline"] = baseline

    def _capability_gate_ok(self, mission_id: str, current_metrics: dict, *, ensemble_routing: bool) -> bool:
        key = "pass_rate" if ensemble_routing else "robustness_pass_rate"
        baseline = getattr(self, "_capability_baseline", {}).get(mission_id)
        if baseline is None:
            baseline = current_metrics.get(f"{key}_baseline")
        return capability_survived(current_metrics.get(key), baseline)

    def _measure_capability(
        self,
        mission_id: str,
        plan: dict,
        current_iteration: int,
        *,
        ensemble_routing: bool,
        baseline: bool,
    ) -> Optional[float]:
        if ensemble_routing:
            return self._measure_routing_capability(
                mission_id, plan, current_iteration, baseline=baseline,
            )
        return self._measure_robustness_capability(
            mission_id, plan, current_iteration, baseline=baseline,
        )

    def _measure_routing_capability(
        self, mission_id: str, plan: dict, current_iteration: int, *, baseline: bool,
    ) -> Optional[float]:
        plan = dict(plan or {})
        hp = dict(plan.get("hyperparameters") or {})
        if not hp.get("prompt_template"):
            hp["prompt_template"] = "backend/prompts/conductor_min.md"
            plan["hyperparameters"] = hp
        warm = None
        if baseline:
            warm = (
                plan.get("warm_start_adapter")
                or hp.get("adapter")
                or hp.get("resume_adapter")
            )
        try:
            return self._run_bare_eval(
                mission_id,
                plan,
                current_iteration,
                adapter_override=str(warm) if warm else None,
                no_adapter=baseline and not warm,
            )
        except Exception as exc:
            logger.warning("capability routing eval failed mission=%s: %s", mission_id, exc)
            return None

    def _measure_robustness_capability(
        self, mission_id: str, plan: dict, current_iteration: int, *, baseline: bool,
    ) -> Optional[float]:
        try:
            from astraeval.registry import get_suite
            from backend.services.lora_infer import resolve_infer_config, run_lora_infer
        except Exception as exc:
            logger.warning("robustness suite import failed: %s", exc)
            return None
        suite = get_suite("robustness_context")
        hp = dict((plan or {}).get("hyperparameters") or {})
        adapter = None
        if baseline:
            adapter = (
                (plan or {}).get("warm_start_adapter")
                or hp.get("adapter")
                or hp.get("resume_adapter")
            )
        else:
            # Post-training adapters are stage-scoped
            # (astra_<id>_stage1_cpt_iterN/best), not astra_<id>_iterN/best.
            # Using the flat path made robustness always miss → capability gate
            # never passed → CPT stages with eval_loss already under the
            # precursor bar never advanced (9699709c).
            if (plan or {}).get("task_type") == "post-training" or (plan or {}).get("stages"):
                stage_idx = int((plan or {}).get("stage_index") or 0)
                active_t = str(
                    (plan or {}).get("active_task_type")
                    or ((plan or {}).get("stages") or [{}])[stage_idx].get("task")
                    or "sft"
                )
                adapter = finetune_checkpoint_dir_relative(
                    mission_id, current_iteration, stage_idx, active_t,
                )
            else:
                adapter = f"adapters/astra_{mission_id[:8]}_iter{current_iteration}/best"
            finetune_dir = str(hp.get("finetune_dir") or "")
            if finetune_dir:
                adapter = self._resolve_adapter_or_bare(
                    finetune_dir, adapter[: -len("/best")],
                )
        try:
            cfg = resolve_infer_config(
                checkpoint_path=adapter,
                weights_path=None,
                extra_metadata={"adapter_rel": adapter or ""},
                mission_plan=plan,
                mission_last_checkpoint=adapter,
                allow_bare=not adapter,
            )
        except Exception as exc:
            logger.warning("robustness infer config failed mission=%s: %s", mission_id, exc)
            return None

        def _infer(prompt: str) -> str:
            result = run_lora_infer(
                model_id=mission_id,
                prompt=prompt,
                cfg=cfg,
                max_tokens=64,
                temperature=0.0,
            )
            return str(getattr(result, "completion", "") or "")

        try:
            scored = suite.run(None, infer_fn=_infer)
        except Exception as exc:
            logger.warning("robustness suite failed mission=%s: %s", mission_id, exc)
            return None
        return float(scored.primary)

    def _mlx_val_loss_from_log(self, mission_id: str) -> Optional[float]:
        """Lowest Val loss scraped from sandbox.log (legacy or mlx-lm 0.32 Rich)."""
        log_path = self._sandbox.get_log_path(mission_id) if self._sandbox else ""
        if not log_path or not os.path.isfile(log_path):
            log_path = os.path.join(settings.data_path, "missions", mission_id, "sandbox.log")
        if not os.path.isfile(log_path):
            return None
        best: Optional[float] = None
        with open(log_path, "r", errors="replace") as f:
            clean = _ANSI_ESCAPE_RE.sub("", f.read())
            for match in _MLX_VAL_LOSS_RE.finditer(clean):
                _, val = _extract_mlx_step_loss(match)
                if best is None or val < best:
                    best = val
        return best

    def _mean_reward_from_log(self, mission_id: str) -> Optional[float]:
        """Highest ``Mean reward: X`` / ``[... mean_reward=X]`` scraped from sandbox.log."""
        log_path = self._sandbox.get_log_path(mission_id) if self._sandbox else ""
        if not log_path or not os.path.isfile(log_path):
            log_path = os.path.join(settings.data_path, "missions", mission_id, "sandbox.log")
        if not os.path.isfile(log_path):
            return None
        best: Optional[float] = None
        with open(log_path, "r", errors="replace") as f:
            for match in _MEAN_REWARD_RE.finditer(f.read()):
                val = _extract_mean_reward(match)
                if best is None or val > best:
                    best = val
        return best

    def _embed_triplet_acc_from_log(self, mission_id: str) -> Optional[float]:
        """Best Triplet accuracy scraped from the local sandbox.log (Phase 6a)."""
        return self._local_acc_from_log(mission_id, _TRIPLET_ACC_RE)

    def _rerank_acc_from_log(self, mission_id: str) -> Optional[float]:
        """Best Rerank accuracy scraped from the local sandbox.log (Phase 6b)."""
        return self._local_acc_from_log(mission_id, _RERANK_ACC_RE)

    def _hstu_hr_at_10_from_log(self, mission_id: str) -> Optional[float]:
        """Best HR@10 scraped from the local sandbox.log (generative-recommenders)."""
        return self._local_acc_from_log(mission_id, _HR_AT_10_RE)

    def _hstu_ndcg_at_10_from_log(self, mission_id: str) -> Optional[float]:
        """Best NDCG@10 scraped from the local sandbox.log (generative-recommenders)."""
        return self._local_acc_from_log(mission_id, _NDCG_AT_10_RE)

    def _local_min_from_log(self, mission_id: str, pattern: re.Pattern) -> Optional[float]:
        """Lowest value scraped from the local sandbox.log (lower-is-better metrics)."""
        log_path = self._sandbox.get_log_path(mission_id) if self._sandbox else ""
        if not log_path or not os.path.isfile(log_path):
            log_path = os.path.join(settings.data_path, "missions", mission_id, "sandbox.log")
        if not os.path.isfile(log_path):
            return None
        best: Optional[float] = None
        with open(log_path, "r", errors="replace") as f:
            for match in pattern.finditer(f.read()):
                val = float(match.group(1))
                if best is None or val < best:
                    best = val
        return best

    def _lstm_mae_from_log(self, mission_id: str) -> Optional[float]:
        """Lowest model MAE scraped from the local sandbox.log."""
        return self._local_min_from_log(mission_id, _MAE_RE)

    def _lstm_mae_ratio_from_log(self, mission_id: str) -> Optional[float]:
        """Lowest MAE ratio scraped from the local sandbox.log."""
        return self._local_min_from_log(mission_id, _MAE_RATIO_RE)

    _FLYWHEEL_AXIS_KEYS = (
        "dataset_id",
        "dataset_rev",
        "suite_id",
        "suite_rev",
        "eval_suite",
        "capability_suite",
        "last_fail_slice",
        "last_fail_slice_case_ids",
        "fail_slice_focus",
    )

    def _ensure_flywheel_axes(self, plan: dict, prior: Optional[dict] = None) -> None:
        """Preserve / rehydrate dataset_* + suite_* after Lead Agent replan."""
        if not isinstance(plan, dict):
            return
        if isinstance(prior, dict):
            for key in self._FLYWHEEL_AXIS_KEYS:
                if key in prior and key not in plan:
                    plan[key] = prior[key]
        if plan.get("dataset_id") and plan.get("suite_id"):
            return
        # Rehydrate from recipe YAML when axes were wiped.
        recipe = str(plan.get("recipe") or "").removesuffix(".yaml").removesuffix(".yml")
        if not recipe:
            return
        try:
            from backend.services.recipe_paths import find_recipe_file
            import yaml

            fpath = find_recipe_file(recipe)
            if not fpath:
                return
            with open(fpath) as f:
                rc = yaml.safe_load(f) or {}
            if "dataset_id" not in plan and rc.get("dataset_id"):
                plan["dataset_id"] = str(rc["dataset_id"])
                if rc.get("dataset_rev") is not None:
                    plan["dataset_rev"] = int(rc["dataset_rev"])
            sid = rc.get("eval_suite") or rc.get("suite_id")
            if "suite_id" not in plan and sid:
                plan["suite_id"] = str(sid)
                if rc.get("suite_rev") is not None:
                    plan["suite_rev"] = int(rc["suite_rev"])
        except Exception as exc:
            logger.warning("flywheel axis rehydrate failed recipe=%s: %s", recipe, exc)

    def _suite_axes(self, plan: dict) -> tuple:
        suite_id = str(plan.get("suite_id") or plan.get("eval_suite") or "").strip()
        suite_rev = int(plan.get("suite_rev") or 1)
        dataset_id = str(plan.get("dataset_id") or "").strip()
        dataset_rev = plan.get("dataset_rev")
        dataset_ref = (
            f"{dataset_id}@{int(dataset_rev)}" if dataset_id and dataset_rev is not None
            else (dataset_id or None)
        )
        return suite_id, suite_rev, dataset_ref

    def _emit_fail_slice(
        self,
        mission_id: str,
        plan: dict,
        *,
        primary: float,
        primary_metric: str,
        case_ids: list,
        population_fingerprint: Optional[str] = None,
        diagnostics: Optional[dict] = None,
    ) -> Optional[str]:
        """Write FailSlice into AstraData bank; return path or None."""
        from astradata.fail_slice import FailSlice, FailSliceStore

        suite_id, suite_rev, dataset_ref = self._suite_axes(plan)
        if not suite_id:
            suite_id = "unknown"
        store = FailSliceStore(
            bank_root=os.path.join(settings.data_path, "astradata", "fail_slices")
        )
        slice_ = FailSlice(
            suite_id=suite_id,
            suite_rev=suite_rev,
            case_ids=list(case_ids or []),
            primary=float(primary),
            primary_metric=primary_metric,
            mission_id=mission_id,
            dataset_ref=dataset_ref,
            population_fingerprint=population_fingerprint,
            diagnostics=dict(diagnostics or {}),
        )
        path = store.write(slice_)
        # Link on plan for HUD / follow-on focus_cases.
        plan["last_fail_slice"] = str(path)
        plan["last_fail_slice_case_ids"] = list(case_ids or [])
        logger.info(
            "FailSlice written mission=%s path=%s cases=%d",
            mission_id, path, len(case_ids or []),
        )
        return str(path)

    def _emit_fail_slice_from_bare(
        self, mission_id: str, plan: dict, goal_val: Optional[float]
    ) -> None:
        if goal_val is None:
            return
        report = getattr(self, "_bare_eval_split", {}).get(mission_id)
        case_ids: list = []
        diagnostics: dict = {}
        if report is not None:
            diagnostics = {
                "static": getattr(report, "static", None),
                "mcp": getattr(report, "mcp", None),
                "blended": getattr(report, "blended", None),
            }
        self._emit_fail_slice(
            mission_id,
            plan,
            primary=float(goal_val),
            primary_metric="pass_rate",
            case_ids=case_ids,
            diagnostics=diagnostics,
        )

    @staticmethod
    def _gym_suite_id_from_plan(plan: dict) -> Optional[str]:
        """Return registered Gym suite_id when the plan stamps one, else None."""
        from astraeval.suites.gym import GYM_SPECS

        sid = str(plan.get("suite_id") or plan.get("eval_suite") or "").strip()
        return sid if sid in GYM_SPECS else None

    def _run_gym_suite(
        self, mission_id: str, plan: dict, current_iteration: int
    ) -> Optional[float]:
        """Authoritative Gym primary via AstraEval GymSuite."""
        from astraeval.registry import get_suite
        from astraeval.suites.gym import GYM_SPECS

        suite_id, suite_rev, _ = self._suite_axes(plan)
        if not suite_id or suite_id not in GYM_SPECS:
            suite_id = self._gym_suite_id_from_plan(plan) or ""
            if not suite_id:
                return None
            suite_rev = int(plan.get("suite_rev") or 1)

        checkpoint_dir = os.path.join(
            settings.data_path, "missions", mission_id, "checkpoints"
        )
        candidates = [
            os.path.join(checkpoint_dir, "best_model.zip"),
            os.path.join(checkpoint_dir, "best_model.pth"),
            os.path.join(checkpoint_dir, "value_net.pt"),
            checkpoint_dir,
        ]
        ckpt = next((c for c in candidates if os.path.exists(c)), checkpoint_dir)
        try:
            suite = get_suite(suite_id, suite_rev)
            result = suite.run(ckpt)
            diagnostics = dict(result.diagnostics or {})
            self._emit_fail_slice(
                mission_id,
                plan,
                primary=result.primary,
                primary_metric=result.primary_metric,
                case_ids=result.case_ids,
                population_fingerprint=result.population_fingerprint,
                diagnostics=diagnostics,
            )
            return float(result.primary)
        except Exception as exc:
            logger.warning(
                "LoopStateMachine: GymSuite failed mission=%s suite=%s: %s",
                mission_id, suite_id, exc,
            )
            return None

    def _run_hstu_suite(
        self, mission_id: str, plan: dict, current_iteration: int
    ) -> Optional[float]:
        """Authoritative HR@10 via AstraEval HstuHr10Suite."""
        from astraeval.registry import get_suite

        suite_id, suite_rev, _dataset_ref = self._suite_axes(plan)
        if not suite_id:
            suite_id, suite_rev = "hstu_hr10", 1
        ckpt_dir = os.path.join(
            settings.data_path, "missions", mission_id, "checkpoints"
        )
        # Prefer iteration-scoped then best.pt / last.pt
        candidates = [
            os.path.join(ckpt_dir, "best.pt"),
            os.path.join(ckpt_dir, "last.pt"),
            ckpt_dir,
        ]
        ckpt = next((c for c in candidates if os.path.exists(c)), ckpt_dir)
        try:
            suite = get_suite(suite_id if suite_id.startswith("hstu") else "hstu_hr10", suite_rev)
            # Prefer checkpoint-embedded metric; fall back to log scrape as dict.
            result = None
            try:
                result = suite.run(ckpt)
            except Exception:
                hr = self._hstu_hr_at_10_from_log(mission_id)
                if hr is None:
                    raise
                result = suite.run({"hr_at_10": hr})
            self._emit_fail_slice(
                mission_id,
                plan,
                primary=result.primary,
                primary_metric=result.primary_metric,
                case_ids=result.case_ids,
                population_fingerprint=result.population_fingerprint,
                diagnostics=result.diagnostics,
            )
            return float(result.primary)
        except Exception as exc:
            logger.warning(
                "LoopStateMachine: HstuHr10Suite failed mission=%s: %s", mission_id, exc
            )
            return None

    def _run_lstm_suite(
        self, mission_id: str, plan: dict, current_iteration: int
    ) -> Optional[dict]:
        """Authoritative test MAE via AstraEval SpyReturnMaeSuite."""
        from astraeval.registry import get_suite

        suite_id, suite_rev, _dataset_ref = self._suite_axes(plan)
        if not suite_id:
            suite_id, suite_rev = "spy_return_mae", 1
        ckpt_dir = os.path.join(
            settings.data_path, "missions", mission_id, "checkpoints"
        )
        candidates = [
            os.path.join(ckpt_dir, "best.pt"),
            os.path.join(ckpt_dir, "last.pt"),
            ckpt_dir,
        ]
        ckpt = next((c for c in candidates if os.path.exists(c)), ckpt_dir)
        try:
            suite = get_suite(
                suite_id if suite_id.startswith("spy_return") else "spy_return_mae",
                suite_rev,
            )
            result = None
            try:
                result = suite.run(ckpt)
            except Exception:
                mae = self._lstm_mae_from_log(mission_id)
                if mae is None:
                    raise
                payload = {"mae": mae}
                ratio = self._lstm_mae_ratio_from_log(mission_id)
                if ratio is not None:
                    payload["mae_ratio"] = ratio
                result = suite.run(payload)
            self._emit_fail_slice(
                mission_id,
                plan,
                primary=result.primary,
                primary_metric=result.primary_metric,
                case_ids=result.case_ids,
                population_fingerprint=result.population_fingerprint,
                diagnostics=result.diagnostics,
            )
            out = {"mae": float(result.primary)}
            for key in ("mae_ratio", "naive_mae", "rmse", "directional_acc", "zero_mae"):
                if key in result.diagnostics:
                    out[key] = float(result.diagnostics[key])
            return out
        except Exception as exc:
            logger.warning(
                "LoopStateMachine: SpyReturnMaeSuite failed mission=%s: %s", mission_id, exc
            )
            return None

    def _run_routing_suite(
        self, mission_id: str, plan: dict, current_iteration: int
    ) -> Optional[float]:
        """Authoritative pass_rate via AstraEval RoutingBareEvalSuite (rft vertical)."""
        from astraeval.registry import get_suite

        # Reuse legacy bare_eval execution, then wrap as suite report.
        score = self._run_bare_eval(mission_id, plan, current_iteration)
        if score is None:
            return None
        suite_id, suite_rev, _ = self._suite_axes(plan)
        if not suite_id:
            suite_id, suite_rev = "routing_bare", 1
        report = getattr(self, "_bare_eval_split", {}).get(mission_id)
        case_ids: list = []
        diagnostics: dict = {"source": "bare_eval"}
        if report is not None:
            diagnostics.update({
                "static": getattr(report, "static", None),
                "mcp": getattr(report, "mcp", None),
                "blended": getattr(report, "blended", None),
            })
        try:
            suite = get_suite(
                suite_id if "routing" in suite_id or suite_id == "routing_bare" else "routing_bare",
                suite_rev,
            )
            result = suite.run(
                None,
                report={
                    "primary": float(score),
                    "case_ids": case_ids,
                    "diagnostics": diagnostics,
                    "frozen_clock": f"suite_rev={suite_rev}",
                },
            )
            self._emit_fail_slice(
                mission_id,
                plan,
                primary=result.primary,
                primary_metric=result.primary_metric,
                case_ids=result.case_ids,
                population_fingerprint=result.population_fingerprint,
                diagnostics=result.diagnostics,
            )
            return float(result.primary)
        except Exception as exc:
            logger.warning(
                "LoopStateMachine: RoutingBareEvalSuite failed mission=%s: %s",
                mission_id, exc,
            )
            self._emit_fail_slice(
                mission_id,
                plan,
                primary=float(score),
                primary_metric="pass_rate",
                case_ids=case_ids,
                diagnostics=diagnostics,
            )
            return float(score)

    def _read_telemetry_metrics(self, mission_id: str, offset: int = 0) -> dict:
        """Return {metric_name: peak_value} for metric events written to telemetry.jsonl since offset.

        Uses the MAX value seen per metric key so that the state machine always
        records the iteration's best performance, not just the last eval snapshot.
        """
        import json as _json
        path = os.path.join(settings.data_path, "missions", mission_id, "telemetry.jsonl")
        metrics: dict = {}
        if not os.path.isfile(path):
            return metrics
        with open(path, "r") as f:
            f.seek(offset)
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    event = _json.loads(line)
                    if (event.get("type") == "metric" or "name" in event) and "name" in event and "value" in event:
                        name, val = event["name"], event["value"]
                        if name in _LOWER_IS_BETTER or metric_is_lower_better(name):
                            if name not in metrics or val < metrics[name]:
                                metrics[name] = val
                        else:
                            if name not in metrics or val > metrics[name]:
                                metrics[name] = val
                except Exception:
                    pass
        return metrics

    async def _wait_for_sandbox(
        self, mission_id: str, log_offset: int = 0, task_type: Optional[str] = None,
        current_iteration: int = 0, plan: Optional[dict] = None,
    ) -> Optional[str]:
        """Poll until the sandbox exits. Returns error output if it failed, else None."""
        log_path = self._sandbox.get_log_path(mission_id)
        pass_rate_step = 0
        # Fresh per-iteration fallback tracker — a stale best from a prior
        # (successfully bare_eval'd) iteration must not leak into this one's
        # fallback if this iteration's official eval also fails.
        if not hasattr(self, "_live_pass_rate_best"):
            self._live_pass_rate_best: dict = {}
        self._live_pass_rate_best.pop(mission_id, None)
        while self._sandbox.is_alive(mission_id):
            await asyncio.sleep(EVAL_POLL_INTERVAL)
            if task_type in _FINETUNE_REMOTE_TASK_TYPES:
                pass_rate_step = await self._tail_remote_metrics(
                    mission_id, task_type, pass_rate_step, current_iteration, plan=plan
                )

        # Only read content written by THIS run (skip prior runs' output)
        content = ""
        if os.path.isfile(log_path):
            # errors="replace": this log is the training subprocess's raw stdout —
            # for dpo/grpo it includes model-generated completions during pair
            # collection, which can contain arbitrary/non-UTF-8 bytes. A single
            # bad byte must not crash the eval step and fail an otherwise-healthy
            # mission (confirmed via a real incident: byte 0x96 mid-log killed a
            # run that had already finished all 3 training epochs).
            with open(log_path, "r", errors="replace") as f:
                f.seek(0, os.SEEK_END)
                file_size = f.tell()
                actual_offset = log_offset if log_offset <= file_size else 0
                f.seek(actual_offset)
                content = f.read()
            # Ignore benign warnings (telemetry timeouts, warm-start mismatches)
            # and only flag real Python errors with a traceback.
            fatal_lines = [
                line for line in content.splitlines()
                if ("Traceback" in line or "Error" in line or ": error:" in line or "[Errno " in line or "can't open file" in line)
                and "Telemetry error" not in line
                and "Warm-start skipped" not in line
                and not _EVAL_CASE_FAILURE_RE.match(line)
            ]
            if fatal_lines:
                return content

        # Local embed/rerank/hstu/lstm runs are NOT in _FINETUNE_REMOTE_TASK_TYPES (no
        # SSH Mini), so live remote-tail never runs. Scrape metrics from this
        # run's sandbox.log after exit so the goal metric reaches the check.
        if task_type == "embed" and content:
            for match in _TRIPLET_ACC_RE.finditer(content):
                acc = float(match.group(1))
                await emit_metric(
                    mission_id, "triplet_acc", acc, step=1, iteration=current_iteration
                )
        if task_type == "rerank" and content:
            for match in _RERANK_ACC_RE.finditer(content):
                acc = float(match.group(1))
                await emit_metric(
                    mission_id, "rerank_acc", acc, step=1, iteration=current_iteration
                )
        if task_type == "hstu" and content:
            for match in _HR_AT_10_RE.finditer(content):
                await emit_metric(
                    mission_id, "hr_at_10", float(match.group(1)),
                    step=1, iteration=current_iteration,
                )
            for match in _NDCG_AT_10_RE.finditer(content):
                await emit_metric(
                    mission_id, "ndcg_at_10", float(match.group(1)),
                    step=1, iteration=current_iteration,
                )
        if task_type == "lstm" and content:
            for match in _MAE_RE.finditer(content):
                await emit_metric(
                    mission_id, "mae", float(match.group(1)),
                    step=1, iteration=current_iteration,
                )
            for match in _MAE_RATIO_RE.finditer(content):
                await emit_metric(
                    mission_id, "mae_ratio", float(match.group(1)),
                    step=1, iteration=current_iteration,
                )

        return None

    async def _tail_remote_metrics(
        self, mission_id: str, task_type: str, pass_rate_step: int, current_iteration: int = 0,
        plan: Optional[dict] = None,
    ) -> int:
        """Fetch new remote log output (SSHSandbox.tail_new_output), mirror
        filtered lines as ``type=log`` for the Event Stream, and extract typed
        metrics for charts / the goal loop:
          - "pass_rate": goal metric, from "Pass rate: X% (n/total)" lines,
            using a local incrementing step counter for "step" (chart x-axis,
            returned for the next call) but the REAL mission iteration for
            "iteration" — MetricGap's sparkline buckets readings by iteration,
            and pass_rate_step resets to 0 at the start of every sandbox
            attempt, so tagging it as "iteration" would collide a later
            iteration's first reading with an earlier iteration's own data.
          - "loss": training signal shown continuously in MetricChart's history
            — same relationship pass_rate has to mean_reward for RL, or eval_loss
            doubling as both signal and goal for ml/sft. GRPO prints it every
            --steps-per-report steps; DPO prints per-step loss (distill-shaped
            line) plus epoch avg_loss. "step" is the script's own reported
            step/epoch number (chart x-axis); "iteration" is the real mission
            iteration.
        Narrative visibility does **not** depend on status regexes — unknown
        trainer banners still appear as ``log`` events.
        No-op (returns pass_rate_step unchanged) for backends that don't
        support live tailing, or if nothing new was written."""
        try:
            new_output = self._sandbox.tail_new_output(mission_id)
        except Exception as exc:
            logger.warning("LoopStateMachine: tail_new_output failed for mission=%s: %s", mission_id, exc)
            return pass_rate_step
        if not new_output:
            return pass_rate_step

        await self._mirror_sandbox_log_lines(mission_id, new_output)

        # Persist mid-run adapter tip for same-stage relaunch (separate from
        # metric-beat last_checkpoint_path chaining).
        if plan is not None and update_plan_resume_cursor_from_text(plan, new_output):
            try:
                await self._save_plan(mission_id, plan)
            except Exception as exc:
                logger.warning(
                    "LoopStateMachine: failed to persist resume cursor mission=%s: %s",
                    mission_id, exc,
                )

        # For distill and star, "Pass rate:" is the held-out/validation split rate, not the
        # full-suite goal metric evaluated by bare_eval.py. Emitting it as "pass_rate"
        # would put a smaller-population sample series on the same HUD axis as the
        # full-suite target and best. Name it for what it is.
        _live_name = "pass_rate_static_live" if task_type in ("distill", "rft", "opd", "star") else "pass_rate"
        for match in _PASS_RATE_RE.finditer(new_output):
            pct = float(match.group(1))
            await emit_metric(mission_id, _live_name, pct / 100.0, step=pass_rate_step, iteration=current_iteration)
            # Track the best live-tailed reading in memory only (NOT written to
            # Mission.best_metric_value/current_metric_value here) — Metric Gap
            # must only update once per completed iteration, exactly like RL's
            # food_eaten, which never updates mid-training. This value is used
            # purely as a fallback in run()'s evaluate step, for the case where
            # the official post-training _run_bare_eval check fails/crashes
            # despite training having produced real, already-observed progress.
            # dpo/grpo ONLY — distill deliberately does not use this fallback,
            # because for distill this value is the static rate and the goal is
            # blended. It is still tracked here so the two task types share one
            # tail path; distill's evaluate step discards it.
            if not hasattr(self, "_live_pass_rate_best"):
                self._live_pass_rate_best: dict = {}
            prev_best = self._live_pass_rate_best.get(mission_id)
            if prev_best is None or pct / 100.0 > prev_best:
                self._live_pass_rate_best[mission_id] = pct / 100.0
            pass_rate_step += 1

        # Continuous reward tasks (e.g. generic GRPO / Query Understanding) print
        # ``Mean reward: 0.423`` or ``Pass rate: 0.0% (0/48) [QU mean_reward=0.423]``.
        # Emit a first-class ``mean_reward`` series so charts and goal evals track
        # continuous progress even when binary pass_rate is flat.
        for match in _MEAN_REWARD_RE.finditer(new_output):
            mr_val = _extract_mean_reward(match)
            if not hasattr(self, "_live_mean_reward_step"):
                self._live_mean_reward_step: dict = {}
            mr_step = self._live_mean_reward_step.get(mission_id, 1)
            await emit_metric(
                mission_id, "mean_reward", mr_val,
                step=mr_step, iteration=current_iteration,
            )
            self._live_mean_reward_step[mission_id] = mr_step + 1
            if not hasattr(self, "_live_mean_reward_best"):
                self._live_mean_reward_best: dict = {}
            prev_mr = self._live_mean_reward_best.get(mission_id)
            if prev_mr is None or mr_val > prev_mr:
                self._live_mean_reward_best[mission_id] = mr_val

        active_t = (plan.get("active_task_type") if task_type == "post-training" and plan else task_type) or task_type
        if active_t == "embed":
            for match in _TRIPLET_ACC_RE.finditer(new_output):
                acc = float(match.group(1))
                await emit_metric(mission_id, "triplet_acc", acc, step=1, iteration=current_iteration)
        elif active_t == "rerank":
            for match in _RERANK_ACC_RE.finditer(new_output):
                acc = float(match.group(1))
                await emit_metric(mission_id, "rerank_acc", acc, step=1, iteration=current_iteration)
        elif active_t == "hstu":
            for match in _HR_AT_10_RE.finditer(new_output):
                await emit_metric(
                    mission_id, "hr_at_10", float(match.group(1)),
                    step=1, iteration=current_iteration,
                )
            for match in _NDCG_AT_10_RE.finditer(new_output):
                await emit_metric(
                    mission_id, "ndcg_at_10", float(match.group(1)),
                    step=1, iteration=current_iteration,
                )
        elif active_t == "lstm":
            for match in _MAE_RE.finditer(new_output):
                await emit_metric(
                    mission_id, "mae", float(match.group(1)),
                    step=1, iteration=current_iteration,
                )
            for match in _MAE_RATIO_RE.finditer(new_output):
                await emit_metric(
                    mission_id, "mae_ratio", float(match.group(1)),
                    step=1, iteration=current_iteration,
                )
        elif active_t == "rlcd":
            # Goal series is trainer Brier. Pass rate stays a diagnostic emit above.
            for match in _BRIER_RE.finditer(new_output):
                await emit_metric(
                    mission_id, "brier", float(match.group(1)),
                    step=pass_rate_step, iteration=current_iteration,
                )
            for match in _ECE_RE.finditer(new_output):
                await emit_metric(
                    mission_id, "ece", float(match.group(1)),
                    step=pass_rate_step, iteration=current_iteration,
                )
            for match in _NLL_RE.finditer(new_output):
                await emit_metric(
                    mission_id, "nll", float(match.group(1)),
                    step=pass_rate_step, iteration=current_iteration,
                )
            loss_re = _GRPO_LOSS_RE
            for match in loss_re.finditer(new_output):
                step_num = int(match.group(1))
                loss_val = float(match.group(2))
                await emit_metric(mission_id, "loss", loss_val, step=step_num, iteration=current_iteration)
        elif active_t == "rpt":
            for match in _REWARD_RATE_RE.finditer(new_output):
                rate = float(match.group(1)) / 100.0
                await emit_metric(
                    mission_id, "reward_rate", rate,
                    step=pass_rate_step, iteration=current_iteration,
                )
                if not hasattr(self, "_live_reward_rate_best"):
                    self._live_reward_rate_best: dict = {}
                prev_best = self._live_reward_rate_best.get(mission_id)
                if prev_best is None or rate > prev_best:
                    self._live_reward_rate_best[mission_id] = rate
                pass_rate_step += 1
        elif active_t in ("sft", "cpt"):
            clean_output = _ANSI_ESCAPE_RE.sub("", new_output)
            for match in _MLX_TRAIN_LOSS_RE.finditer(clean_output):
                step_num, loss_val = _extract_mlx_step_loss(match)
                await emit_metric(mission_id, "train_loss", loss_val, step=step_num, iteration=current_iteration)
                await emit_metric(mission_id, "loss", loss_val, step=step_num, iteration=current_iteration)
            for match in _MLX_VAL_LOSS_RE.finditer(clean_output):
                step_num, val_loss = _extract_mlx_step_loss(match)
                await emit_metric(mission_id, "eval_loss", val_loss, step=step_num, iteration=current_iteration)
        else:
            loss_re = {
                "grpo": _GRPO_LOSS_RE,
                # agent_grpo_train.py uses the same "Step N/M | loss=…" contract.
                "agrpo": _GRPO_LOSS_RE,
                "distill": _DISTILL_LOSS_RE,
                # rft_train.py's SFT half reuses distill_train.py's step-logging
                # format, so the same regex applies.
                "rft": _DISTILL_LOSS_RE,
                # opd_train.py uses the same Step N/M loss=… contract.
                "opd": _DISTILL_LOSS_RE,
                # rlcd_train.py prints "Step N/M | loss=<brier>" — same shape as GRPO.
                "rlcd": _GRPO_LOSS_RE,
                # dpo_train.py per-step lines match distill; epoch avg_loss below.
                "dpo": _DISTILL_LOSS_RE,
            }.get(active_t, _DPO_LOSS_RE)
            for match in loss_re.finditer(new_output):
                step_num = int(match.group(1))
                loss_val = float(match.group(2))
                await emit_metric(mission_id, "loss", loss_val, step=step_num, iteration=current_iteration)
            # DPO epoch ``avg_loss`` used to be emitted as ``loss`` with
            # step=epoch (1, 2, …), which overwrote per-step loss at the same
            # x and looked like a duplicate. Per-step lines are the chart
            # signal; keep epoch avg as a distinct series for diagnostics.
            if active_t == "dpo":
                for match in _DPO_LOSS_RE.finditer(new_output):
                    step_num = int(match.group(1))
                    loss_val = float(match.group(2))
                    await emit_metric(
                        mission_id, "avg_loss", loss_val, step=step_num, iteration=current_iteration,
                    )

        return pass_rate_step

    async def _mirror_sandbox_log_lines(
        self,
        mission_id: str,
        text: str,
        *,
        skip_counts: Optional[Counter] = None,
    ) -> None:
        """Emit filtered sandbox.log lines as ``type=log`` (Event Stream narrative)."""
        skip = skip_counts if skip_counts is not None else Counter()
        for line in filter_sandbox_log_lines(text):
            if skip[line] > 0:
                skip[line] -= 1
                continue
            await emit_log(mission_id, line, source="sandbox")

    def _sandbox_log_lines_already_emitted(self, mission_id: str) -> Counter:
        """Multiset of ``type=log`` names already in telemetry.jsonl (catch-up dedupe)."""
        path = os.path.join(settings.data_path, "missions", mission_id, "telemetry.jsonl")
        counts: Counter = Counter()
        if not os.path.isfile(path):
            return counts
        try:
            with open(path, "r", errors="replace") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        ev = json.loads(line)
                    except Exception:
                        continue
                    if ev.get("type") == "log" and ev.get("name"):
                        counts[ev["name"]] += 1
        except OSError:
            pass
        return counts

    async def _catch_up_sandbox_log_stream(self, mission_id: str) -> None:
        """After reattach, mirror sandbox.log lines the live tail offset skipped.

        Metrics stay on ``tail_new_output`` (offset at EOF). Narrative catch-up
        re-reads the full remote log and emits unread ``type=log`` rows.
        """
        full = None
        try:
            full = self._sandbox.read_full_log(mission_id)
        except Exception as exc:
            logger.warning(
                "LoopStateMachine: sandbox log catch-up read_full_log failed mission=%s: %s",
                mission_id, exc,
            )
            return
        if not full:
            return
        skip = self._sandbox_log_lines_already_emitted(mission_id)
        await self._mirror_sandbox_log_lines(mission_id, full, skip_counts=skip)

    # ── Crystallization ────────────────────────────────────────────────────────

    # Task types whose training dispatch is hardcoded to a canonical recipe
    # (_ENV_RECIPE in code_generator.py) and ignores the crystallized YAML
    # entirely. Crystallizing these only produces orphaned library entries —
    # see the dpo_dpo_v1/v2 incidents (commit 9ac6cb2).
    _NO_CRYSTALLIZE_TASK_TYPES = frozenset({"dpo", "grpo", "agrpo", "distill", "rft", "opd", "rlcd", "prompt", "sft", "post-training", "star", "rpt", "cpt", "embed", "rerank", "hstu", "lstm"})

    async def _crystallize(self, mission_id: str, plan: dict, score: Optional[float]) -> None:
        """Distil a completed mission into a reusable recipe (non-blocking on failure)."""
        if not getattr(settings, "auto_crystallize", False):
            logger.info(
                "LoopStateMachine: skipping auto-crystallization for mission=%s — auto_crystallize is disabled",
                mission_id,
            )
            return
        task_type = (plan or {}).get("task_type", "").lower()
        if task_type in self._NO_CRYSTALLIZE_TASK_TYPES:
            logger.info(
                "LoopStateMachine: skipping crystallization for mission=%s — task_type=%s "
                "dispatches from a fixed recipe and would only orphan a library entry",
                mission_id, task_type,
            )
            return
        try:
            from backend.services.crystallizer import crystallize
            record = await crystallize(mission_id, plan=plan, score=score)
            if record:
                logger.info("LoopStateMachine: crystallized recipe '%s' for mission=%s", record.name, mission_id)
        except Exception as exc:
            logger.warning("LoopStateMachine: crystallization failed for mission=%s: %s", mission_id, exc)

    # ── Approval gate ──────────────────────────────────────────────────────────

    async def _request_approval(
        self, mission_id: str, gate_type: GateType, payload: dict,
        allow_inline_auto_approve: bool = True,
    ) -> tuple[bool, Optional[bool]]:
        """
        Create an approval gate record and poll until approved/rejected.
        In full_autonomy mode this is never called at all (no gate exists).

        allow_inline_auto_approve distinguishes supervised from guided mode
        (both create a gate, unlike full_autonomy): supervised (True) lets
        the classifier auto-approve inline immediately, same as before;
        guided (False) skips that and always waits for an explicit decision
        — a human resolving it in the UI, or a human deliberately clicking
        the frontend's own auto-approve button (POST .../auto-approve),
        which is a real decision, not a silent backend shortcut.

        Returns (approved, is_auto) — is_auto is True/False when approved
        (whether the classifier resolved it inline vs a human clicked it),
        None when rejected. Callers format their own display string from
        this flag; this method doesn't own presentation text.
        """
        async with AsyncSessionLocal() as session:
            gate = ApprovalGate(
                mission_id=mission_id,
                gate_type=gate_type.value,
                payload=payload,
                status=ApprovalStatus.PENDING.value,
            )
            session.add(gate)
            await session.commit()
            gate_id = gate.id

        logger.info("LoopStateMachine: waiting for %s approval (gate=%s)", gate_type.value, gate_id)

        # Immediately attempt auto-approve so missions aren't blocked overnight
        # when no browser is open to trigger the frontend-driven auto-approve endpoint.
        # Guided mode deliberately opts out of this — every gate must get an
        # explicit decision, not a silent classifier shortcut.
        if gate_type == GateType.EXECUTE_CODE and allow_inline_auto_approve:
            try:
                from backend.services.auto_approver import try_auto_approve
                code_provider = self._model_manager._providers.get("code")
                result = await try_auto_approve(gate_id, code_provider)
                if result.action == "approved":
                    return True, True
            except Exception as exc:
                logger.warning("LoopStateMachine: inline auto-approve failed for gate=%s: %s", gate_id, exc)

        # Poll for user decision (fallback when auto-approve is blocked or skipped)
        while True:
            await asyncio.sleep(5)
            async with AsyncSessionLocal() as session:
                gate = await session.get(ApprovalGate, gate_id)
                if gate and gate.status == ApprovalStatus.APPROVED.value:
                    is_auto = (gate.reviewer_note or "").startswith("[auto-approved]")
                    return True, is_auto
                if gate and gate.status == ApprovalStatus.REJECTED.value:
                    return False, None
