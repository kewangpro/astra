"""
PivotEngine — Step 3.3 strategic pivot logic.

Detects plateaus and proposes hyperparameter adjustments via the Lead Agent.
"""
from __future__ import annotations

from typing import Optional

from backend.logging_config import get_logger

logger = get_logger(__name__)

PLATEAU_WINDOW = 3          # iterations with no improvement → plateau
# Don't pivot when the window's best is within this fraction of the all-time peak.
# A brief dip (e.g. iter scores 151→127→126 while peak=164) should self-correct.
PIVOT_COMPETITIVE_THRESHOLD = 0.85
# Real incident: a DPO mission's pass_rate oscillated between ~62% and ~80% of its
# all-time peak for 47+ consecutive iterations (a full week) without ever dropping
# below the competitive-dip threshold OR beating the peak — the guard above has no
# built-in expiry, so it suppressed every single plateau check indefinitely, freezing
# escalation at pivot_count=15 with no path forward. Once the mission has gone this
# many iterations since its last new best while still "competitively" dipping, force
# a pivot anyway — a metric that can't beat its peak for this long isn't noise.
MAX_DIP_SUPPRESSION_ITERS = 10
# A pivot resets the escalation counter only when the best metric improves by
# this much relative to its value at the last pivot. Raised to 5% so small
# oscillations in the running average don't keep resetting escalation back to 0.
ESCALATION_RESET_THRESHOLD = 0.05

# Escalation: how many consecutive failed pivots before stepping up aggressiveness
ESCALATION_ARCH   = 2   # pivot count → suggest architecture change
ESCALATION_ALGO   = 4   # pivot count → allow algorithm switch
ESCALATION_REWARD = 6   # pivot count → allow reward shaping changes
# Real incident: escalation_level() previously capped at 3 forever — pivot 6
# and pivot 111 were treated identically, with no mechanism to recognize a
# deep plateau (far past ESCALATION_REWARD) and force something categorically
# different. Once every level is already "allowed," the system just kept
# sampling similar variations indefinitely, relying entirely on the LLM's own
# initiative to produce real novelty — which converged on cycling the same 3
# architectures without ever exhausting the search space. Level 4 explicitly
# tells the LLM every architecture already tried this mission (not just the
# 5-item oscillation window) and demands something structurally different.
ESCALATION_FORCE_NOVEL = 15  # pivot count → force a never-tried architecture

# Convergence: once escalation is already maxed (pivot_count past
# ESCALATION_FORCE_NOVEL) AND the all-time best has not improved for this many
# recorded goal-metric iterations, the loop treats the mission as converged
# below target and stops — every pivot lever is exhausted and continuing just
# burns compute. Real incident: DPO mission ce2828f4 ran 600+ iterations / 20
# days stuck at best=0.833 vs target=0.85; the dpo/grpo pivot safelist
# (temp/k_collect/num_generations only) can't change training dynamics, so all
# 80 escalations were structural no-ops with no terminal state to catch it.
STALL_ITERS_WITHOUT_BEST = 30
# Algorithm-locked missions (goal names PPO/DQN/…) cannot switch trainers and
# no longer force novel net_arch (warm-start death spiral, 22e4753e). Once
# escalation has reached reward-shaping level, stall after fewer flat goal
# evals instead of climbing to FORCE_NOVEL + STALL_ITERS_WITHOUT_BEST.
LOCKED_STALL_ITERS_WITHOUT_BEST = 10
# Real incident: mission d2c7429c (tabular iris) ran 903 iterations overnight
# with score=None because both needs_pivot() and is_converged() ignore None
# entries. Stop after this many consecutive unscored iterations.
MAX_CONSECUTIVE_UNSCORED_ITERS = 5

# After an arch/algo pivot, if the new config's best is still this much below
# the pre-pivot best after PLATEAU_WINDOW iters, revert to the old checkpoint.
PIVOT_REGRESSION_THRESHOLD = 0.20


class PivotEngine:
    """
    Tracks metric history and decides when a strategic pivot is needed.
    """

    def __init__(self, target_metric: dict) -> None:
        self.target_metric = target_metric
        self._metric_name = next(iter(target_metric), "")
        self._target_value = target_metric.get(self._metric_name, 0)
        from backend.services.manifest_generator import metric_is_lower_better

        self._is_loss = bool(self._metric_name and metric_is_lower_better(self._metric_name))
        self._history: list[dict] = []   # [{iteration, metric_name, value}]
        self._pivot_count: int = 0       # consecutive pivots without breakthrough
        self._best_at_last_pivot: Optional[float] = None
        # Post-pivot regression tracking (arch/algo pivots only)
        self._pivot_applied: bool = False
        self._pre_pivot_best: Optional[float] = None
        self._post_pivot_best: Optional[float] = None
        self._iters_since_pivot: int = 0
        self._best_policy_kwargs: Optional[dict] = None
        # Metrics before this iteration belong to a previous trainer. Arch
        # regression / checkpoint restore must not use the old algorithm's peak
        # (live: PPO vs DQN 53.5 → revert to iter 11 forever).
        self._search_origin_iteration: Optional[int] = None

    def record(self, iteration: int, metrics: dict, policy_kwargs: Optional[dict] = None) -> None:
        self._history.append({"iteration": iteration, **metrics})
        v = self._resolve_metric(self._metric_name, metrics)
        current_best = self.best_metric_value()
        is_better = False
        if v is not None:
            is_better = (current_best is None) or ((v <= current_best) if self._is_loss else (v >= current_best))
        if v is not None and is_better:
            if policy_kwargs is not None:
                # Explicit arch at new best — always record it.
                self._best_policy_kwargs = policy_kwargs
            elif self._best_policy_kwargs is None:
                # First best ever seen with no explicit arch: record {} as "default MLP" sentinel
                # so the pivot prompt can tell the LLM to stick with the default rather than
                # cycling through arbitrary net_arch values.
                self._best_policy_kwargs = {}
            # else: keep existing explicit arch — don't overwrite it with {} just because
            # a higher-scoring iter happened to have no policy_kwargs.
        if self._pivot_applied and v is not None:
            self._iters_since_pivot += 1
            if self._post_pivot_best is None:
                self._post_pivot_best = v
            else:
                is_post_better = (v < self._post_pivot_best) if self._is_loss else (v > self._post_pivot_best)
                if is_post_better:
                    self._post_pivot_best = v

    def record_pivot(self) -> None:
        """Call each time a pivot is applied to track escalation."""
        current_best = self.best_metric_value()
        if (
            self._best_at_last_pivot is not None
            and current_best is not None
            and self._best_at_last_pivot > 0
            and (
                ((self._best_at_last_pivot - current_best) / self._best_at_last_pivot < ESCALATION_RESET_THRESHOLD)
                if self._is_loss else
                ((current_best - self._best_at_last_pivot) / self._best_at_last_pivot < ESCALATION_RESET_THRESHOLD)
            )
        ):
            self._pivot_count += 1
        else:
            self._pivot_count = 0
        self._best_at_last_pivot = current_best

    @property
    def pivot_count(self) -> int:
        return self._pivot_count

    def restore_pivot_count(self, count: int) -> None:
        """Seed pivot_count from persisted state after a server restart."""
        self._pivot_count = count

    def restore_best_at_last_pivot(self, value: float) -> None:
        """Seed _best_at_last_pivot so record_pivot() doesn't reset escalation on restart."""
        self._best_at_last_pivot = value

    def restore_history(self, entries: list[dict]) -> None:
        """Replay per-iteration goal metric entries so needs_pivot() has full context on restart.

        Each entry must be {iteration: int, <metric_name>: float}.
        Entries are appended in iteration order; duplicates (from the startup seed) are skipped.
        """
        existing_iters = {h.get("iteration") for h in self._history}
        for entry in entries:
            if entry.get("iteration") not in existing_iters:
                self._history.append(entry)
                existing_iters.add(entry.get("iteration"))

    def begin_algorithm_search(self) -> None:
        """Start a new trainer's search: ignore prior-algo scores for revert.

        Real incident: 8bb85cc5 switched DQN→PPO then `should_revert_pivot`
        compared PPO evals to the DQN all-time best and restored
        `checkpoint_iter_11` on every plateau window.
        """
        last = -1
        for h in self._history:
            it = h.get("iteration")
            if isinstance(it, int) and it > last:
                last = it
        self._search_origin_iteration = last + 1
        self._pivot_applied = False
        self._pre_pivot_best = None
        self._post_pivot_best = None
        self._iters_since_pivot = 0
        logger.info(
            "PivotEngine: algorithm search origin=%s (prior-algo metrics ignored for revert)",
            self._search_origin_iteration,
        )

    def restore_search_origin(self, origin: Optional[int]) -> None:
        """Seed search origin from the persisted plan after a restart."""
        self._search_origin_iteration = origin

    def search_origin_iteration(self) -> Optional[int]:
        return self._search_origin_iteration

    def search_best_value(self) -> Optional[float]:
        entry = self._search_best_entry()
        return entry[1] if entry else None

    def search_best_iteration(self) -> Optional[int]:
        """Iteration of the current-trainer best, else all-time best.

        Used to pick which `checkpoint_iter_*` to restore on an arch revert.
        """
        entry = self._search_best_entry()
        if entry is None:
            return self.best_metric_iteration()
        iteration = entry[0]
        return None if iteration == -1 else iteration

    def record_arch_pivot_baseline(self) -> None:
        """Arm regression detection against this trainer's best, not all-time."""
        self._pre_pivot_best = self.search_best_value()
        self._post_pivot_best = None
        self._iters_since_pivot = 0
        self._pivot_applied = True

    def restore_arch_pivot_baseline(
        self,
        pre_pivot_best: float,
        *,
        iters_since: int = 0,
        post_best: Optional[float] = None,
    ) -> None:
        """Re-arm regression detector after a restart using persisted pre-pivot state.

        Do not zero `_iters_since_pivot`: a restart mid-window used to miss
        `should_revert_pivot()` (live: 601c2404, [128] evals 14–16 after uvicorn
        restart, detector re-armed at 0).
        """
        self._pre_pivot_best = pre_pivot_best
        self._post_pivot_best = post_best
        try:
            self._iters_since_pivot = max(0, int(iters_since))
        except (TypeError, ValueError):
            self._iters_since_pivot = 0
        self._pivot_applied = True
        logger.info(
            "PivotEngine: arch pivot armed — pre_pivot_best=%.3f iters_since=%d post_best=%s",
            self._pre_pivot_best if self._pre_pivot_best is not None else float("nan"),
            self._iters_since_pivot,
            f"{self._post_pivot_best:.3f}" if self._post_pivot_best is not None else "None",
        )

    def recount_post_pivot(self, origin_iteration: int) -> None:
        """Set iters/post-best from history after the eval that armed the detector."""
        if not self._pivot_applied:
            return
        try:
            origin = int(origin_iteration)
        except (TypeError, ValueError):
            return
        n = 0
        post: Optional[float] = None
        for h in self._history:
            it = h.get("iteration")
            if not isinstance(it, int) or it <= origin:
                continue
            v = self._resolve_metric(self._metric_name, h)
            if v is None:
                continue
            n += 1
            if post is None:
                post = v
            else:
                better = (v < post) if self._is_loss else (v > post)
                if better:
                    post = v
        self._iters_since_pivot = n
        self._post_pivot_best = post

    def should_revert_pivot(self) -> bool:
        """True if the new config is still materially worse after PLATEAU_WINDOW iters.

        Clears the regression window if the new config is performing adequately so that
        future arch changes can be tracked independently.
        """
        if not self._pivot_applied:
            return False
        if self._iters_since_pivot < PLATEAU_WINDOW:
            return False
        pre = self._pre_pivot_best
        post = self._post_pivot_best
        if pre is None or pre <= 0 or post is None:
            # Not enough info — don't revert, just clear tracking
            self._pivot_applied = False
            return False
        regression = (pre - post) / pre
        if regression > PIVOT_REGRESSION_THRESHOLD:
            logger.info(
                "PivotEngine: post-pivot regression detected — pre=%.3f post=%.3f regression=%.1f%% > threshold=%.0f%%",
                pre, post, regression * 100, PIVOT_REGRESSION_THRESHOLD * 100,
            )
            return True
        # New config recovered — clear tracking without reverting
        logger.info(
            "PivotEngine: post-pivot recovery confirmed — pre=%.3f post=%.3f regression=%.1f%%",
            pre, post, regression * 100,
        )
        self._pivot_applied = False
        self._pre_pivot_best = None
        self._post_pivot_best = None
        self._iters_since_pivot = 0
        return False

    def revert_escalation(self) -> None:
        """Clear regression tracking after reverting a bad architecture.

        A reverted pivot is a failed search attempt, so it must still count
        toward escalation and eventual convergence. Decrementing here trapped
        missions in an endless arch-pivot/revert cycle: each failed pivot added
        one and its revert immediately removed one, making the
        ESCALATION_FORCE_NOVEL / convergence thresholds unreachable.
        """
        self._pivot_applied = False
        self._pre_pivot_best = None
        self._post_pivot_best = None
        self._iters_since_pivot = 0
        logger.info(
            "PivotEngine: regression state cleared after revert — failed pivot retained "
            "for escalation (pivot_count=%d)",
            self._pivot_count,
        )

    def escalation_level(self) -> int:
        """0=tweak HPs, 1=change arch, 2=allow algorithm switch, 3=reshape rewards,
        4=deep plateau — force a never-before-tried architecture."""
        if self._pivot_count >= ESCALATION_FORCE_NOVEL:
            return 4
        if self._pivot_count >= ESCALATION_REWARD:
            return 3
        if self._pivot_count >= ESCALATION_ALGO:
            return 2
        if self._pivot_count >= ESCALATION_ARCH:
            return 1
        return 0

    def iters_since_best(self) -> int:
        """Count of distinct recorded goal-metric iterations after the one that
        set the all-time best. 0 if the best is the most recent (or the seed).
        Iterations that produced no goal metric are not in _history and so don't
        count — this measures real evaluated progress, not wall-clock loops."""
        best_iter = self.best_metric_iteration()
        if best_iter is None:
            return 0
        later = {
            h.get("iteration")
            for h in self._history
            if isinstance(h.get("iteration"), int)
            and h.get("iteration") > best_iter
            and self._resolve_metric(self._metric_name, h) is not None
        }
        return len(later)

    def consecutive_unscored_iters(self) -> int:
        """Count trailing distinct iterations where the target metric was missing (None)."""
        if not self._metric_name:
            return 0
        seen: set[int] = set()
        for entry in reversed(self._history):
            if self._resolve_metric(self._metric_name, entry) is not None:
                break
            it = entry.get("iteration")
            if it is not None:
                seen.add(it)
        return len(seen)

    def is_converged(self, algorithm_locked: bool = False) -> bool:
        """True when the search has run out of moves.

        Default: escalation past ESCALATION_FORCE_NOVEL and no new all-time best
        for STALL_ITERS_WITHOUT_BEST recorded iterations.

        When ``algorithm_locked`` (goal names the trainer), arch/algo novelty is
        unavailable — stall once reward-shaping escalation is reached and the
        best is flat for LOCKED_STALL_ITERS_WITHOUT_BEST goal evals (22e4753e
        burned 23 pivots on cold-start net_arch under a PPO lock).
        """
        if algorithm_locked and self.escalation_level() >= 3:
            return self.iters_since_best() >= LOCKED_STALL_ITERS_WITHOUT_BEST
        if self._pivot_count < ESCALATION_FORCE_NOVEL:
            return False
        return self.iters_since_best() >= STALL_ITERS_WITHOUT_BEST

    def is_goal_met(self, metrics: dict) -> bool:
        if not self._metric_name:
            return False
        value = self._resolve_metric(self._metric_name, metrics)
        if value is None:
            return False
        return value <= self._target_value if self._is_loss else value >= self._target_value

    def _resolve_metric(self, name: str, metrics: dict) -> Optional[float]:
        """Look up metric by name with fallback to suffix-match (e.g. 'accuracy' matches 'validation_accuracy')."""
        if name in metrics:
            return metrics[name]
        for key, val in metrics.items():
            if key.endswith(f"_{name}") or key.startswith(f"{name}_") or key == name:
                return val
        return None

    def needs_pivot(self) -> bool:
        """Return True only if the metric has not improved at all over the last PLATEAU_WINDOW iterations."""
        values = [
            self._resolve_metric(self._metric_name, h)
            for h in self._history[-PLATEAU_WINDOW:]
            if self._resolve_metric(self._metric_name, h) is not None
        ]
        if len(values) < PLATEAU_WINDOW:
            return False

        if any(self.is_goal_met({self._metric_name: v}) for v in values):
            return False

        # Improvement means lower for loss, higher for non-loss
        improved = values[-1] < values[0] if self._is_loss else values[-1] > values[0]
        if improved:
            return False

        # Guard: if the window's best is a competitive dip BELOW the all-time peak,
        # this is likely temporary variance, not a real plateau. Don't pivot yet.
        # Only applies when window_best < all_time_best (i.e., we're in a dip).
        # Stuck-at-peak (window_best == all_time_best) still triggers a pivot.
        all_time_best = self.best_metric_value()
        if not self._is_loss and all_time_best is not None and all_time_best > 0:
            window_best = max(values)
            if 0 < window_best < all_time_best and window_best >= all_time_best * PIVOT_COMPETITIVE_THRESHOLD:
                best_iter = self.best_metric_iteration()
                current_iter = self._history[-1].get("iteration") if self._history else None
                iters_since_best = (
                    current_iter - best_iter
                    if best_iter is not None and current_iter is not None
                    else 0
                )
                if iters_since_best <= MAX_DIP_SUPPRESSION_ITERS:
                    logger.info(
                        "PivotEngine: dip detected but window_best=%.4f is within %.0f%% of "
                        "all-time best=%.4f — suppressing pivot (%d/%d iters since best)",
                        window_best, PIVOT_COMPETITIVE_THRESHOLD * 100, all_time_best,
                        iters_since_best, MAX_DIP_SUPPRESSION_ITERS,
                    )
                    return False
                logger.info(
                    "PivotEngine: dip suppression cap reached (%d > %d iters since best=%.4f) — "
                    "forcing pivot despite window_best=%.4f being competitive",
                    iters_since_best, MAX_DIP_SUPPRESSION_ITERS, all_time_best, window_best,
                )
        elif self._is_loss and all_time_best is not None and all_time_best > 0:
            window_best = min(values)
            if window_best > all_time_best and window_best <= all_time_best / PIVOT_COMPETITIVE_THRESHOLD:
                best_iter = self.best_metric_iteration()
                current_iter = self._history[-1].get("iteration") if self._history else None
                iters_since_best = (
                    current_iter - best_iter
                    if best_iter is not None and current_iter is not None
                    else 0
                )
                if iters_since_best <= MAX_DIP_SUPPRESSION_ITERS:
                    return False

        logger.info(
            "PivotEngine: plateau detected over %d iterations "
            "(latest=%.4f %s earliest=%.4f, no improvement)",
            PLATEAU_WINDOW, values[-1], ">=" if self._is_loss else "<=", values[0],
        )
        return True

    def best_metric_value(self) -> Optional[float]:
        best_entry = self._best_entry()
        return best_entry[1] if best_entry else None

    def best_metric_value_before(self, iteration: int) -> Optional[float]:
        """Best metric among history entries with iteration strictly before ``iteration``.

        Used for checkpoint chaining: mid-training live ``pass_rate`` lines for
        the *current* iteration can be replayed into history after a restart and
        must not outrank this iteration's own final score (mission ede50372:
        live peak 0.534 then final 0.521 blocked chaining to iter1/best).
        """
        best_val: Optional[float] = None
        for h in self._history:
            it = h.get("iteration")
            if not isinstance(it, int) or it >= iteration:
                continue
            if it == -1:
                # Seed / persisted best counts as a prior checkpoint score.
                pass
            v = self._resolve_metric(self._metric_name, h)
            if v is None:
                continue
            is_better = (best_val is None) or ((v < best_val) if self._is_loss else (v > best_val))
            if is_better:
                best_val = v
        return best_val

    def best_metric_iteration(self) -> Optional[int]:
        """Return the iteration index at which the best metric was recorded."""
        best_entry = self._best_entry()
        if best_entry is None:
            return None
        iteration = best_entry[0]
        return None if iteration == -1 else iteration  # -1 is the seed entry

    def best_policy_kwargs(self) -> Optional[dict]:
        """Return the policy_kwargs (net_arch etc.) that produced the best metric value."""
        return self._best_policy_kwargs

    def restore_best_policy_kwargs(self, kwargs: Optional[dict]) -> None:
        """Seed _best_policy_kwargs from persisted state after a server restart."""
        self._best_policy_kwargs = kwargs

    def _best_entry(self) -> Optional[tuple]:
        """Return (iteration, value) for the history entry with the highest metric (lowest for loss)."""
        return self._best_entry_from(None)

    def _search_best_entry(self) -> Optional[tuple]:
        return self._best_entry_from(self._search_origin_iteration)

    def _best_entry_from(self, min_iteration: Optional[int]) -> Optional[tuple]:
        """Return (iteration, value) for the best metric, optionally after a cutoff."""
        best_val: Optional[float] = None
        best_iter: Optional[int] = None
        for h in self._history:
            it = h.get("iteration")
            if min_iteration is not None and (not isinstance(it, int) or it < min_iteration):
                continue
            v = self._resolve_metric(self._metric_name, h)
            if v is not None:
                is_better = (best_val is None) or ((v < best_val) if self._is_loss else (v > best_val))
                if is_better:
                    best_val = v
                    best_iter = it
        return (best_iter, best_val) if best_val is not None else None

    def history_snapshot(self) -> list[dict]:
        return list(self._history)
