from __future__ import annotations

import pytest

from backend.loop.pivots import (
    PivotEngine,
    ESCALATION_FORCE_NOVEL,
    ESCALATION_REWARD,
    LOCKED_STALL_ITERS_WITHOUT_BEST,
    STALL_ITERS_WITHOUT_BEST,
)


TARGET = {"mean_reward": 100.0}


def _engine():
    return PivotEngine(TARGET)


def test_goal_not_met_below_threshold():
    e = _engine()
    assert not e.is_goal_met({"mean_reward": 99.9})


def test_goal_met_at_threshold():
    e = _engine()
    assert e.is_goal_met({"mean_reward": 100.0})


def test_goal_met_above_threshold():
    e = _engine()
    assert e.is_goal_met({"mean_reward": 250.0})


def test_no_pivot_before_window():
    e = _engine()
    e.record(0, {"mean_reward": 10.0})
    e.record(1, {"mean_reward": 10.0})
    assert not e.needs_pivot()  # only 2 points, window=3


def test_pivot_triggered_on_plateau():
    e = _engine()
    for i in range(3):
        e.record(i, {"mean_reward": 10.0})
    assert e.needs_pivot()


def test_no_pivot_when_improving():
    e = _engine()
    e.record(0, {"mean_reward": 10.0})
    e.record(1, {"mean_reward": 15.0})
    e.record(2, {"mean_reward": 20.0})
    assert not e.needs_pivot()


def test_competitive_dip_suppresses_pivot_within_cap():
    e = _engine()
    e.record(0, {"mean_reward": 100.0})
    # window_best=90 is within 85% of the all-time peak (100) — a plausible
    # temporary dip, not a real plateau. Only 1 iteration since the peak.
    e.record(1, {"mean_reward": 90.0})
    e.record(2, {"mean_reward": 88.0})
    e.record(3, {"mean_reward": 90.0})
    assert not e.needs_pivot()


def test_competitive_dip_forces_pivot_after_suppression_cap():
    """Real incident: a DPO mission oscillated within the competitive band for 47+
    iterations straight with no new best, freezing escalation with no way out —
    the guard had no expiry. Once iters-since-best exceeds the cap, pivot anyway."""
    e = _engine()
    e.record(0, {"mean_reward": 100.0})
    # Oscillate within the competitive band (85-90% of peak) well past the cap
    # without ever setting a new best or dropping out of the competitive band.
    for i in range(1, 13):
        e.record(i, {"mean_reward": 88.0})
    assert e.needs_pivot()


def test_best_metric_value_empty():
    e = _engine()
    assert e.best_metric_value() is None


def test_best_metric_value_tracked():
    e = _engine()
    e.record(0, {"mean_reward": 10.0})
    e.record(1, {"mean_reward": 50.0})
    e.record(2, {"mean_reward": 30.0})
    assert e.best_metric_value() == 50.0


def test_best_metric_value_before_excludes_current_iteration():
    """Live mid-training peaks for the current iter must not block chaining."""
    e = PivotEngine({"pass_rate": 0.5})
    e.restore_history([
        {"iteration": 0, "pass_rate": 0.452},
        {"iteration": 1, "pass_rate": 0.534},  # live peak after restart replay
    ])
    assert e.best_metric_value() == 0.534
    assert e.best_metric_value_before(1) == 0.452
    assert e.best_metric_value_before(0) is None


def test_best_metric_iteration_returns_correct_iter():
    e = _engine()
    e.record(0, {"mean_reward": 10.0})
    e.record(3, {"mean_reward": 50.0})
    e.record(5, {"mean_reward": 30.0})
    assert e.best_metric_iteration() == 3


def test_best_metric_iteration_seed_entry_returns_none():
    e = _engine()
    # Seed entry uses iteration=-1; best_metric_iteration should hide that
    e.record(-1, {"mean_reward": 52.0})
    assert e.best_metric_iteration() is None


def test_best_metric_iteration_seed_beaten_by_real_iter():
    e = _engine()
    e.record(-1, {"mean_reward": 52.0})
    e.record(7, {"mean_reward": 60.0})
    assert e.best_metric_iteration() == 7
    assert e.best_metric_value() == 60.0


def test_best_metric_iteration_empty():
    e = _engine()
    assert e.best_metric_iteration() is None


def test_history_snapshot_is_copy():
    e = _engine()
    e.record(0, {"mean_reward": 5.0})
    snap = e.history_snapshot()
    snap.append({"iteration": 999, "mean_reward": 999})
    assert len(e.history_snapshot()) == 1


# ── escalation persistence (pivot_count / restore_pivot_count) ────────────────

def test_pivot_count_starts_at_zero():
    e = _engine()
    assert e.pivot_count == 0


def test_restore_pivot_count_seeds_level():
    e = _engine()
    e.restore_pivot_count(4)
    assert e.pivot_count == 4
    assert e.escalation_level() == 2  # ESCALATION_ALGO=4 → level 2


def test_restore_pivot_count_level_3():
    e = _engine()
    e.restore_pivot_count(6)
    assert e.escalation_level() == 3  # ESCALATION_REWARD=6 → level 3


def test_record_pivot_increments_when_no_improvement():
    e = _engine()
    e.record(0, {"mean_reward": 50.0})
    e.record_pivot()  # _best_at_last_pivot = None → reset to 0
    assert e.pivot_count == 0
    e.record(1, {"mean_reward": 51.0})  # +2% improvement — below 5% threshold
    e.record_pivot()
    assert e.pivot_count == 1  # incremented: <5% gain doesn't reset


def test_record_pivot_resets_on_large_improvement():
    e = _engine()
    e.record(0, {"mean_reward": 50.0})
    e.record_pivot()  # sets _best_at_last_pivot = 50.0, count = 0
    e.restore_pivot_count(3)  # simulate accumulated count
    e.record(1, {"mean_reward": 58.0})  # +16% improvement — above 5% threshold
    e.record_pivot()
    assert e.pivot_count == 0  # reset: ≥5% gain


def test_record_pivot_increments_on_small_improvement():
    """2% improvement (below 5% ESCALATION_RESET_THRESHOLD) must NOT reset escalation."""
    e = _engine()
    e.record(0, {"mean_reward": 50.0})
    e.record_pivot()  # _best_at_last_pivot = 50.0, count stays 0
    e.restore_pivot_count(3)
    e.record(1, {"mean_reward": 51.0})  # +2%
    e.record_pivot()
    assert e.pivot_count == 4  # incremented, not reset


def test_escalation_level_zero_below_arch_threshold():
    e = _engine()
    e.restore_pivot_count(1)
    assert e.escalation_level() == 0


def test_escalation_level_one_at_arch_threshold():
    e = _engine()
    e.restore_pivot_count(2)  # ESCALATION_ARCH=2
    assert e.escalation_level() == 1


def test_escalation_level_two_at_algo_threshold():
    e = _engine()
    e.restore_pivot_count(4)  # ESCALATION_ALGO=4
    assert e.escalation_level() == 2


def test_escalation_level_three_at_reward_threshold():
    e = _engine()
    e.restore_pivot_count(6)  # ESCALATION_REWARD=6
    assert e.escalation_level() == 3


def test_escalation_level_caps_at_four():
    """Real incident: escalation previously capped at 3 forever — pivot 6 and
    pivot 111 were treated identically, with no mechanism to force genuine
    novelty on a deep plateau. Level 4 (ESCALATION_FORCE_NOVEL) is now the
    true ceiling."""
    e = _engine()
    e.restore_pivot_count(999)
    assert e.escalation_level() == 4


def test_escalation_level_four_at_force_novel_threshold():
    from backend.loop.pivots import ESCALATION_FORCE_NOVEL
    e = _engine()
    e.restore_pivot_count(ESCALATION_FORCE_NOVEL)
    assert e.escalation_level() == 4


def test_escalation_level_three_just_below_force_novel_threshold():
    from backend.loop.pivots import ESCALATION_FORCE_NOVEL
    e = _engine()
    e.restore_pivot_count(ESCALATION_FORCE_NOVEL - 1)
    assert e.escalation_level() == 3


# ── restore_best_at_last_pivot ─────────────────────────────────────────────────

def test_restore_best_at_last_pivot_prevents_escalation_reset():
    """After restart, restore_best_at_last_pivot prevents record_pivot from
    resetting pivot_count to 0 when no improvement has occurred."""
    e = _engine()
    e.restore_pivot_count(3)
    e.restore_best_at_last_pivot(5.0)
    e.record(0, {"mean_reward": 5.0})  # same best — no improvement
    e.record_pivot()
    # No improvement over threshold → pivot_count should increment, not reset
    assert e.pivot_count == 4


def test_restore_best_at_last_pivot_none_resets_count():
    """Without restore_best_at_last_pivot, record_pivot resets count (old bug)."""
    e = _engine()
    e.restore_pivot_count(3)
    # _best_at_last_pivot is None → record_pivot hits else branch → reset
    e.record(0, {"mean_reward": 5.0})
    e.record_pivot()
    assert e.pivot_count == 0


# ── restore_history ────────────────────────────────────────────────────────────

def test_restore_history_enables_immediate_plateau_detection():
    """After replaying 3 identical goal metric entries, needs_pivot fires immediately."""
    e = _engine()
    e.restore_history([
        {"iteration": 0, "mean_reward": 10.0},
        {"iteration": 1, "mean_reward": 10.0},
        {"iteration": 2, "mean_reward": 10.0},
    ])
    assert e.needs_pivot()


def test_restore_history_skips_duplicates():
    """restore_history does not add entries for iterations already in _history."""
    e = _engine()
    e.record(0, {"mean_reward": 10.0})
    e.restore_history([
        {"iteration": 0, "mean_reward": 99.0},  # duplicate — should be skipped
        {"iteration": 1, "mean_reward": 10.0},
    ])
    vals = [h.get("mean_reward") for h in e.history_snapshot()]
    assert vals.count(99.0) == 0  # duplicate not inserted
    assert len(e.history_snapshot()) == 2


def test_restore_history_partial_does_not_trigger_pivot():
    """Fewer than PLATEAU_WINDOW replayed entries → needs_pivot still returns False."""
    e = _engine()
    e.restore_history([
        {"iteration": 0, "mean_reward": 10.0},
        {"iteration": 1, "mean_reward": 10.0},
    ])
    assert not e.needs_pivot()


# ── arch_changed comparison ────────────────────────────────────────────────────

def test_arch_changed_same_value_is_no_op():
    """arch_changed must be False when proposed policy_kwargs equals current plan."""
    current_policy_kwargs = {"net_arch": [256, 256]}
    proposed_policy_kwargs = {"net_arch": [256, 256]}
    arch_changed = bool(
        proposed_policy_kwargs and
        proposed_policy_kwargs != current_policy_kwargs
    )
    assert not arch_changed


def test_arch_changed_different_value_is_true():
    """arch_changed must be True when proposed policy_kwargs differs from current."""
    current_policy_kwargs = {"net_arch": [64, 64]}
    proposed_policy_kwargs = {"net_arch": [256, 256]}
    arch_changed = bool(
        proposed_policy_kwargs and
        proposed_policy_kwargs != current_policy_kwargs
    )
    assert arch_changed


def test_arch_changed_no_policy_kwargs_is_false():
    """arch_changed must be False when pivot proposes no policy_kwargs."""
    arch_changed = bool(
        None and
        None != {"net_arch": [256, 256]}
    )
    assert not arch_changed


# ── post-pivot regression detection ───────────────────────────────────────────

def _regressing_engine():
    """Engine with pre-pivot best=16, then 3 post-pivot iters at 2."""
    e = PivotEngine({"food_eaten": 20.0})
    for i in range(10):
        e.record(i, {"food_eaten": float(i + 6)})  # history up to 15
    e.record(10, {"food_eaten": 16.0})              # best = 16
    e.record_arch_pivot_baseline()                  # arm regression detector
    e.record(11, {"food_eaten": 2.0})
    e.record(12, {"food_eaten": 2.0})
    e.record(13, {"food_eaten": 2.0})               # 3 post-pivot iters at 2
    return e


def test_should_revert_pivot_detects_regression():
    e = _regressing_engine()
    assert e.should_revert_pivot()


def test_should_revert_pivot_false_before_window():
    e = PivotEngine({"food_eaten": 20.0})
    e.record(0, {"food_eaten": 16.0})
    e.record_arch_pivot_baseline()
    e.record(1, {"food_eaten": 2.0})
    e.record(2, {"food_eaten": 2.0})
    # Only 2 post-pivot iters — below PLATEAU_WINDOW=3
    assert not e.should_revert_pivot()


def test_should_revert_pivot_false_when_not_armed():
    e = PivotEngine({"food_eaten": 20.0})
    e.record(0, {"food_eaten": 16.0})
    # No record_arch_pivot_baseline call
    e.record(1, {"food_eaten": 2.0})
    e.record(2, {"food_eaten": 2.0})
    e.record(3, {"food_eaten": 2.0})
    assert not e.should_revert_pivot()


def test_should_revert_pivot_false_when_recovering():
    e = PivotEngine({"food_eaten": 20.0})
    e.record(0, {"food_eaten": 16.0})
    e.record_arch_pivot_baseline()
    # Post-pivot best recovers to 14 — only 12.5% regression, below 20% threshold
    e.record(1, {"food_eaten": 14.0})
    e.record(2, {"food_eaten": 13.0})
    e.record(3, {"food_eaten": 14.0})
    assert not e.should_revert_pivot()


def test_should_revert_pivot_clears_state_on_recovery():
    e = PivotEngine({"food_eaten": 20.0})
    e.record(0, {"food_eaten": 16.0})
    e.record_arch_pivot_baseline()
    e.record(1, {"food_eaten": 14.0})
    e.record(2, {"food_eaten": 14.0})
    e.record(3, {"food_eaten": 14.0})
    e.should_revert_pivot()  # clears _pivot_applied
    # A further call should not revert
    e.record(4, {"food_eaten": 1.0})
    e.record(5, {"food_eaten": 1.0})
    e.record(6, {"food_eaten": 1.0})
    assert not e.should_revert_pivot()


def test_revert_escalation_keeps_failed_pivot_count():
    """A rejected architecture is an exhausted search attempt, not progress.

    Real incident: Asterix mission 32a5cd58 made 120 pivots and reverted 112;
    decrementing on each revert held the persisted count at zero and made the
    convergence threshold unreachable for 200+ iterations.
    """
    e = _regressing_engine()
    e.restore_pivot_count(3)
    e.revert_escalation()
    assert e.pivot_count == 3


def test_revert_escalation_keeps_zero_at_zero():
    e = _regressing_engine()
    e.revert_escalation()
    assert e.pivot_count == 0


def test_revert_escalation_clears_regression_state():
    e = _regressing_engine()
    e.revert_escalation()
    # After revert, should_revert_pivot must be False
    e.record(14, {"food_eaten": 1.0})
    assert not e.should_revert_pivot()


def test_reverted_pivots_can_reach_convergence():
    """Repeated failed architecture trials must eventually terminate the search."""
    e = _engine()
    e.record(0, {"mean_reward": 90.0})
    e.restore_best_at_last_pivot(90.0)
    for i in range(1, STALL_ITERS_WITHOUT_BEST + 1):
        e.record(i, {"mean_reward": 50.0})
    for _ in range(ESCALATION_FORCE_NOVEL):
        e.record_pivot()
        e.revert_escalation()
    assert e.pivot_count == ESCALATION_FORCE_NOVEL
    assert e.is_converged()


def test_algo_switch_search_does_not_revert_against_old_peak():
    """DQN 53.5 then PPO 6s must not look like an arch regression."""
    e = PivotEngine({"score": 100.0})
    e.record(11, {"score": 53.5})
    e.begin_algorithm_search()
    e.record_arch_pivot_baseline()
    e.record(30, {"score": 6.0})
    e.record(31, {"score": 7.5})
    e.record(32, {"score": 13.0})
    assert e.search_best_value() == 13.0
    assert e.search_best_iteration() == 32
    assert e.best_metric_value() == 53.5
    assert not e.should_revert_pivot()


def test_restore_arch_pivot_baseline_keeps_window():
    """Restart must not zero the 3-eval revert clock (601c2404)."""
    e = PivotEngine({"score": 70.0})
    e.record(11, {"score": 43.0})
    e.record_arch_pivot_baseline()
    e.record(14, {"score": 21.0})
    e.record(15, {"score": 13.5})
    e.restore_arch_pivot_baseline(43.0, iters_since=2, post_best=21.0)
    assert e._pivot_applied is True
    assert e._iters_since_pivot == 2
    assert e._post_pivot_best == 21.0
    e.record(16, {"score": 17.0})
    assert e.should_revert_pivot()


def test_recount_post_pivot_from_origin_iteration():
    e = PivotEngine({"score": 70.0})
    e.restore_history([
        {"iteration": 11, "score": 43.0},
        {"iteration": 12, "score": 16.0},
        {"iteration": 13, "score": 3.0},
        {"iteration": 14, "score": 21.0},
    ])
    e.restore_arch_pivot_baseline(43.0)
    e.recount_post_pivot(12)  # shrink applied after iter 12
    assert e._iters_since_pivot == 2
    assert e._post_pivot_best == 21.0


def test_arch_revert_uses_search_best_not_all_time():
    e = PivotEngine({"score": 100.0})
    e.record(11, {"score": 53.5})
    e.begin_algorithm_search()
    e.record(30, {"score": 27.5})
    e.record_arch_pivot_baseline()
    e.record(31, {"score": 4.0})
    e.record(32, {"score": 5.0})
    e.record(33, {"score": 6.0})
    assert e.should_revert_pivot()
    assert e.search_best_iteration() == 30


# ── best_policy_kwargs tracking ───────────────────────────────────────────────

def test_best_policy_kwargs_none_initially():
    e = _engine()
    assert e.best_policy_kwargs() is None


def test_best_policy_kwargs_empty_dict_when_no_kwargs_passed():
    """If policy_kwargs is never provided, best_policy_kwargs is {} (default arch sentinel)."""
    e = _engine()
    e.record(0, {"mean_reward": 50.0})
    e.record(1, {"mean_reward": 80.0})
    assert e.best_policy_kwargs() == {}


def test_best_policy_kwargs_set_on_first_record():
    e = _engine()
    arch = {"net_arch": [256, 256, 128]}
    e.record(0, {"mean_reward": 50.0}, policy_kwargs=arch)
    assert e.best_policy_kwargs() == arch


def test_best_policy_kwargs_updates_to_arch_at_new_best():
    e = _engine()
    e.record(0, {"mean_reward": 10.0}, policy_kwargs={"net_arch": [64, 64]})
    e.record(1, {"mean_reward": 50.0}, policy_kwargs={"net_arch": [256, 256, 128]})
    e.record(2, {"mean_reward": 30.0}, policy_kwargs={"net_arch": [512, 512]})
    assert e.best_policy_kwargs() == {"net_arch": [256, 256, 128]}


def test_best_policy_kwargs_not_overwritten_by_lower_metric():
    e = _engine()
    e.record(0, {"mean_reward": 50.0}, policy_kwargs={"net_arch": [256, 256, 128]})
    e.record(1, {"mean_reward": 20.0}, policy_kwargs={"net_arch": [512, 512]})
    assert e.best_policy_kwargs() == {"net_arch": [256, 256, 128]}


def test_best_policy_kwargs_mixed_kwargs_and_no_kwargs():
    """Iterations without policy_kwargs don't overwrite the best even if they score higher."""
    e = _engine()
    e.record(0, {"mean_reward": 50.0}, policy_kwargs={"net_arch": [256, 256, 128]})
    e.record(1, {"mean_reward": 80.0})  # no policy_kwargs — should not clear best arch
    assert e.best_policy_kwargs() == {"net_arch": [256, 256, 128]}


# ── restore_best_policy_kwargs (restart persistence) ─────────────────────────

def test_restore_best_policy_kwargs_seeds_value():
    """Restored value is returned by best_policy_kwargs() immediately after restart."""
    e = _engine()
    arch = {"net_arch": [256, 256, 128]}
    e.restore_best_policy_kwargs(arch)
    assert e.best_policy_kwargs() == arch


def test_restore_best_policy_kwargs_not_overwritten_by_lower_metric_after_restore():
    """A lower-scoring record after restore does not clear the restored arch."""
    e = _engine()
    e.restore_best_policy_kwargs({"net_arch": [256, 256, 128]})
    # seed with the persisted best so the engine has a baseline
    e.record(-1, {"mean_reward": 80.0})
    # new iteration scores lower — best_policy_kwargs must stay from restore
    e.record(0, {"mean_reward": 30.0}, policy_kwargs={"net_arch": [512, 512]})
    assert e.best_policy_kwargs() == {"net_arch": [256, 256, 128]}


# ── convergence detection (is_converged / iters_since_best) ──────────────────

def test_iters_since_best_counts_only_evaluated_iterations():
    e = _engine()
    e.record(0, {"mean_reward": 90.0})   # best
    e.record(1, {"mean_reward": 80.0})
    e.record(2, {"mean_reward": 85.0})
    assert e.iters_since_best() == 2


def test_iters_since_best_zero_when_best_is_latest():
    e = _engine()
    e.record(0, {"mean_reward": 50.0})
    e.record(1, {"mean_reward": 90.0})
    assert e.iters_since_best() == 0


def test_not_converged_before_max_escalation():
    e = _engine()
    e.restore_pivot_count(ESCALATION_FORCE_NOVEL - 1)
    e.record(0, {"mean_reward": 90.0})
    for i in range(1, STALL_ITERS_WITHOUT_BEST + 5):
        e.record(i, {"mean_reward": 50.0})
    assert not e.is_converged()


def test_not_converged_when_best_is_recent():
    e = _engine()
    e.restore_pivot_count(ESCALATION_FORCE_NOVEL + 3)
    e.record(0, {"mean_reward": 90.0})
    for i in range(1, 5):
        e.record(i, {"mean_reward": 50.0})
    assert not e.is_converged()


def test_converged_when_escalation_maxed_and_no_new_best():
    e = _engine()
    e.restore_pivot_count(ESCALATION_FORCE_NOVEL)
    e.record(0, {"mean_reward": 90.0})   # best, never beaten
    for i in range(1, STALL_ITERS_WITHOUT_BEST + 1):
        e.record(i, {"mean_reward": 50.0})
    assert e.is_converged()


def test_convergence_clears_after_new_best():
    e = _engine()
    e.restore_pivot_count(ESCALATION_FORCE_NOVEL + 2)
    e.record(0, {"mean_reward": 90.0})
    for i in range(1, STALL_ITERS_WITHOUT_BEST + 1):
        e.record(i, {"mean_reward": 50.0})
    assert e.is_converged()
    e.record(STALL_ITERS_WITHOUT_BEST + 1, {"mean_reward": 95.0})  # breakthrough
    assert not e.is_converged()


def test_locked_converges_at_reward_escalation_without_force_novel():
    """PPO-locked Rubik spiral: stall once reward level is reached, not after L4 arch churn."""
    e = PivotEngine({"solve_rate": 0.5})
    e.restore_pivot_count(ESCALATION_REWARD)
    assert e.escalation_level() >= 3
    e.record(0, {"solve_rate": 0.05})
    for i in range(1, LOCKED_STALL_ITERS_WITHOUT_BEST):
        e.record(i, {"solve_rate": 0.0})
    assert not e.is_converged(algorithm_locked=True)
    e.record(LOCKED_STALL_ITERS_WITHOUT_BEST, {"solve_rate": 0.0})
    assert e.is_converged(algorithm_locked=True)
    # Unlocked path still requires FORCE_NOVEL.
    assert not e.is_converged(algorithm_locked=False)


def test_loss_metric_goal_met():
    engine = PivotEngine({"eval_loss": 1.2})
    assert not engine.is_goal_met({"eval_loss": 1.5})
    assert engine.is_goal_met({"eval_loss": 1.2})
    assert engine.is_goal_met({"eval_loss": 0.8})


def test_loss_metric_best_value_minimizes():
    engine = PivotEngine({"eval_loss": 1.2})
    engine.record(0, {"eval_loss": 2.1})
    assert engine.best_metric_value() == 2.1
    engine.record(1, {"eval_loss": 1.5})
    assert engine.best_metric_value() == 1.5
    assert engine.best_metric_iteration() == 1
    engine.record(2, {"eval_loss": 1.8})
    assert engine.best_metric_value() == 1.5  # still 1.5


def test_loss_metric_needs_pivot_when_increasing_or_flat():
    engine = PivotEngine({"eval_loss": 1.2})
    engine.record(0, {"eval_loss": 1.5})
    engine.record(1, {"eval_loss": 1.5})
    engine.record(2, {"eval_loss": 1.5})
    assert engine.needs_pivot()


def test_loss_metric_no_pivot_when_decreasing():
    engine = PivotEngine({"eval_loss": 1.2})
    engine.record(0, {"eval_loss": 2.0})
    engine.record(1, {"eval_loss": 1.8})
    engine.record(2, {"eval_loss": 1.6})
    assert not engine.needs_pivot()


def test_record_with_none_metric_does_not_raise():
    """Verify that recording a None metric value when a best is already tracked does not raise TypeError."""
    engine = PivotEngine({"pass_rate": 0.85})
    engine.record(0, {"pass_rate": 0.75})
    assert engine.best_metric_value() == 0.75
    # Should not raise TypeError: '>=' not supported between instances of 'NoneType' and 'float'
    engine.record(1, {"pass_rate": None})
    assert engine.best_metric_value() == 0.75


def test_consecutive_unscored_iters_counts_trailing_none_and_resets_on_score():
    from backend.loop.pivots import MAX_CONSECUTIVE_UNSCORED_ITERS

    engine = PivotEngine({"accuracy": 0.9})
    assert engine.consecutive_unscored_iters() == 0
    for i in range(MAX_CONSECUTIVE_UNSCORED_ITERS):
        engine.record(i, {})
    assert engine.consecutive_unscored_iters() == MAX_CONSECUTIVE_UNSCORED_ITERS

    # Duplicate records for the same iteration do not double-count
    engine.record(MAX_CONSECUTIVE_UNSCORED_ITERS - 1, {"accuracy": None})
    assert engine.consecutive_unscored_iters() == MAX_CONSECUTIVE_UNSCORED_ITERS

    # Any valid score resets the trailing count to 0
    engine.record(MAX_CONSECUTIVE_UNSCORED_ITERS, {"accuracy": 0.95})
    assert engine.consecutive_unscored_iters() == 0

    # Trailing unscored iterations after a valid score are counted cleanly
    engine.record(MAX_CONSECUTIVE_UNSCORED_ITERS + 1, {})
    engine.record(MAX_CONSECUTIVE_UNSCORED_ITERS + 2, {"loss": 0.1})
    assert engine.consecutive_unscored_iters() == 2


