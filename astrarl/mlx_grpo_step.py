"""One GRPO group step: rollout → score (plugin) → advantages → optional skip.

Platform-owned dynamic sampling + advantage math. The use case supplies
``RewardPlugin`` and tokenization/update hooks stay with the trainer CLI for now.
"""
from __future__ import annotations

import queue
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Callable, Optional

from astrarl.grpo_math import compute_advantages
from astrarl.plugins import RewardPlugin
from astrarl.rollout import RolloutBackend, generate_many, rewards_are_flat


@dataclass
class GroupRollout:
    """Result of generating and scoring one prompt group."""

    completions: list[str]
    rewards: list[float]
    advantages: list[float]
    skipped: bool = False
    skip_reason: str = ""
    dynamic_resamples: int = 0


def _score_group(
    *,
    rollout: RolloutBackend,
    plugin: RewardPlugin,
    case: dict,
    prompt: str,
    completions: list[str],
    k: int,
    temperature: float,
    max_tokens: int,
    reward_ema: float,
    ema_alpha: float,
    dynamic_sample_retries: int,
    baseline_mode: str,
) -> tuple[GroupRollout, float]:
    """Score (and optionally dynamically resample) one already-generated group."""
    dynamic_resamples = 0
    rewards = [float(plugin.score(c, case)) for c in completions]

    if dynamic_sample_retries > 0 and rewards_are_flat(rewards):
        for _ in range(dynamic_sample_retries):
            dynamic_resamples += 1
            completions = list(
                rollout.generate(
                    prompt, n=k, temperature=temperature, max_tokens=max_tokens,
                )
            )
            rewards = [float(plugin.score(c, case)) for c in completions]
            if not rewards_are_flat(rewards):
                break
        else:
            return (
                GroupRollout(
                    completions=completions,
                    rewards=rewards,
                    advantages=[],
                    skipped=True,
                    skip_reason="flat_rewards",
                    dynamic_resamples=dynamic_resamples,
                ),
                reward_ema,
            )

    batch_mean = sum(rewards) / max(len(rewards), 1)
    new_ema = (1.0 - ema_alpha) * reward_ema + ema_alpha * batch_mean
    baseline = batch_mean if baseline_mode == "group_mean" else new_ema
    advantages = compute_advantages(rewards, baseline=baseline)
    return (
        GroupRollout(
            completions=completions,
            rewards=rewards,
            advantages=advantages,
            skipped=False,
            dynamic_resamples=dynamic_resamples,
        ),
        new_ema,
    )


def collect_group(
    *,
    rollout: RolloutBackend,
    plugin: RewardPlugin,
    case: dict,
    k: int,
    temperature: float,
    max_tokens: int,
    reward_ema: float,
    ema_alpha: float = 0.1,
    dynamic_sample_retries: int = 0,
    baseline_mode: str = "ema",
) -> tuple[GroupRollout, float]:
    """Generate K completions, score via plugin, apply DAPO-lite dynamic sampling.

    Returns ``(group, updated_reward_ema)``. When ``group.skipped`` is True the
    caller should not run a policy update (flat rewards after retries).

    ``baseline_mode`` controls advantage centering: ``"ema"`` (default, preserves
    negative signal on all-fail batches when dynamic sampling is off) or
    ``"group_mean"`` (standard GRPO / RPT within-group normalization).
    """
    prompt = plugin.build_prompt(case)
    completions = list(
        rollout.generate(
            prompt, n=k, temperature=temperature, max_tokens=max_tokens,
        )
    )
    return _score_group(
        rollout=rollout,
        plugin=plugin,
        case=case,
        prompt=prompt,
        completions=completions,
        k=k,
        temperature=temperature,
        max_tokens=max_tokens,
        reward_ema=reward_ema,
        ema_alpha=ema_alpha,
        dynamic_sample_retries=dynamic_sample_retries,
        baseline_mode=baseline_mode,
    )


def collect_groups(
    *,
    rollout: RolloutBackend,
    plugin: RewardPlugin,
    cases: list[dict],
    k: int,
    temperature: float,
    max_tokens: int,
    reward_ema: float,
    ema_alpha: float = 0.1,
    dynamic_sample_retries: int = 0,
    baseline_mode: str = "ema",
) -> tuple[list[tuple[dict, GroupRollout]], float]:
    """Packed multi-prompt collect: one ``generate_many`` for ``len(cases) × K``.

    Returns ``(list of (case, group), updated_reward_ema)``. Empty ``cases``
    returns ``([], reward_ema)``. Flat groups after retries are included with
    ``group.skipped=True`` so callers can count skips.
    """
    if not cases:
        return [], reward_ema

    prompts = [plugin.build_prompt(c) for c in cases]
    packed = generate_many(
        rollout,
        prompts,
        n_per_prompt=k,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    if len(packed) != len(cases):
        # Defensive: fall back to serial collect_group if shapes mismatch.
        out: list[tuple[dict, GroupRollout]] = []
        ema = reward_ema
        for case in cases:
            group, ema = collect_group(
                rollout=rollout,
                plugin=plugin,
                case=case,
                k=k,
                temperature=temperature,
                max_tokens=max_tokens,
                reward_ema=ema,
                ema_alpha=ema_alpha,
                dynamic_sample_retries=dynamic_sample_retries,
                baseline_mode=baseline_mode,
            )
            out.append((case, group))
        return out, ema

    results: list[tuple[dict, GroupRollout]] = []
    ema = reward_ema
    for case, prompt, comps in zip(cases, prompts, packed):
        # Empty-comp NaN guard: all-empty completions → skip without advantages.
        if comps and all(not (c or "").strip() for c in comps):
            results.append(
                (
                    case,
                    GroupRollout(
                        completions=list(comps),
                        rewards=[0.0] * len(comps),
                        advantages=[],
                        skipped=True,
                        skip_reason="empty_completions",
                    ),
                )
            )
            continue
        group, ema = _score_group(
            rollout=rollout,
            plugin=plugin,
            case=case,
            prompt=prompt,
            completions=list(comps),
            k=k,
            temperature=temperature,
            max_tokens=max_tokens,
            reward_ema=ema,
            ema_alpha=ema_alpha,
            dynamic_sample_retries=dynamic_sample_retries,
            baseline_mode=baseline_mode,
        )
        results.append((case, group))
    return results, ema


class AsyncGroupPrefetcher:
    """Bounded in-process queue overlapping next-step collect with LoRA backward.

    For remote OpenAI-compat rollouts this truly overlaps HTTP generation with
    local ``value_and_grad``. For local MLX the shared model is guarded by
    ``model_lock`` so Metal ops stay single-threaded; packing still wins via
    ``collect_groups``, and the queue keeps the trainer loop structure ready for
    dual-engine / remote backends.
    """

    def __init__(
        self,
        collect_fn: Callable[[], Any],
        *,
        enabled: bool = True,
        max_pending: int = 1,
        model_lock: Optional[threading.Lock] = None,
        max_steps: Optional[int] = None,
        auto_resubmit: bool = True,
    ) -> None:
        self._collect_fn = collect_fn
        self._enabled = bool(enabled)
        self._max_pending = max(1, int(max_pending))
        self._model_lock = model_lock or threading.Lock()
        self._max_steps = None if max_steps is None else max(0, int(max_steps))
        self._auto_resubmit = bool(auto_resubmit)
        self._submitted = 0
        self._executor: Optional[ThreadPoolExecutor] = None
        self._pending: queue.Queue[Future] = queue.Queue(maxsize=self._max_pending)
        self._closed = False
        if self._enabled:
            self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="grpo-prefetch")

    @property
    def enabled(self) -> bool:
        return self._enabled and self._executor is not None

    def _submit(self) -> None:
        if not self.enabled or self._closed or self._executor is None:
            return
        if self._max_steps is not None and self._submitted >= self._max_steps:
            return
        if self._pending.full():
            return

        def _job() -> Any:
            with self._model_lock:
                return self._collect_fn()

        self._submitted += 1
        self._pending.put(self._executor.submit(_job))

    def start(self) -> None:
        """Kick off the first prefetch."""
        if not self.enabled:
            return
        self._submit()

    def prefetch_next(self) -> None:
        """Explicitly enqueue the next step's prefetch (used after optimizer step)."""
        if not self.enabled:
            return
        self._submit()

    def take(self) -> Any:
        """Return the next groups payload, optionally prefetching the next."""
        if not self.enabled:
            with self._model_lock:
                return self._collect_fn()
        if self._pending.empty():
            self._submit()
        fut = self._pending.get()
        try:
            result = fut.result()
        finally:
            if self._auto_resubmit:
                self._submit()
        return result

    def close(self, *, wait: bool = True) -> None:
        self._closed = True
        if self._executor is None:
            return
        # Cancel queued (not yet started) futures, then wait for any active
        # worker to exit cleanly so Metal ops never overlap final save/eval.
        while not self._pending.empty():
            try:
                fut = self._pending.get_nowait()
                fut.cancel()
            except queue.Empty:
                break
        self._executor.shutdown(wait=wait, cancel_futures=True)
        self._executor = None
