"""Generic (non-routing) GRPO trainer — JSONL prompts + RewardPlugin.

Used for Query Understanding / Reason-on-GAP once a product plugin supplies hooks,
and for platform RLVR JSONL when ``grpo_generic`` runs with an empty use-case.
Mirrors routing GRPO math (within-group advantages, Schulman k3 KL tether,
PPO epochs, multi-prompt gradient accumulation) without routing case-pool /
EMAIL_CASES coupling.
"""
from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Any

import threading

from astrarl.grpo_math import grpo_loss_single, ref_log_prob
from astrarl.mlx_grpo_step import AsyncGroupPrefetcher, collect_groups
from astrarl.rollout import make_rollout_backend, resolve_clip_epsilons
from astratune.stdout_contract import format_mean_reward


def _extract_eval_score(raw: Any, *, is_baseline: bool = False) -> float | None:
    """Normalize ``hooks.maybe_eval`` output (numeric scalar or metrics dict).

    Continuous-reward tasks (e.g. Query Understanding) may return either a raw
    float or a dict containing ``mean_reward`` (optionally alongside
    ``pass_rate``). When a dict carries ``mean_reward``, also print the
    canonical ``Mean reward:`` stdout line for Orchestrator SSH tailing.
    """
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return float(raw)
    if isinstance(raw, dict):
        if isinstance(raw.get("mean_reward"), (int, float)):
            mr = float(raw["mean_reward"])
            label = "Baseline mean reward" if is_baseline else "Mean reward"
            print(format_mean_reward(label, mr))
            return mr
        for key in ("score", "pass_rate"):
            if isinstance(raw.get(key), (int, float)):
                return float(raw[key])
    return None


def load_jsonl_cases(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.is_file():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except Exception:
            continue
        if isinstance(obj, dict):
            rows.append(obj)
    return rows


def run_grpo_generic_train(args, hooks) -> dict[str, Any]:
    """Train with ``hooks.make_reward_plugin`` / ``load_cases`` / tokenize helpers."""
    # Validate fuel before model load so a missing file or unknown verifier
    # exits without touching the checkpoint host's GPU memory.
    plugin = hooks.make_reward_plugin(args)
    cases = hooks.load_cases(args)
    if not cases:
        raise SystemExit("train_grpo_generic: empty case list")

    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_map

    from astratune.lora_io import (
        best_adapter_exists,
        install_trainable as _default_install_trainable,
        next_checkpoint_step_offset,
        save_best_score,
        should_seed_best_at_baseline,
        snapshot_trainable as _default_snapshot_trainable,
    )

    print(f"Loading model: {args.model}")
    model, tokenizer = hooks.mlx_load(args.model)
    hooks.apply_lora(
        model,
        args.num_layers,
        rank=args.lora_rank,
        dropout=args.lora_dropout,
        scale=args.lora_scale,
    )
    adapter = getattr(args, "adapter", "") or ""
    if not getattr(args, "no_warmstart", False) and adapter and Path(adapter).exists():
        loaded = hooks.warm_start_lora(model, adapter, strict=False)
        print(f"Warm-start from: {loaded}")
    else:
        print("Cold start (no adapter loaded)")
    model.train()

    eps_low, eps_high = resolve_clip_epsilons(
        args.clip_epsilon,
        getattr(args, "clip_epsilon_low", None),
        getattr(args, "clip_epsilon_high", None),
    )
    rollout_kind = getattr(args, "rollout_backend", "mlx") or "mlx"
    rollout = make_rollout_backend(
        rollout_kind,
        model=model,
        tokenizer=tokenizer,
        base_url=getattr(args, "rollout_base_url", "") or "",
        api_key=getattr(args, "rollout_api_key", "") or "",
        openai_model=getattr(args, "rollout_model", "") or "default",
    )
    optimizer = optim.Adam(learning_rate=args.learning_rate)
    loss_and_grad_fn = nn.value_and_grad(model, grpo_loss_single)

    baseline_mode = str(getattr(args, "baseline_mode", "group_mean") or "group_mean")
    prompts_per_step = max(1, int(getattr(args, "prompts_per_step", 1) or 1))
    ppo_epochs = max(1, int(getattr(args, "ppo_epochs", 1) or 1))
    kl_beta = float(getattr(args, "kl_beta", 0.0) or 0.0)
    dynamic_retries = int(getattr(args, "dynamic_sample_retries", 0) or 0)
    reward_ema = 0.0
    # Async overlap: default on for remote OpenAI rollouts; opt-in for MLX via flag.
    async_default = str(rollout_kind).lower() not in ("mlx", "local")
    async_overlap = bool(getattr(args, "async_overlap", async_default))

    snapshot_fn = getattr(hooks, "snapshot_trainable", None) or _default_snapshot_trainable
    install_fn = getattr(hooks, "install_trainable", None) or _default_install_trainable
    ref_snap = snapshot_fn(model) if kl_beta > 0 else None

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    best_dir = save_dir / "best"
    step_offset = next_checkpoint_step_offset(save_dir)
    if hasattr(hooks, "write_adapter_config"):
        hooks.write_adapter_config(save_dir, args)

    # Seed best/ at baseline on fresh runs; never clobber an existing best/ on restart.
    base_score_val: float | None = None
    if hasattr(hooks, "maybe_eval"):
        model.eval()
        base_score = hooks.maybe_eval(model, tokenizer, args, 0)
        base_score_val = _extract_eval_score(base_score, is_baseline=True)
    seed_best, best_score = should_seed_best_at_baseline(best_dir, base_score_val)
    if seed_best and hasattr(hooks, "save_final_adapter"):
        hooks.save_final_adapter(model, best_dir, args)
        save_best_score(best_dir, best_score)
    elif not seed_best:
        print(f"Preserving existing best adapter at {best_dir} (best_score={best_score})")

    print(
        f"Generic GRPO: n={len(cases)} baseline={baseline_mode} "
        f"K={args.num_generations} prompts_per_step={prompts_per_step} "
        f"kl_beta={kl_beta} ppo_epochs={ppo_epochs} "
        f"packed_rollout=1 async_overlap={int(async_overlap)}"
    )
    t0 = time.time()
    updated_steps = 0
    skipped_steps = 0
    from astrarl.thinking_telemetry import ThinkingCollapseGuard
    think_guard = ThinkingCollapseGuard(label="grpo_generic")

    # Shared lock so MLX generate never races value_and_grad on the same model.
    model_lock = threading.Lock()
    ema_box = {"ema": reward_ema}
    is_remote_rollout = str(rollout_kind).lower() not in ("mlx", "local")

    def _collect_packed() -> tuple[list[tuple], float]:
        model.eval()
        step_cases = [random.choice(cases) for _ in range(prompts_per_step)]
        paired, new_ema = collect_groups(
            rollout=rollout,
            plugin=plugin,
            cases=step_cases,
            k=args.num_generations,
            temperature=args.temp,
            max_tokens=args.max_tokens,
            reward_ema=ema_box["ema"],
            dynamic_sample_retries=dynamic_retries,
            baseline_mode=baseline_mode,
        )
        ema_box["ema"] = new_ema
        prepared: list[tuple] = []
        for case, group in paired:
            if group.skipped:
                continue
            prompt_str = plugin.build_prompt(case)
            prompt_ids = hooks.tokenize_prompt(tokenizer, prompt_str)
            comp_ids = [hooks.tokenize_completion(tokenizer, c) for c in group.completions]
            if all(len(x) == 0 for x in comp_ids):
                continue
            prepared.append((case, group, prompt_ids, comp_ids))
        return prepared, float(new_ema)

    prefetcher = AsyncGroupPrefetcher(
        _collect_packed,
        enabled=async_overlap,
        max_pending=1,
        model_lock=model_lock,
        max_steps=int(args.iters),
        auto_resubmit=is_remote_rollout,
    )
    prefetcher.start()

    try:
        for step in range(1, int(args.iters) + 1):
            groups, reward_ema = prefetcher.take()

            if not groups:
                skipped_steps += 1
                print(f"Step {step:4d} | SKIP (no usable groups)")
                if not is_remote_rollout:
                    prefetcher.prefetch_next()
                continue

            step_comps = [
                c for _case, group, _pids, _cids in groups for c in group.completions
            ]
            if step_comps:
                think_guard.observe(step, step_comps)

            # Capture old_lps and frozen ref_lps once before PPO epochs (no mutation of case dicts).
            with model_lock:
                model.eval()
                old_lps_by_group: list[list[float]] = []
                for _case, _group, prompt_ids, comp_ids in groups:
                    old_lps = []
                    for cids in comp_ids:
                        old_lps.append(ref_log_prob(model, prompt_ids, cids) if cids else 0.0)
                        mx.clear_cache()
                    old_lps_by_group.append(old_lps)

                if kl_beta > 0 and ref_snap is not None:
                    cur_snap = snapshot_fn(model)
                    install_fn(model, ref_snap)
                    frz_lps_by_group: list[list[float | None]] = []
                    try:
                        for _case, _group, prompt_ids, comp_ids in groups:
                            frz_lps = []
                            for cids in comp_ids:
                                frz_lps.append(
                                    ref_log_prob(model, prompt_ids, cids) if cids else None
                                )
                                mx.clear_cache()
                            frz_lps_by_group.append(frz_lps)
                    finally:
                        install_fn(model, cur_snap)
                        mx.clear_cache()
                else:
                    frz_lps_by_group = [
                        [None] * len(comp_ids) for _case, _group, _pids, comp_ids in groups
                    ]

                loss_float = 0.0
                for _epoch in range(ppo_epochs):
                    model.train()
                    accumulated = None
                    n_terms = 0
                    total_loss = 0.0
                    for (_case, group, prompt_ids, comp_ids), old_lps, frz_lps in zip(
                        groups, old_lps_by_group, frz_lps_by_group,
                    ):
                        for cids, adv, old_lp, frz in zip(
                            comp_ids, group.advantages, old_lps, frz_lps,
                        ):
                            if not cids:
                                continue
                            (loss_i, _), grads = loss_and_grad_fn(
                                model, prompt_ids, cids, float(adv), old_lp,
                                eps_low, eps_high, kl_beta, frz,
                            )
                            mx.eval(loss_i, grads)
                            total_loss += float(loss_i)
                            n_terms += 1
                            if accumulated is None:
                                accumulated = grads
                            else:
                                accumulated = tree_map(
                                    lambda a, g: a + g, accumulated, grads,
                                )
                            mx.clear_cache()
                    if accumulated is None or n_terms == 0:
                        continue
                    inv_n = 1.0 / n_terms
                    accumulated = tree_map(lambda g: g * inv_n, accumulated)
                    accumulated, _ = optim.clip_grad_norm(
                        accumulated, max_norm=args.max_grad_norm,
                    )
                    optimizer.update(model, accumulated)
                    mx.eval(model.parameters(), optimizer.state)
                    mx.clear_cache()
                    loss_float = total_loss / n_terms

            updated_steps += 1
            if step % max(1, int(getattr(args, "steps_per_report", 1))) == 0:
                print(
                    f"Step {step:4d}/{args.iters} | loss={loss_float:.4f} | "
                    f"ema={reward_ema:.3f} | {time.time() - t0:.0f}s"
                )
            if hasattr(hooks, "maybe_eval") and step % max(
                1, int(getattr(args, "steps_per_eval", 25))
            ) == 0:
                with model_lock:
                    model.eval()
                    score = _extract_eval_score(hooks.maybe_eval(model, tokenizer, args, step))
                    if score is not None and (best_score is None or score > best_score):
                        best_score = score
                        if hasattr(hooks, "save_final_adapter"):
                            hooks.save_final_adapter(model, best_dir, args)
                            save_best_score(best_dir, best_score)
            if step % max(1, int(getattr(args, "save_every", 25))) == 0 and hasattr(
                hooks, "save_checkpoint"
            ):
                with model_lock:
                    hooks.save_checkpoint(model, save_dir, step_offset + step)
            if not is_remote_rollout:
                prefetcher.prefetch_next()
    finally:
        prefetcher.close(wait=True)

    if hasattr(hooks, "save_final_adapter"):
        hooks.save_final_adapter(model, save_dir, args)
        if best_score is None and (updated_steps > 0 or not best_adapter_exists(best_dir)):
            hooks.save_final_adapter(model, best_dir, args)
    from astrarl.experiment_manifest import maybe_write_from_args
    maybe_write_from_args(
        args,
        step_metrics={
            "updated_steps": updated_steps,
            "skipped_steps": skipped_steps,
            "best_score": best_score,
            "think_collapse_warnings": len(think_guard.warnings),
        },
        extra={"packed_rollout": True, "async_overlap": async_overlap},
    )
    print(f"Generic GRPO done in {(time.time() - t0) / 60:.1f} min → {save_dir}")
    return {
        "updated_steps": updated_steps,
        "skipped_steps": skipped_steps,
        "best_score": best_score,
    }
