"""Generic (non-routing) GRPO trainer — JSONL prompts + RewardPlugin.

Used for Query Understanding / Reason-on-GAP once Ensemble supplies hooks.
Mirrors routing GRPO math (group_mean, optional kl_beta / ppo_epochs) without
routing case-pool / EMAIL_CASES coupling.
"""
from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_map

from astrarl.grpo_math import grpo_loss_single, ref_log_prob
from astrarl.mlx_grpo_step import collect_group
from astrarl.rollout import make_rollout_backend, resolve_clip_epsilons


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


def run_grpo_generic_train(args, hooks) -> None:
    """Train with ``hooks.make_reward_plugin`` / ``load_cases`` / tokenize helpers."""
    print(f"Loading model: {args.model}")
    model, tokenizer = hooks.mlx_load(args.model)
    hooks.apply_lora(
        model,
        args.num_layers,
        rank=args.lora_rank,
        dropout=args.lora_dropout,
        scale=args.lora_scale,
    )
    if not getattr(args, "no_warmstart", False) and Path(getattr(args, "adapter", "") or "").exists():
        loaded = hooks.warm_start_lora(model, args.adapter, strict=False)
        print(f"Warm-start from: {loaded}")
    else:
        print("Cold start (no adapter loaded)")
    model.train()

    plugin = hooks.make_reward_plugin(args)
    cases = hooks.load_cases(args)
    if not cases:
        raise SystemExit("train_grpo_generic: empty case list")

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
    ref_snap = None
    if kl_beta > 0 and hasattr(hooks, "snapshot_trainable"):
        ref_snap = hooks.snapshot_trainable(model)

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    if hasattr(hooks, "write_adapter_config"):
        hooks.write_adapter_config(save_dir, args)

    print(
        f"Generic GRPO: n={len(cases)} baseline={baseline_mode} "
        f"K={args.num_generations} kl_beta={kl_beta} ppo_epochs={ppo_epochs}"
    )
    t0 = time.time()

    def _frozen_lp(prompt_ids, cids):
        if ref_snap is None or not cids:
            return None
        cur = hooks.snapshot_trainable(model)
        hooks.install_trainable(model, ref_snap)
        try:
            return ref_log_prob(model, prompt_ids, cids)
        finally:
            hooks.install_trainable(model, cur)
            mx.clear_cache()

    for step in range(1, int(args.iters) + 1):
        groups = []
        for _ in range(prompts_per_step):
            case = random.choice(cases)
            model.eval()
            group, reward_ema = collect_group(
                rollout=rollout,
                plugin=plugin,
                case=case,
                k=args.num_generations,
                temperature=args.temp,
                max_tokens=args.max_tokens,
                reward_ema=reward_ema,
                dynamic_sample_retries=dynamic_retries,
                baseline_mode=baseline_mode,
            )
            if group.skipped:
                continue
            prompt_str = plugin.build_prompt(case)
            prompt_ids = hooks.tokenize_prompt(tokenizer, prompt_str)
            comp_ids = [hooks.tokenize_completion(tokenizer, c) for c in group.completions]
            if all(len(x) == 0 for x in comp_ids):
                continue
            groups.append((case, group, prompt_ids, comp_ids))

        if not groups:
            print(f"Step {step:4d} | SKIP (no usable groups)")
            continue

        loss_float = 0.0
        for epoch in range(ppo_epochs):
            accumulated = None
            n_terms = 0
            total_loss = 0.0
            for case, group, prompt_ids, comp_ids in groups:
                model.eval()
                if epoch == 0:
                    old_lps = []
                    frz_lps = []
                    for cids in comp_ids:
                        old_lps.append(ref_log_prob(model, prompt_ids, cids) if cids else 0.0)
                        frz_lps.append(_frozen_lp(prompt_ids, cids) if kl_beta > 0 else None)
                        mx.clear_cache()
                    case["_old"] = old_lps
                    case["_frz"] = frz_lps
                else:
                    old_lps = case["_old"]
                    frz_lps = case["_frz"]
                model.train()
                K = max(1, len(comp_ids))
                for cids, adv, old_lp, frz in zip(
                    comp_ids, group.advantages, old_lps, frz_lps,
                ):
                    (loss_i, _), grads = loss_and_grad_fn(
                        model, prompt_ids, cids, float(adv), old_lp,
                        eps_low, eps_high, kl_beta, frz,
                    )
                    mx.eval(loss_i, grads)
                    total_loss += float(loss_i)
                    n_terms += 1
                    scale = 1.0 / (K * len(groups))
                    if accumulated is None:
                        accumulated = tree_map(lambda g: g * scale, grads)
                    else:
                        accumulated = tree_map(
                            lambda a, g: a + g * scale, accumulated, grads,
                        )
                    mx.clear_cache()
            if accumulated is None:
                continue
            accumulated, _ = optim.clip_grad_norm(accumulated, max_norm=args.max_grad_norm)
            optimizer.update(model, accumulated)
            mx.eval(model.parameters(), optimizer.state)
            mx.clear_cache()
            loss_float = total_loss / max(1, n_terms)

        if step % max(1, int(getattr(args, "steps_per_report", 1))) == 0:
            print(
                f"Step {step:4d}/{args.iters} | loss={loss_float:.4f} | "
                f"ema={reward_ema:.3f} | {time.time() - t0:.0f}s"
            )
        if hasattr(hooks, "maybe_eval") and step % max(1, int(getattr(args, "steps_per_eval", 25))) == 0:
            hooks.maybe_eval(model, tokenizer, args, step)
        if step % max(1, int(getattr(args, "save_every", 25))) == 0 and hasattr(hooks, "save_checkpoint"):
            hooks.save_checkpoint(model, save_dir, step)

    if hasattr(hooks, "save_final_adapter"):
        hooks.save_final_adapter(model, save_dir, args)
    print(f"Generic GRPO done in {(time.time() - t0) / 60:.1f} min → {save_dir}")
