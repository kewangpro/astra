"""Agent / trajectory GRPO training loop — platform-owned (astrarl)."""
from __future__ import annotations
import json, random, sys, time
from pathlib import Path
from typing import Any
from astradata.traj_convert import agrpo_dict_to_trajectory, turn_token_credits
from astradata.trajectories import Trajectory, export_trajectories_jsonl
from astrarl.grpo_math import compute_advantages, grpo_loss_single, ref_log_prob
from astratune.lora_io import (
    apply_lora,
    next_checkpoint_step_offset,
    save_best_score,
    should_seed_best_at_baseline,
    warm_start_lora,
)


def _emit_canonical_trajectories(
    raw_trajs: list[dict],
    rewards: list[float],
    out_path: Path,
    *,
    append: bool = True,
) -> int:
    """Convert agrpo rollout dicts → canonical JSONL (eval/save hook)."""
    rows: list[Trajectory] = []
    for traj, rew in zip(raw_trajs, rewards):
        rows.append(agrpo_dict_to_trajectory(traj, outcome_reward=float(rew)))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if append and out_path.is_file():
        with open(out_path, "a", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row.to_dict(), ensure_ascii=False) + "\n")
        return len(rows)
    return export_trajectories_jsonl(rows, out_path)

def run_grpo_traj_train(args, hooks) -> None:
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten, tree_map

    print(f"Loading model: {args.model}")
    model, tokenizer = hooks.mlx_load(args.model)

    apply_lora(
        model,
        args.num_layers,
        rank=args.lora_rank,
        dropout=args.lora_dropout,
        scale=args.lora_scale,
    )
    print(f"LoRA: num_layers={args.num_layers} rank={args.lora_rank} scale={args.lora_scale}")

    if not args.no_warmstart and args.adapter and Path(args.adapter).exists():
        loaded = warm_start_lora(model, args.adapter, strict=False)
        print(f"Warm-start from: {loaded}")
    else:
        print("Cold start (no adapter loaded)")

    model.train()
    n_trainable = sum(p.size for _, p in tree_flatten(model.trainable_parameters()))
    total = sum(p.size for _, p in tree_flatten(model.parameters()))
    print(f"Trainable params: {n_trainable:,} / {total:,} ({100 * n_trainable / total:.3f}%)")

    reward_fn = hooks.make_reward_fn(args.reward_mode)
    e2e_cases = []
    if args.reward_mode in ("e2e", "ensemble_e2e"):
        e2e_cases = hooks.load_e2e_stub_cases(args.e2e_cases) if args.e2e_cases else []
        if not e2e_cases:
            e2e_cases = list(hooks.DEFAULT_E2E_STUBS)
        print(f"E2E stub cases: {len(e2e_cases)}")
    else:
        print(f"AgentGym scenarios: {len(hooks.SCENARIOS)}")

    from astrarl.rollout import resolve_clip_epsilons

    eps_low, eps_high = resolve_clip_epsilons(
        args.clip_epsilon,
        getattr(args, "clip_epsilon_low", None),
        getattr(args, "clip_epsilon_high", None),
    )
    optimizer = optim.Adam(learning_rate=args.learning_rate)
    loss_and_grad_fn = nn.value_and_grad(model, grpo_loss_single)

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    hooks.write_adapter_config(save_dir, args)

    best_pass_rate = -1.0
    reward_ema = 0.0
    ema_alpha = 0.1
    t_start = time.time()

    print("--- Baseline eval (step 0) ---")
    model.eval()
    eval_n = len(e2e_cases) if e2e_cases else len(hooks.SCENARIOS)
    base_rate, n_pass, n_total = hooks.eval_task_success(
        model, tokenizer, eval_n, args.max_turns, args.max_tokens,
        e2e_cases=e2e_cases or None,
    )
    print(f"Pass rate: {base_rate:.1%} ({n_pass}/{n_total})")
    print(
        "Note: agent GRPO pass rate is AgentGym task_success "
        "(≠ product routing hermetic suite)."
    )
    best_path = save_dir / "best"
    step_offset = next_checkpoint_step_offset(save_dir)
    seed_best, seeded_rate = should_seed_best_at_baseline(best_path, float(base_rate))
    best_pass_rate = float(seeded_rate if seeded_rate is not None else base_rate)
    if seed_best:
        hooks.save_final_adapter(model, best_path, args)
        save_best_score(best_path, best_pass_rate)
    else:
        print(f"Preserving existing best adapter at {best_path} (best_pass_rate={best_pass_rate:.1%})")

    print(
        f"Starting Agent GRPO: iters={args.iters} K={args.num_generations} "
        f"temp={args.temp} reward_mode={args.reward_mode}\n"
    )

    baseline_mode = str(getattr(args, "baseline_mode", "group_mean") or "group_mean")
    ppo_epochs = max(1, int(getattr(args, "ppo_epochs", 1) or 1))
    kl_beta = float(getattr(args, "kl_beta", 0.0) or 0.0)
    from astratune.lora_io import (
        install_trainable as _default_install_trainable,
        snapshot_trainable as _default_snapshot_trainable,
    )
    snapshot_fn = getattr(hooks, "snapshot_trainable", None) or _default_snapshot_trainable
    install_fn = getattr(hooks, "install_trainable", None) or _default_install_trainable
    ref_snap = snapshot_fn(model) if kl_beta > 0 else None
    if kl_beta > 0:
        print(f"KL tether: kl_beta={kl_beta} (frozen warm-start LoRA snapshot)")
    token_credit = bool(getattr(args, "token_turn_credit", True)) and not bool(
        getattr(args, "no_token_turn_credit", False)
    )
    traj_jsonl = save_dir / "trajectories.jsonl"
    from astrarl.thinking_telemetry import ThinkingCollapseGuard
    think_guard = ThinkingCollapseGuard(label="agrpo")
    print(
        f"AGRPO baseline_mode={baseline_mode} ppo_epochs={ppo_epochs} "
        f"kl_beta={kl_beta} token_turn_credit={int(token_credit)} "
        f"traj_emit={traj_jsonl}"
    )

    for step in range(1, args.iters + 1):
        # ── K rollouts of the SAME task (sample once outside the K loop) ───────
        model.eval()
        trajectories = []
        if e2e_cases:
            case = random.choice(e2e_cases)
            for _ in range(args.num_generations):
                traj = hooks.rollout_e2e_stub(
                    model, tokenizer, case, args.max_turns, args.max_tokens, args.temp,
                )
                trajectories.append(traj)
        else:
            scenario_idx = random.randrange(len(hooks.SCENARIOS))
            for _ in range(args.num_generations):
                traj = hooks.rollout_agent_gym(
                    model, tokenizer, scenario_idx, args.max_turns,
                    args.max_tokens, args.temp, args.tool_failure_prob,
                )
                trajectories.append(traj)

        rewards = [
            reward_fn(
                t["case"], t["messages"], t["tool_log"],
                t["episode_return"], t["task_success"],
            )
            for t in trajectories
        ]
        batch_mean = sum(rewards) / len(rewards)
        reward_ema = (1 - ema_alpha) * reward_ema + ema_alpha * batch_mean
        if baseline_mode == "group_mean":
            if len(set(float(r) for r in rewards)) <= 1:
                print(f"Step {step:4d} | SKIP (flat rewards, same-task group)")
                continue
            advantages = compute_advantages(rewards, baseline=batch_mean)
        else:
            advantages = compute_advantages(rewards, baseline=reward_ema)

        if token_credit:
            turn_advs = turn_token_credits(advantages, trajectories)
        else:
            turn_advs = [
                [float(adv)] * len(traj.get("turns") or [])
                for adv, traj in zip(advantages, trajectories)
            ]

        # Reference log-probs per turn (captured once before PPO epochs)
        model.eval()
        old_lps: list[list[float]] = []
        for traj in trajectories:
            turn_lps = []
            for turn in traj["turns"]:
                if not turn["comp_ids"]:
                    turn_lps.append(0.0)
                    continue
                turn_lps.append(ref_log_prob(model, turn["prompt_ids"], turn["comp_ids"]))
                mx.clear_cache()
            old_lps.append(turn_lps)

        if kl_beta > 0 and ref_snap is not None:
            cur_snap = snapshot_fn(model)
            install_fn(model, ref_snap)
            frozen_lps: list[list[float | None]] = []
            try:
                for traj in trajectories:
                    turn_frz = []
                    for turn in traj["turns"]:
                        if not turn["comp_ids"]:
                            turn_frz.append(None)
                            continue
                        turn_frz.append(ref_log_prob(model, turn["prompt_ids"], turn["comp_ids"]))
                        mx.clear_cache()
                    frozen_lps.append(turn_frz)
            finally:
                install_fn(model, cur_snap)
                mx.clear_cache()
        else:
            frozen_lps = [[None] * len(traj["turns"]) for traj in trajectories]

        # PPO epochs with gradient accumulation across all turns of all trajectories
        K = max(1, len(trajectories))
        total_loss_float = 0.0
        any_update = False
        for _epoch in range(ppo_epochs):
            model.train()
            accumulated_grads = None
            epoch_loss = 0.0
            n_updates = 0

            for traj, turn_adv, turn_old, turn_frz in zip(
                trajectories, turn_advs, old_lps, frozen_lps,
            ):
                if not traj["turns"]:
                    continue
                for turn, t_adv, old_lp, frz in zip(
                    traj["turns"], turn_adv, turn_old, turn_frz,
                ):
                    if not turn["comp_ids"]:
                        continue
                    (loss_i, _ntoks), grads_i = loss_and_grad_fn(
                        model, turn["prompt_ids"], turn["comp_ids"],
                        float(t_adv), old_lp, eps_low, eps_high, kl_beta, frz,
                    )
                    mx.eval(loss_i, grads_i)
                    epoch_loss += float(loss_i)
                    n_updates += 1
                    if accumulated_grads is None:
                        accumulated_grads = tree_map(lambda g: g / K, grads_i)
                    else:
                        accumulated_grads = tree_map(
                            lambda a, g: a + g / K, accumulated_grads, grads_i,
                        )
                    mx.clear_cache()

            if accumulated_grads is None or n_updates == 0:
                break

            total_loss_float = epoch_loss / n_updates
            accumulated_grads, _ = optim.clip_grad_norm(
                accumulated_grads, max_norm=args.max_grad_norm
            )
            optimizer.update(model, accumulated_grads)
            mx.eval(model.parameters(), optimizer.state)
            mx.clear_cache()
            any_update = True

        if not any_update:
            print(f"Step {step:4d} | SKIP (no valid turns)")
            continue

        if step % args.steps_per_report == 0:
            r_str = " ".join(f"{r:.2f}" for r in rewards)
            case_id = trajectories[0]["case"].get("id", "?")
            elapsed = time.time() - t_start
            print(
                f"Step {step:4d}/{args.iters} | loss={total_loss_float:.4f} | "
                f"baseline={reward_ema:.3f} | rewards=[{r_str}] | "
                f"{case_id[:35]:<35} | {elapsed:.0f}s"
            )

        step_turn_texts = [
            str(turn.get("raw") or turn.get("action_json") or turn.get("action") or "")
            for traj in trajectories
            for turn in (traj.get("turns") or [])
        ]
        if step_turn_texts:
            think_guard.observe(step, step_turn_texts)

        emitted_this_step = False
        if step % args.steps_per_eval == 0:
            print(f"\n--- Eval at step {step} ---")
            model.eval()
            pass_rate, n_pass, n_total = hooks.eval_task_success(
                model, tokenizer, eval_n, args.max_turns, args.max_tokens,
                e2e_cases=e2e_cases or None,
            )
            print(f"Pass rate: {pass_rate:.1%} ({n_pass}/{n_total})")
            n_emit = _emit_canonical_trajectories(
                trajectories, rewards, traj_jsonl, append=True,
            )
            emitted_this_step = True
            print(f"  Emitted {n_emit} canonical trajectories → {traj_jsonl}")
            if pass_rate > best_pass_rate:
                best_pass_rate = pass_rate
                hooks.save_final_adapter(model, save_dir / "best", args)
                save_best_score(save_dir / "best", best_pass_rate)
                print(f"  New best → {save_dir / 'best'}")

        if step % args.save_every == 0:
            hooks.save_checkpoint(model, save_dir, step_offset + step)
            if not emitted_this_step:
                n_emit = _emit_canonical_trajectories(
                    trajectories, rewards, traj_jsonl, append=True,
                )
                print(f"  Checkpoint traj emit: {n_emit} rows → {traj_jsonl}")

    hooks.save_final_adapter(model, save_dir, args)
    print(f"\nDone. Best pass rate: {best_pass_rate:.1%}")
    # Final pass-rate line for Astra telemetry parsers
    model.eval()
    pass_rate, n_pass, n_total = hooks.eval_task_success(
        model, tokenizer, eval_n, args.max_turns, args.max_tokens,
        e2e_cases=e2e_cases or None,
    )
    print(f"Pass rate: {pass_rate:.1%} ({n_pass}/{n_total})")
    if traj_jsonl.is_file():
        print(f"Canonical trajectories: {traj_jsonl}")
    try:
        from astrarl.experiment_manifest import build_criterion, maybe_write_from_args

        report_window = getattr(args, "report_window_steps", None)
        if report_window in (None, ""):
            report_window = int(getattr(args, "iters", 0) or 0) or None
        maybe_write_from_args(
            args,
            step_metrics={
                "best_pass_rate": best_pass_rate,
                "final_pass_rate": pass_rate,
                "think_collapse_warnings": len(think_guard.warnings),
            },
            criterion=build_criterion(
                reward_schema=str(getattr(args, "reward_schema", "") or "agent_gym"),
                report_window_steps=report_window if report_window is not None else "",
                path_verify=bool(getattr(args, "path_verify", False)),
                oracle_id="agent_gym",
            ),
            extra={
                "token_turn_credit": token_credit,
                "trajectories_path": str(traj_jsonl),
                "report_window_steps": report_window,
            },
        )
    except Exception as exc:
        print(f"experiment_manifest skipped: {exc}")


