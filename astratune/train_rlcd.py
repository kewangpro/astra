"""RLCD training loop — platform-owned (astratune)."""
from __future__ import annotations
import json, random, sys, time
from pathlib import Path
from typing import Any
import yaml
from astratune.decision_stress import build_stress_slices
from astratune.decision_split import (
    DECISION_SPLIT_SEED,
    format_source_counts,
    jsonl_ids,
    load_eval_case_ids,
    split_decision_cases,
    stratified_cap,
    write_split_manifest,
)
from astratune.rlcd_math import (
    apply_temperature,
    expected_calibration_error,
    fit_prompt, fit_temperature, leave_one_out_advantages, nll_score,
    pathwise_option_loss, proper_score,
    readout_logit_grads, score_function_loss, softmax, standard_brier,
)
from astratune.lora_io import (
    apply_lora,
    save_best_score,
    should_seed_best_at_baseline,
    trainable_param_counts,
    warm_start_lora,
)

def run_rlcd_train(args, hooks) -> None:
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten, tree_map

    # conductor_min is only needed if something still imports routing_prompt;
    # decision cases use decision_prompt.build_decision_prompt exclusively.
    if args.prompt_template:
        tmpl = Path(args.prompt_template)
        if tmpl.exists():
            hooks.pfd.CONDUCTOR_PROMPT = tmpl
            hooks.pfd.ROUTING_SYSTEM_TEMPLATE = hooks.pfd._build_routing_system()
            print(f"Prompt template (legacy routing helpers): {args.prompt_template}")
        else:
            print(f"Prompt template not found (ok for --cases): {tmpl}")

    print(f"Loading model: {args.model}")
    model, tokenizer = hooks.mlx_load(args.model)

    if not args.no_adapter:
        adapter_path = Path(args.adapter)
        if not adapter_path.exists():
            raise FileNotFoundError(f"Adapter not found: {adapter_path}")
        hooks.apply_adapter_config(
            args, adapter_path.parent if adapter_path.is_file() else adapter_path
        )

    apply_lora(
        model,
        args.num_layers,
        rank=args.lora_rank,
        dropout=args.lora_dropout,
        scale=args.lora_scale,
    )
    print(f"LoRA: num_layers={args.num_layers} rank={args.lora_rank} scale={args.lora_scale}")

    if not args.no_adapter:
        loaded = warm_start_lora(model, args.adapter, strict=False, allow_missing=False)
        print(f"Warm-start from: {loaded}")
    else:
        print("Cold start (no adapter loaded)")

    n_trainable, total = trainable_param_counts(model)
    print(f"Trainable params: {n_trainable:,} / {total:,} ({100 * n_trainable / total:.3f}%)")

    pool = hooks.load_train_pool(args)
    by_prim: dict[str, int] = {}
    for c in pool:
        by_prim[c["primitive"]] = by_prim.get(c["primitive"], 0) + 1
    print(f"Readout pool: {len(pool)} cases {by_prim}, score={args.score}, marker={hooks.ANSWER_MARKER!r}")
    if getattr(args, "empty_rationale", False):
        print("Empty-rationale mode: train/eval match live POST /v1/rlcd/readout")

    focus_ids = {c.strip() for c in (args.focus_cases or "").split(",") if c.strip()}
    # Live eval ids that also sit in the decision JSONL must not become frozen test.
    # Routing-only pools are the live suite itself, so the leak rule applies only
    # to ids loaded from --cases.
    blocked: set[str] = set()
    cases_path = str(getattr(args, "cases", "") or "").strip()
    eval_path = getattr(hooks, "EVAL_CASES_PATH", None)
    if cases_path and eval_path:
        blocked = jsonl_ids(cases_path) & load_eval_case_ids(eval_path)
        if blocked:
            print(f"Frozen test excludes {len(blocked)} live eval id(s) present in --cases")
    split = split_decision_cases(pool, seed=DECISION_SPLIT_SEED, blocked_holdout_ids=blocked)
    train_cases = list(split["train"]) or list(pool)
    cal_cases = list(split["cal"])
    test_cases = list(split["test"])
    print(
        f"Frozen split seed={DECISION_SPLIT_SEED}: "
        f"train={len(train_cases)} cal={len(cal_cases)} test={len(test_cases)}"
    )
    leaked_focus = sorted(focus_ids & {c["id"] for c in cal_cases + test_cases})
    if leaked_focus:
        print(f"Focus ids held in cal/test (not moved to train): {leaked_focus}")

    # Up-weight focus ids in the sampling pool (keep the rest of the catalog).
    if focus_ids:
        weight = max(1, int(args.focus_weight))
        focus_rows = [c for c in train_cases if c["id"] in focus_ids]
        missing = sorted(focus_ids - {c["id"] for c in train_cases + cal_cases + test_cases})
        held = sorted(focus_ids & {c["id"] for c in cal_cases + test_cases})
        if missing:
            print(f"Focus WARNING: not in decision pool: {missing}")
        if held:
            print(f"Focus WARNING: held out of train, not up-weighted: {held}")
        if focus_rows and weight > 1:
            train_cases = list(train_cases) + focus_rows * (weight - 1)
        print(
            f"Focus scope: {len(focus_rows)} case(s) ×{weight} — "
            f"{sorted(c['id'] for c in focus_rows)}; train pool size={len(train_cases)}"
        )

    random.seed(hooks.mission_seed(Path(args.save_dir)))
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    hooks.write_adapter_config(save_dir, args)

    optimizer = optim.Adam(learning_rate=args.learning_rate)
    best = {"brier": float("inf")}

    # Score frozen test. Cal is reserved for temperature fit (unused here).
    eval_cases = test_cases if test_cases else train_cases
    eval_cap = int(getattr(args, "eval_max_cases", 0) or 0)
    if eval_cap > 0 and len(eval_cases) > eval_cap:
        eval_cases = stratified_cap(eval_cases, eval_cap, seed=DECISION_SPLIT_SEED)
        print(
            f"Eval stratified cap {len(eval_cases)}/{len(test_cases) or len(eval_cases)} "
            f"(--eval-max-cases {eval_cap}); composition {format_source_counts(eval_cases)}"
        )
    print(f"Eval n: {len(eval_cases)} ({format_source_counts(eval_cases)})")
    write_split_manifest(
        save_dir,
        {"train": split["train"], "cal": cal_cases, "test": test_cases},
        seed=DECISION_SPLIT_SEED,
        eval_cases=eval_cases,
        blocked_holdout_ids=blocked,
    )

    print("\n--- Baseline readout (step 0) ---")
    model.eval()
    base_acc, base_brier = hooks.report_eval(
        model, tokenizer, eval_cases, args, "baseline",
    )
    print(f"Baseline readout accuracy {base_acc:.1%}, Brier {base_brier:.4f}")
    # Seed best/ from baseline Brier on fresh runs; never clobber an existing best/ on restart.
    seed_best, seeded_brier = should_seed_best_at_baseline(
        save_dir / "best", float(base_brier), lower_is_better=True
    )
    best["brier"] = float(seeded_brier if seeded_brier is not None else base_brier)
    if seed_best:
        hooks.save_final_adapter(model, save_dir / "best", args)
        save_best_score(save_dir / "best", best["brier"])
    else:
        print(f"Preserving existing best adapter at {save_dir / 'best'} (best_brier={best['brier']:.4f})")

    stages = [1, 2] if args.stage == "both" else [int(args.stage)]
    ref_snap = None
    for stage in stages:
        if stage == 2:
            ref_snap = hooks.snapshot_trainable(model)
            stage1_dir = save_dir / "stage1"
            hooks.save_final_adapter(model, stage1_dir, args)
            print(f"Stage-1 anchor saved → {stage1_dir}")
        hooks.train_stage(
            args, model, tokenizer, optimizer,
            train_cases, eval_cases, stage, ref_snap, best,
        )

    hooks.save_final_adapter(model, save_dir, args)
    print("\n=== Final readout ===")
    model.eval()
    hooks.report_eval(model, tokenizer, eval_cases, args, "final")
    if best["brier"] < float("inf"):
        save_best_score(save_dir / "best", best["brier"])
        print(f"Best Brier during training: {best['brier']:.4f}")
    _fit_and_report_temperature(
        args, hooks, model, tokenizer, cal_cases, eval_cases, save_dir,
    )
    _report_stress_slices(args, hooks, model, tokenizer, eval_cases)
    print("Done.")


def _report_stress_slices(args, hooks, model, tokenizer, test_cases) -> None:
    """Eval-only stress diagnostics. Does not change the mission gate."""
    if not test_cases:
        return
    slices = build_stress_slices(test_cases)
    print("\n=== Stress slices (eval only) ===")
    for name, rows in slices.items():
        acc, brier = hooks.report_eval(
            model, tokenizer, rows, args, f"stress {name}",
        )
        # Diagnostic line. Mission gate stays the post-T test Brier/ECE/NLL.
        print(
            f"Stress {name}: Brier {brier:.4f} accuracy {acc:.1%} n={len(rows)}"
        )
        if brier > 1.0 or acc < 0.5:
            print(
                f"Stress warning: {name} collapsed "
                f"(Brier {brier:.4f}, accuracy {acc:.1%})"
            )



# Per-source T needs enough cal rows that a one-parameter NLL fit is not noise.
_MIN_CAL_FOR_SLICE_T = 30


def _row_temperature(row: dict, global_t: float, slice_t: dict) -> float:
    return float(slice_t.get(row.get("source") or "unknown", global_t))


def _score_rows(rows: list[dict], global_t: float, slice_t: dict, prediction_matches=None) -> dict:
    correct = 0
    brier_sum = 0.0
    nll_sum = 0.0
    confidences: list[float] = []
    hits: list[float] = []
    for row in rows:
        t = _row_temperature(row, global_t, slice_t)
        u = apply_temperature(row["logits"], t)
        u1 = apply_temperature(row["logits"], 1.0)
        pred = max(range(len(u)), key=lambda i: u[i]) if u else 0
        pred1 = max(range(len(u1)), key=lambda i: u1[i]) if u1 else 0
        if pred != pred1:
            raise RuntimeError(
                f"temperature changed argmax for {row.get('id')}: T={t} "
                f"{pred1} -> {pred}"
            )
        y = int(row["y"])
        brier_sum += standard_brier(u, y)
        nll_sum += nll_score(u, y)
        options = row.get("options") or []
        case = row.get("case") or {}
        hit = 0.0
        if options and 0 <= pred < len(options):
            predicted = options[pred]
            if prediction_matches is not None:
                hit = 1.0 if prediction_matches(case, predicted) else 0.0
            else:
                hit = 1.0 if pred == y else 0.0
        if hit:
            correct += 1
        confidences.append(max(u) if u else 0.0)
        hits.append(hit)
    n = len(rows)
    if n == 0:
        return {"acc": 0.0, "brier": 1.0, "ece": 1.0, "nll": 20.0, "n": 0}
    return {
        "acc": correct / n,
        "brier": brier_sum / n,
        "ece": expected_calibration_error(confidences, hits),
        "nll": nll_sum / n,
        "n": n,
    }


def _stamp_temperature(save_dir: Path, payload: dict) -> None:
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    for folder in (save_dir, save_dir / "best"):
        if not folder.is_dir():
            continue
        (folder / "decision_temperature.json").write_text(text)
        cfg_path = folder / "adapter_config.json"
        if cfg_path.is_file():
            cfg = json.loads(cfg_path.read_text())
            cfg["decision_temperature"] = payload
            cfg_path.write_text(json.dumps(cfg, indent=2, sort_keys=True) + "\n")


def _fit_and_report_temperature(args, hooks, model, tokenizer, cal_cases, test_cases, save_dir: Path) -> None:
    """Fit T on cal only, then score frozen test. Mid-run best/ stays uncalibrated."""
    collect = getattr(hooks, "collect_readout_rows", None)
    if collect is None or not cal_cases or not test_cases:
        print("Temperature: skipped (no cal/test rows or collector)")
        return
    best_weights = save_dir / "best" / "adapters.safetensors"
    if best_weights.is_file():
        warm_start_lora(model, save_dir / "best", strict=False, allow_missing=False)
        print(f"Temperature fit uses best/ adapter at {save_dir / 'best'}")
    empty = bool(getattr(args, "empty_rationale", False))
    cal_rows = collect(
        model, tokenizer, cal_cases,
        args.score, args.max_seq_len, args.eval_max_tokens,
        empty_rationale=empty,
    )
    test_rows = collect(
        model, tokenizer, test_cases,
        args.score, args.max_seq_len, args.eval_max_tokens,
        empty_rationale=empty,
    )
    cal_ids = {r.get("id") for r in cal_rows}
    test_ids = {r.get("id") for r in test_rows}
    if cal_ids & test_ids:
        raise RuntimeError("temperature fit saw overlapping cal/test ids")
    global_t = fit_temperature(
        [r["logits"] for r in cal_rows],
        [r["y"] for r in cal_rows],
    )
    slice_t: dict[str, float] = {}
    by_source: dict[str, list[dict]] = {}
    for row in cal_rows:
        by_source.setdefault(row.get("source") or "unknown", []).append(row)
    for source, rows in sorted(by_source.items()):
        if len(rows) >= _MIN_CAL_FOR_SLICE_T:
            slice_t[source] = fit_temperature(
                [r["logits"] for r in rows],
                [r["y"] for r in rows],
            )
    scored = _score_rows(
        test_rows, global_t, slice_t,
        prediction_matches=getattr(hooks, "prediction_matches", None),
    )
    print(f"Temperature: {global_t:.4f}")
    if slice_t:
        detail = ", ".join(f"{k}={v:.4f}" for k, v in slice_t.items())
        print(f"Temperature slices: {detail}")
    n_pass = round(scored["acc"] * scored["n"])
    print(f"Pass rate: {scored['acc']:.1%} ({n_pass}/{scored['n']})")
    print(f"Brier: {scored['brier']:.4f} (post-T test)")
    print(f"ECE: {scored['ece']:.4f} (post-T test)")
    print(f"NLL: {scored['nll']:.4f} (post-T test)")
    _stamp_temperature(
        save_dir,
        {
            "temperature": global_t,
            "slice_temperature": slice_t,
            "fit_split": "cal",
            "n_cal": len(cal_rows),
            "n_test": len(test_rows),
        },
    )


