"""Reinforcement pre-training: GRPO on corpus prefixes (arXiv:2506.08007).

Each step samples a group of think-then-predict traces for one or more high-
value corpus prefixes and scores them with the platform byte-level token-
boundary prefix-match reward. Flat groups are skipped via DAPO-lite dynamic
sampling. Mixed 0/1 groups update LoRA with ``nn.value_and_grad`` and
per-completion gradient accumulation using ``grpo_loss_single``.
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

from astrarl.grpo_math import grpo_loss_single, ref_log_prob
from astrarl.mlx_grpo_step import collect_group
from astrarl.rollout import make_rollout_backend, resolve_clip_epsilons
from astrapretrain.entropy_filter import build_entropy_filtered_cases
from astrapretrain.prefix_reward import (
    encode_no_special,
    extract_prediction,
    pieces_from_token_ids,
    prefix_match_reward,
)

_PACKAGED_SMOKE = Path(__file__).resolve().parent / "data" / "rpt_smoke.jsonl"


def build_rpt_prompt(context: str) -> str:
    """Think-then-predict prompt for next-span reinforcement pre-training."""
    return (
        "You are predicting the exact next tokens that continue the document below.\n"
        "First reason step by step inside <think>...</think>, then write the exact "
        "next continuation (including any leading space) inside "
        "<prediction>...</prediction>.\n\n"
        f"Context:\n{context}\n\n"
        "<think>\n"
    )


class PrefixRewardPlugin:
    """Platform reward. Product plugins do not supply an oracle."""

    def build_prompt(self, case: dict) -> str:
        return build_rpt_prompt(case.get("context") or "")

    def score(self, completion: str, case: dict) -> float:
        pred = extract_prediction(completion)
        return prefix_match_reward(
            pred,
            case.get("continuation") or "",
            case.get("token_pieces"),
        )


def load_text_rows(path: str | Path) -> list[dict]:
    rows: list[dict] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            text = row.get("text")
            if isinstance(text, str) and text.strip():
                rows.append({"text": text})
    return rows


def _resolve_astradata_corpus(
    ref: str,
    *,
    dataset_rev: Optional[int] = None,
    data_root: Optional[str | Path] = None,
) -> Path:
    from astradata.registry import ensure_dataset, parse_ref

    ds_id, parsed_rev = parse_ref(ref)
    rev = int(dataset_rev) if (dataset_rev is not None and "@" not in ref) else parsed_rev
    handle = ensure_dataset(ds_id, rev, data_root=data_root or None)
    corpus_file = str(handle.meta.get("corpus_file") or "corpus.jsonl")
    corpus_path = handle.path(corpus_file)
    if not corpus_path.is_file():
        raise FileNotFoundError(f"AstraData corpus file missing: {corpus_path}")
    return corpus_path


def resolve_data_path(
    path: str | None,
    *,
    dataset_id: str | None = None,
    dataset_rev: int = 1,
    data_root: str | Path | None = None,
) -> Path:
    """Resolve an RPT corpus path strictly (no silent fallback on missing custom paths).

    - ``astradata:<dataset_id>[@<rev>]`` resolves/materializes via AstraData.
    - Explicit existing file paths are returned as-is.
    - Empty ``path`` with ``dataset_id`` resolves/materializes via AstraData.
    - Only empty ``path`` (with no ``dataset_id``) or the literal smoke token
      ``rpt_smoke.jsonl`` resolves to the packaged smoke corpus.
    - Any other missing path raises ``FileNotFoundError``.
    """
    raw = (path or "").strip()
    if raw.startswith("astradata:"):
        ref = raw[len("astradata:"):].strip()
        return _resolve_astradata_corpus(ref, data_root=data_root)
    if raw:
        candidate = Path(raw).expanduser()
        if candidate.is_file():
            return candidate
        if raw == _PACKAGED_SMOKE.name and _PACKAGED_SMOKE.is_file():
            return _PACKAGED_SMOKE
        raise FileNotFoundError(
            f"RPT corpus not found: {raw} "
            "(pass an existing JSONL path, --dataset-id rpt_gsm8k, or omit --data for the smoke corpus)"
        )
    ds_id = (dataset_id or "").strip()
    if ds_id:
        return _resolve_astradata_corpus(
            ds_id, dataset_rev=dataset_rev, data_root=data_root,
        )
    if _PACKAGED_SMOKE.is_file():
        return _PACKAGED_SMOKE
    raise FileNotFoundError(f"RPT corpus not found: {_PACKAGED_SMOKE}")


def _snap_char_boundary(text: str, cut: int, lo: int, hi: int) -> int:
    """Snap a character offset to a nearby whitespace boundary to avoid mid-word cuts."""
    cut = max(lo, min(cut, hi))
    if cut >= len(text) or text[cut].isspace() or (cut > 0 and text[cut - 1].isspace()):
        return cut
    for delta in range(1, max(cut - lo, hi - cut) + 1):
        right = cut + delta
        if right <= hi and (text[right].isspace() or text[right - 1].isspace()):
            return right
        left = cut - delta
        if left >= lo and (text[left].isspace() or (left > 0 and text[left - 1].isspace())):
            return left
    return cut


def _evenly_spaced_positions(lo: int, hi: int, count: int) -> list[int]:
    """Return up to ``count`` distinct sorted indices in ``[lo, hi]``."""
    if hi < lo:
        return []
    n = max(1, int(count))
    if n == 1:
        return [(lo + hi) // 2]
    span = hi - lo
    if span == 0:
        return [lo]
    positions = sorted({lo + round(i * span / (n - 1)) for i in range(n)})
    return positions


def build_prefix_cases(
    rows: Sequence[dict],
    *,
    min_context_chars: int = 24,
    continuation_chars: int = 24,
    tokenizer: Any = None,
    positions_per_doc: int = 1,
    min_prefix_tokens: int = 4,
    continuation_tokens: int = 8,
) -> list[dict]:
    """Cut each ``{"text"}`` row into token-boundary (or word-boundary) prefix cases.

    When ``tokenizer`` is supplied, the full document is encoded once with
    ``add_special_tokens=False`` and sliced strictly at token boundaries so
    ``token_pieces`` never contain spurious BOS tokens or mid-word cuts.
    """
    cases: list[dict] = []
    n_pos = max(1, int(positions_per_doc))
    for i, row in enumerate(rows):
        text = row["text"]
        if tokenizer is not None:
            all_ids = encode_no_special(tokenizer, text)
            min_tok = max(1, int(min_prefix_tokens))
            if len(all_ids) <= min_tok:
                continue
            hi = len(all_ids) - 1
            cuts = _evenly_spaced_positions(min_tok, hi, n_pos)
            span = max(1, int(continuation_tokens))
            for pos in cuts:
                cont_ids = all_ids[pos : pos + span]
                if not cont_ids:
                    continue
                pieces = pieces_from_token_ids(cont_ids, tokenizer.decode)
                continuation = "".join(pieces)
                if not continuation:
                    continue
                context = tokenizer.decode(all_ids[:pos])
                if len(context) < min(int(min_context_chars), len(text) // 2):
                    continue
                cid = f"p{i}" if n_pos == 1 else f"p{i}_t{pos}"
                cases.append({
                    "id": cid,
                    "context": context,
                    "continuation": continuation,
                    "token_pieces": pieces,
                    "token_index": int(pos),
                })
            continue

        if len(text) < int(min_context_chars) + 4:
            continue
        lo = max(1, int(min_context_chars))
        hi = len(text) - 2
        if hi < lo:
            continue
        raw_cuts = _evenly_spaced_positions(lo, hi, n_pos)
        seen_cuts: set[int] = set()
        for raw_cut in raw_cuts:
            cut = _snap_char_boundary(text, raw_cut, lo, hi)
            if cut in seen_cuts:
                continue
            seen_cuts.add(cut)
            continuation = text[cut : cut + int(continuation_chars)]
            if not continuation:
                continue
            cid = f"p{i}" if n_pos == 1 else f"p{i}_c{cut}"
            cases.append({
                "id": cid,
                "context": text[:cut],
                "continuation": continuation,
            })
    return cases


@dataclass
class RptStepResult:
    skipped: bool
    group: Any
    reward_ema: float
    losses: list = field(default_factory=list)


def update_from_group(
    group: Any,
    *,
    model: Any,
    prompt_ids: list[int],
    tokenize_completion: Callable[[str], list[int]],
    loss_fn: Optional[Callable] = None,
    old_log_prob_fn: Optional[Callable] = None,
    clip_epsilon_low: float = 0.2,
    clip_epsilon_high: float = 0.2,
) -> list:
    """Apply GRPO on one group. Flat or skipped groups do not call ``loss_fn``."""
    if loss_fn is None:
        loss_fn = grpo_loss_single
    rewards = list(getattr(group, "rewards", []) or [])
    if getattr(group, "skipped", False) or not rewards:
        return []
    if len(set(float(r) for r in rewards)) <= 1:
        return []
    losses = []
    completions = list(group.completions)
    advantages = list(group.advantages)
    for comp, adv in zip(completions, advantages):
        comp_ids = list(tokenize_completion(comp))
        if not comp_ids:
            continue
        if old_log_prob_fn is not None:
            old = float(old_log_prob_fn(model, prompt_ids, comp_ids))
        else:
            old = 0.0
        losses.append(loss_fn(
            model, prompt_ids, comp_ids, float(adv), old,
            clip_epsilon_low, clip_epsilon_high,
        ))
    return losses


def rpt_group_step(
    *,
    rollout: Any,
    plugin: PrefixRewardPlugin,
    case: dict,
    k: int,
    temperature: float,
    max_tokens: int,
    reward_ema: float,
    model: Any = None,
    tokenize_prompt: Optional[Callable[[str], list[int]]] = None,
    tokenize_completion: Optional[Callable[[str], list[int]]] = None,
    loss_fn: Optional[Callable] = None,
    old_log_prob_fn: Optional[Callable] = None,
    clip_epsilon_low: float = 0.2,
    clip_epsilon_high: float = 0.2,
    dynamic_sample_retries: int = 1,
    ema_alpha: float = 0.1,
    baseline_mode: str = "group_mean",
) -> RptStepResult:
    """One prefix: ``collect_group``, then GRPO if the group is mixed."""
    group, ema = collect_group(
        rollout=rollout,
        plugin=plugin,
        case=case,
        k=k,
        temperature=temperature,
        max_tokens=max_tokens,
        reward_ema=reward_ema,
        ema_alpha=ema_alpha,
        dynamic_sample_retries=dynamic_sample_retries,
        baseline_mode=baseline_mode,
    )
    if group.skipped or tokenize_prompt is None or tokenize_completion is None:
        return RptStepResult(skipped=True, group=group, reward_ema=ema, losses=[])
    prompt_ids = list(tokenize_prompt(plugin.build_prompt(case)))
    losses = update_from_group(
        group,
        model=model,
        prompt_ids=prompt_ids,
        tokenize_completion=tokenize_completion,
        loss_fn=loss_fn,
        old_log_prob_fn=old_log_prob_fn,
        clip_epsilon_low=clip_epsilon_low,
        clip_epsilon_high=clip_epsilon_high,
    )
    skipped = group.skipped or not losses
    return RptStepResult(skipped=skipped, group=group, reward_ema=ema, losses=losses)


def reward_rate(rewards: Sequence[float]) -> tuple[int, int]:
    total = len(rewards)
    hits = sum(1 for r in rewards if float(r) >= 1.0)
    return hits, total


def format_reward_rate(hits: int, total: int) -> str:
    pct = (100.0 * hits / total) if total else 0.0
    return f"Reward rate: {pct:.1f}% ({hits}/{total})"


def eval_prefix_cases(
    rollout: Any,
    plugin: PrefixRewardPlugin,
    cases: Sequence[dict],
    *,
    max_tokens: int,
) -> tuple[int, int]:
    hits = 0
    total = 0
    for case in cases:
        comps = rollout.generate(
            plugin.build_prompt(case), n=1, temperature=0.0, max_tokens=max_tokens,
        )
        text = comps[0] if comps else ""
        score = plugin.score(text, case)
        total += 1
        if score >= 1.0:
            hits += 1
    return hits, total


def _load_model(args: Any):
    from mlx_lm import load

    from astratune.lora_io import apply_lora, warm_start_lora

    model, tokenizer = load(args.model)
    apply_lora(
        model,
        num_layers=int(args.num_layers),
        rank=int(args.lora_rank),
        dropout=float(args.lora_dropout),
        scale=float(args.lora_scale),
    )
    adapter = getattr(args, "adapter", None) or ""
    if adapter and not getattr(args, "no_adapter", False):
        warm_start_lora(model, adapter)
    return model, tokenizer


def _holdout(cases: list[dict], val_split: float) -> tuple[list[dict], list[dict]]:
    if len(cases) < 2 or val_split <= 0:
        return cases, list(cases[:1])
    n_val = max(1, int(round(len(cases) * val_split)))
    n_val = min(n_val, len(cases) - 1)
    return cases[:-n_val], cases[-n_val:]


def _build_training_cases(
    rows: Sequence[dict],
    *,
    args: Any,
    model: Any,
    tokenizer: Any,
) -> list[dict]:
    """Select corpus prefixes — via proxy entropy filtering when enabled, else token slicing."""
    entropy_threshold = float(getattr(args, "entropy_threshold", 0.0) or 0.0)
    proxy_model_id = str(getattr(args, "proxy_model", "") or "").strip()
    positions_per_doc = int(getattr(args, "positions_per_doc", 1) or 1)
    cont_tokens = int(getattr(args, "continuation_tokens", 8) or 8)

    if entropy_threshold > 0.0 or proxy_model_id:
        use_self = (not proxy_model_id) or proxy_model_id.lower() == "self"
        proxy_model = model
        proxy_tok = tokenizer
        if not use_self:
            from mlx_lm import load as mlx_load

            proxy_model, proxy_tok = mlx_load(proxy_model_id)
        if hasattr(proxy_model, "eval"):
            proxy_model.eval()
        top_k = int(getattr(args, "entropy_top_k", 16) or 16)
        top_frac = getattr(args, "entropy_top_fraction", None)
        if top_frac is not None and float(top_frac) <= 0.0:
            top_frac = None
        cases = build_entropy_filtered_cases(
            rows,
            tokenizer=proxy_tok,
            proxy_model=proxy_model,
            top_k=top_k,
            min_entropy=entropy_threshold,
            top_fraction=top_frac,
            min_prefix_tokens=max(4, int(getattr(args, "min_prefix_tokens", 8) or 8)),
            continuation_tokens=cont_tokens,
            max_positions_per_doc=max(1, positions_per_doc),
            max_seq_length=int(getattr(args, "max_seq_length", 1024) or 1024),
        )
        if not use_self:
            del proxy_model
            try:
                import mlx.core as mx

                mx.clear_cache()
            except Exception:
                pass
        if cases:
            avg_h = sum(c.get("entropy", 0.0) for c in cases) / len(cases)
            print(
                f"Entropy filter: {len(cases)} high-entropy prefixes "
                f"(threshold={entropy_threshold:.2f}, top_k={top_k}, mean_H={avg_h:.2f})",
                flush=True,
            )
            return cases
        print(
            f"Entropy filter yielded 0 prefixes at threshold={entropy_threshold:.2f}; "
            "falling back to uniform token-boundary prefixes.",
            flush=True,
        )

    return build_prefix_cases(
        rows,
        min_context_chars=int(getattr(args, "min_context_chars", 24)),
        continuation_chars=int(getattr(args, "continuation_chars", 24)),
        tokenizer=tokenizer,
        positions_per_doc=positions_per_doc,
        min_prefix_tokens=int(getattr(args, "min_prefix_tokens", 4) or 4),
        continuation_tokens=cont_tokens,
    )


def _save_adapter_bundle(
    model: Any,
    target_dir: Path,
    args: Any,
    *,
    iteration: int,
    best_reward_rate: float,
) -> None:
    from astratune.lora_io import save_final_adapter

    save_final_adapter(
        model,
        target_dir,
        model_id=str(getattr(args, "model", "")),
        num_layers=int(args.num_layers),
        rank=int(args.lora_rank),
        dropout=float(args.lora_dropout),
        scale=float(args.lora_scale),
    )
    meta = {
        "iteration": int(iteration),
        "base_model": str(getattr(args, "model", "")),
        "task": "rpt",
        "best_reward_rate": float(best_reward_rate),
        "saved_at": datetime.now(timezone.utc).isoformat(),
    }
    (target_dir / "checkpoint_metadata.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8",
    )


def run_rpt_train(
    args: Any,
    *,
    model_loader: Optional[Callable[[Any], tuple[Any, Any]]] = None,
    rollout_factory: Optional[Callable[..., Any]] = None,
) -> dict[str, Any]:
    """LoRA GRPO over corpus prefixes. Prints the goal-metric lines the tail parses."""
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_map

    data_path = resolve_data_path(
        getattr(args, "data", None) or getattr(args, "dataset_path", None),
        dataset_id=getattr(args, "dataset_id", None),
        dataset_rev=int(getattr(args, "dataset_rev", 1) or 1),
        data_root=getattr(args, "data_root", None),
    )
    loader = model_loader or _load_model
    model, tokenizer = loader(args)
    rows = load_text_rows(data_path)
    cases = _build_training_cases(rows, args=args, model=model, tokenizer=tokenizer)
    if not cases:
        raise SystemExit(f"no prefix cases in {data_path}")
    train_cases, heldout = _holdout(cases, float(getattr(args, "val_split", 0.25)))
    plugin = PrefixRewardPlugin()

    rollout_kind = str(getattr(args, "rollout_backend", "mlx") or "mlx")
    if rollout_factory is not None:
        rollout = rollout_factory(model=model, tokenizer=tokenizer, args=args)
    else:
        rollout = make_rollout_backend(
            rollout_kind,
            model=model,
            tokenizer=tokenizer,
            base_url=str(getattr(args, "rollout_base_url", "") or ""),
            api_key=str(getattr(args, "rollout_api_key", "") or ""),
            openai_model=str(getattr(args, "rollout_model", "") or "default"),
        )

    eps_low, eps_high = resolve_clip_epsilons(
        float(getattr(args, "clip_epsilon", 0.2)),
        getattr(args, "clip_epsilon_low", None),
        getattr(args, "clip_epsilon_high", None),
    )
    steps_per_eval = int(getattr(args, "steps_per_eval", 1))
    print(f"Eval every {steps_per_eval} steps", flush=True)
    print(
        f"Starting MLX RPT training: model={getattr(args, 'model', '')} "
        f"iters={int(getattr(args, 'iters', 1))} K={int(getattr(args, 'num_generations', 2))} "
        f"prefixes_per_step={int(getattr(args, 'prefixes_per_step', 1))} "
        f"clip=[{eps_low}, {eps_high}] cases={len(train_cases)}/{len(heldout)}",
        flush=True,
    )

    optimizer = optim.Adam(learning_rate=float(getattr(args, "learning_rate", 1e-5)))
    loss_and_grad_fn = nn.value_and_grad(model, grpo_loss_single)

    k = int(getattr(args, "num_generations", 2))
    temperature = float(getattr(args, "temp", 0.8))
    max_tokens = int(getattr(args, "max_tokens", 32))
    eval_max_tokens = int(getattr(args, "eval_max_tokens", max_tokens))
    iters = int(getattr(args, "iters", 1))
    prefixes_per_step = max(1, int(getattr(args, "prefixes_per_step", 1)))
    max_grad_norm = float(getattr(args, "max_grad_norm", 1.0))
    dynamic_retries = int(getattr(args, "dynamic_sample_retries", 1))
    baseline_mode = str(getattr(args, "baseline_mode", "group_mean") or "group_mean")
    save_dir = Path(getattr(args, "save_dir", "checkpoints"))
    best_dir = save_dir / "best"
    save_dir.mkdir(parents=True, exist_ok=True)
    reward_ema = 0.0
    rng = random.Random(int(getattr(args, "seed", 0)))

    def _eval(tag: str) -> float:
        if hasattr(model, "eval"):
            model.eval()
        hits, total = eval_prefix_cases(
            rollout, plugin, heldout, max_tokens=eval_max_tokens,
        )
        rate = (hits / total) if total else 0.0
        print(format_reward_rate(hits, total), flush=True)
        print(f"{tag} reward_rate={hits}/{total}", flush=True)
        return rate

    from astratune.lora_io import save_best_score, should_seed_best_at_baseline

    # Step-0 baseline eval: seed best/ on fresh runs; never clobber an existing best/ on restart.
    base_rate = _eval("Baseline")
    seed_best, seeded_rate = should_seed_best_at_baseline(best_dir, float(base_rate))
    best_rate = float(seeded_rate if seeded_rate is not None else base_rate)
    best_step = 0
    if seed_best:
        _save_adapter_bundle(
            model, best_dir, args, iteration=0, best_reward_rate=best_rate,
        )
        save_best_score(best_dir, best_rate)

    updated_steps = 0
    skipped_steps = 0
    from astrarl.thinking_telemetry import ThinkingCollapseGuard
    think_guard = ThinkingCollapseGuard(label="rpt")

    for step in range(1, iters + 1):
        accumulated_grads = None
        total_loss_float = 0.0
        n_terms = 0
        step_rewards: list[float] = []
        step_completions: list[str] = []

        for _ in range(prefixes_per_step):
            case = rng.choice(train_cases)
            if hasattr(model, "eval"):
                model.eval()
            group, reward_ema = collect_group(
                rollout=rollout,
                plugin=plugin,
                case=case,
                k=k,
                temperature=temperature,
                max_tokens=max_tokens,
                reward_ema=reward_ema,
                dynamic_sample_retries=dynamic_retries,
                baseline_mode=baseline_mode,
            )
            step_rewards.extend(float(r) for r in group.rewards)
            step_completions.extend(list(group.completions))
            if group.skipped or len(set(float(r) for r in group.rewards)) <= 1:
                continue

            prompt_ids = encode_no_special(tokenizer, plugin.build_prompt(case))
            triples: list[tuple[list[int], float, float]] = []
            for comp, adv in zip(group.completions, group.advantages):
                comp_ids = encode_no_special(tokenizer, comp)
                if not comp_ids:
                    continue
                old_lp = float(ref_log_prob(model, prompt_ids, comp_ids))
                mx.clear_cache()
                triples.append((comp_ids, float(adv), old_lp))

            if not triples:
                continue

            if hasattr(model, "train"):
                model.train()
            for comp_ids, adv, old_lp in triples:
                (loss_i, _ntoks_i), grads_i = loss_and_grad_fn(
                    model, prompt_ids, comp_ids, adv, old_lp, eps_low, eps_high,
                )
                mx.eval(loss_i, grads_i)
                total_loss_float += float(loss_i)
                n_terms += 1
                if accumulated_grads is None:
                    accumulated_grads = grads_i
                else:
                    accumulated_grads = tree_map(
                        lambda a, g: a + g, accumulated_grads, grads_i,
                    )
                mx.clear_cache()

        if step_completions:
            think_guard.observe(step, step_completions)

        if accumulated_grads is not None and n_terms > 0:
            inv_n = 1.0 / n_terms
            accumulated_grads = tree_map(lambda g: g * inv_n, accumulated_grads)
            if max_grad_norm > 0.0:
                accumulated_grads, _ = optim.clip_grad_norm(
                    accumulated_grads, max_norm=max_grad_norm,
                )
            optimizer.update(model, accumulated_grads)
            mx.eval(model.parameters(), optimizer.state)
            mx.clear_cache()
            updated_steps += 1
            avg_loss = total_loss_float / n_terms
            print(
                f"Step {step}/{iters} | loss={avg_loss:.4f} | "
                f"rewards={step_rewards}",
                flush=True,
            )
        else:
            skipped_steps += 1
            print(
                f"Step {step}/{iters} | skipped | rewards={step_rewards}",
                flush=True,
            )

        if steps_per_eval > 0 and step % steps_per_eval == 0:
            rate = _eval(f"Iter {step}")
            if rate > best_rate:
                best_rate = rate
                best_step = step
                _save_adapter_bundle(
                    model, best_dir, args, iteration=step, best_reward_rate=best_rate,
                )
                save_best_score(best_dir, best_rate)

    final_rate = _eval("Final")
    if final_rate > best_rate:
        best_rate = final_rate
        best_step = iters
        _save_adapter_bundle(
            model, best_dir, args, iteration=iters, best_reward_rate=best_rate,
        )
        save_best_score(best_dir, best_rate)

    # Always write final weights to save_dir root (never clobbering best/).
    _save_adapter_bundle(
        model, save_dir, args, iteration=iters, best_reward_rate=best_rate,
    )
    try:
        from astrarl.experiment_manifest import build_criterion, maybe_write_from_args

        report_window = getattr(args, "report_window_steps", None)
        if report_window in (None, ""):
            report_window = int(iters)
        maybe_write_from_args(
            args,
            step_metrics={
                "best_reward_rate": best_rate,
                "best_step": best_step,
                "final_reward_rate": final_rate,
                "updated_steps": updated_steps,
                "skipped_steps": skipped_steps,
                "think_collapse_warnings": len(think_guard.warnings),
            },
            criterion=build_criterion(
                reward_schema="rpt_prefix_exact",
                report_window_steps=report_window,
                path_verify=bool(getattr(args, "path_verify", False)),
                oracle_id="rpt_prefix",
                strictness_rung="byte_exact",
            ),
            extra={"suite_id": "rpt_prefix", "report_window_steps": int(report_window)},
        )
    except Exception as exc:
        print(f"experiment_manifest skipped: {exc}")
    return {
        "best_reward_rate": best_rate,
        "best_step": best_step,
        "final_reward_rate": final_rate,
        "updated_steps": updated_steps,
        "skipped_steps": skipped_steps,
    }
