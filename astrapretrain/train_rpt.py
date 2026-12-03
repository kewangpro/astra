"""Reinforcement pre-training: GRPO on corpus prefixes.

Each step samples a group of think-then-predict traces for one prefix and
scores them with the platform prefix-match reward. Flat groups are skipped.
Mixed 0/1 groups update LoRA with ``grpo_loss_single``. Routing GRPO is not
used — the label is the corpus itself.
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

from astrarl.grpo_math import grpo_loss_single, ref_log_prob
from astrarl.mlx_grpo_step import collect_group
from astrapretrain.prefix_reward import extract_prediction, pieces_from_token_ids, prefix_match_reward

_PACKAGED_SMOKE = Path(__file__).resolve().parent / "data" / "rpt_smoke.jsonl"


def build_rpt_prompt(context: str) -> str:
    return (
        "Continue the document. Think briefly, then put only the next span "
        "on its own line after PREDICTION:.\n\n"
        f"Context:\n{context}\n\n"
        "PREDICTION:"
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


def resolve_data_path(path: str | None) -> Path:
    raw = (path or "").strip()
    if raw:
        candidate = Path(raw).expanduser()
        if candidate.is_file():
            return candidate
    if _PACKAGED_SMOKE.is_file():
        return _PACKAGED_SMOKE
    raise FileNotFoundError(
        f"RPT corpus not found: {raw or _PACKAGED_SMOKE}"
    )


def build_prefix_cases(
    rows: Sequence[dict],
    *,
    min_context_chars: int = 24,
    continuation_chars: int = 24,
    tokenizer: Any = None,
) -> list[dict]:
    """Cut each ``{"text"}`` row into a context and a ground-truth continuation."""
    cases: list[dict] = []
    for i, row in enumerate(rows):
        text = row["text"]
        if len(text) < min_context_chars + 4:
            continue
        cut = max(min_context_chars, len(text) // 2)
        cut = min(cut, len(text) - 1)
        continuation = text[cut:cut + continuation_chars]
        if not continuation:
            continue
        case: dict[str, Any] = {
            "id": f"p{i}",
            "context": text[:cut],
            "continuation": continuation,
        }
        if tokenizer is not None:
            ids = list(tokenizer.encode(continuation))
            case["token_pieces"] = pieces_from_token_ids(ids, tokenizer.decode)
            case["continuation"] = "".join(case["token_pieces"])
        cases.append(case)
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


class _ModelRollout:
    """Greedy-or-sample generate via mlx_lm, matching collect_group's API."""

    def __init__(self, model: Any, tokenizer: Any):
        self.model = model
        self.tokenizer = tokenizer

    def generate(self, prompt: str, *, n: int, temperature: float, max_tokens: int) -> list[str]:
        from mlx_lm import generate as mlx_generate

        outs: list[str] = []
        for _ in range(int(n)):
            temp = float(temperature)
            text = mlx_generate(
                self.model,
                self.tokenizer,
                prompt=prompt,
                max_tokens=int(max_tokens),
                temp=temp if temp > 0 else 0.0,
            )
            outs.append(text if isinstance(text, str) else str(text))
        return outs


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


def run_rpt_train(args: Any) -> None:
    """LoRA GRPO over prefix cases. Prints the goal-metric lines the tail parses."""
    import mlx.core as mx
    import mlx.optimizers as optim

    data_path = resolve_data_path(getattr(args, "data", None) or getattr(args, "dataset_path", None))
    model, tokenizer = _load_model(args)
    rows = load_text_rows(data_path)
    cases = build_prefix_cases(
        rows,
        min_context_chars=int(getattr(args, "min_context_chars", 24)),
        continuation_chars=int(getattr(args, "continuation_chars", 24)),
        tokenizer=tokenizer,
    )
    if not cases:
        raise SystemExit(f"no prefix cases in {data_path}")
    train_cases, heldout = _holdout(cases, float(getattr(args, "val_split", 0.25)))
    plugin = PrefixRewardPlugin()
    rollout = _ModelRollout(model, tokenizer)
    steps_per_eval = int(getattr(args, "steps_per_eval", 1))
    print(f"Eval every {steps_per_eval} steps", flush=True)

    optimizer = optim.Adam(learning_rate=float(getattr(args, "learning_rate", 1e-5)))
    k = int(getattr(args, "num_generations", 2))
    temperature = float(getattr(args, "temp", 0.8))
    max_tokens = int(getattr(args, "max_tokens", 32))
    iters = int(getattr(args, "iters", 1))
    save_dir = Path(getattr(args, "save_dir", "checkpoints"))
    reward_ema = 0.0
    rng = random.Random(int(getattr(args, "seed", 0)))

    def _eval(tag: str) -> None:
        hits, total = eval_prefix_cases(
            rollout, plugin, heldout, max_tokens=int(getattr(args, "eval_max_tokens", max_tokens)),
        )
        print(format_reward_rate(hits, total), flush=True)
        print(f"{tag} reward_rate={hits}/{total}", flush=True)

    for step in range(1, iters + 1):
        case = rng.choice(train_cases)
        result = rpt_group_step(
            rollout=rollout,
            plugin=plugin,
            case=case,
            k=k,
            temperature=temperature,
            max_tokens=max_tokens,
            reward_ema=reward_ema,
            model=model,
            tokenize_prompt=lambda text, tok=tokenizer: list(tok.encode(text)),
            tokenize_completion=lambda text, tok=tokenizer: list(tok.encode(text)),
            old_log_prob_fn=ref_log_prob,
            dynamic_sample_retries=int(getattr(args, "dynamic_sample_retries", 1)),
        )
        reward_ema = result.reward_ema
        if not result.skipped and result.losses:
            for item in result.losses:
                if isinstance(item, tuple) and item:
                    mx.eval(item[0])
            # Old log-probs are frozen Python floats so the optimizer trace
            # only differentiates the new policy.
            prompt_ids = list(tokenizer.encode(plugin.build_prompt(case)))
            triples: list[tuple[list[int], float, float]] = []
            for comp, adv in zip(result.group.completions, result.group.advantages):
                comp_ids = list(tokenizer.encode(comp))
                if not comp_ids:
                    continue
                old = float(ref_log_prob(model, prompt_ids, comp_ids))
                triples.append((comp_ids, float(adv), old))

            def loss_fn(m, _prompt_ids=prompt_ids, _triples=triples):
                total = mx.array(0.0)
                ntok = 0
                for comp_ids, adv, old in _triples:
                    loss, nt = grpo_loss_single(
                        m, _prompt_ids, comp_ids, adv, old, 0.2, 0.2,
                    )
                    total = total + loss
                    ntok += int(nt)
                return total / max(ntok, 1)

            grad_fn = mx.value_and_grad(loss_fn)
            loss, grads = grad_fn(model)
            optimizer.update(model, grads)
            mx.eval(model.parameters(), optimizer.state, loss)
            shown = float(loss)
            print(
                f"Step {step}/{iters} | loss={shown:.4f} | "
                f"rewards={list(result.group.rewards)}",
                flush=True,
            )
        else:
            print(
                f"Step {step}/{iters} | skipped | rewards={list(result.group.rewards)}",
                flush=True,
            )
        if steps_per_eval > 0 and step % steps_per_eval == 0:
            _eval(f"Iter {step}")

    from astratune.lora_io import save_lora_checkpoint, write_adapter_config

    save_dir.mkdir(parents=True, exist_ok=True)
    save_lora_checkpoint(model, save_dir)
    best = save_dir / "best"
    save_lora_checkpoint(model, best)
    write_adapter_config(
        save_dir,
        model=str(getattr(args, "model", "")),
        num_layers=int(args.num_layers),
        rank=int(args.lora_rank),
        dropout=float(args.lora_dropout),
        scale=float(args.lora_scale),
    )
    write_adapter_config(
        best,
        model=str(getattr(args, "model", "")),
        num_layers=int(args.num_layers),
        rank=int(args.lora_rank),
        dropout=float(args.lora_dropout),
        scale=float(args.lora_scale),
    )
    _eval("Final")
