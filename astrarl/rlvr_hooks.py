"""Platform RLVR hooks for ``mlx_grpo_generic`` when no product plugin is bound.

Reads AstraData ``rlvr.jsonl`` rows (``question`` / ``prompt``,
``expected_answer``, ``verifier``) and scores completions with an
equivalence-match verifier. Unknown verifier tags fail closed.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Optional

from astrarl.train_grpo_generic import load_jsonl_cases

EQUIVALENCE_TAGS = frozenset({"exact_match", "exact", "em"})
DEFAULT_EVAL_MAX_CASES = 256


class RlvrRewardPlugin:
    """``RewardPlugin`` that scores one RLVR row with its verifier tag."""

    def build_prompt(self, case: dict) -> str:
        return str(case.get("prompt") or case.get("question") or "").strip()

    def score(self, completion: str, case: dict) -> float:
        require_equivalence_tag(case)
        gold = str(case.get("expected_answer") or "").strip()
        if not gold:
            return 0.0
        return 1.0 if answers_equivalent(completion, gold) else 0.0


def normalize_verifier_tag(raw: Any) -> str:
    return str(raw or "").strip().lower()


def require_equivalence_tag(case: dict) -> str:
    """Return the verifier tag, or raise if it is not an equivalence-match tag."""
    tag = normalize_verifier_tag(case.get("verifier") or "exact_match")
    parts = [p.strip() for p in tag.split(",") if p.strip()]
    if not parts or any(p not in EQUIVALENCE_TAGS for p in parts):
        case_id = case.get("id") or case.get("question") or case.get("prompt") or "?"
        raise ValueError(
            f"unsupported RLVR verifier {tag!r} for case {case_id!r}; "
            f"platform scorer accepts {sorted(EQUIVALENCE_TAGS)}"
        )
    return tag


def answers_equivalent(completion: str, gold: str) -> bool:
    """True when the stripped completion, or its last non-empty line, equals gold."""
    want = (gold or "").strip()
    got = (completion or "").strip()
    if not want:
        return False
    if got == want:
        return True
    lines = [ln.strip() for ln in got.splitlines() if ln.strip()]
    return bool(lines) and lines[-1] == want


def resolve_dataset_path(args: Any) -> Path:
    raw = str(getattr(args, "dataset_path", "") or "").strip()
    if not raw:
        raise SystemExit("rlvr: --dataset-path is required")
    path = Path(raw)
    if not path.is_absolute():
        path = Path.cwd() / path
    return path


def load_cases(args: Any) -> list[dict[str, Any]]:
    path = resolve_dataset_path(args)
    if not path.is_file():
        raise SystemExit(f"rlvr: dataset not found: {path}")
    rows = load_jsonl_cases(path)
    if not rows:
        raise SystemExit(f"rlvr: empty case list: {path}")
    for row in rows:
        require_equivalence_tag(row)
        if not str(row.get("expected_answer") or "").strip():
            raise SystemExit(f"rlvr: case missing expected_answer in {path}")
        if not str(row.get("prompt") or row.get("question") or "").strip():
            raise SystemExit(f"rlvr: case missing prompt in {path}")
    return rows


def make_reward_plugin(args: Any) -> RlvrRewardPlugin:
    return RlvrRewardPlugin()


def _cap_cases(cases: list[dict[str, Any]], cap: int) -> list[dict[str, Any]]:
    if cap <= 0 or len(cases) <= cap:
        return list(cases)
    return list(cases[:cap])


def score_completions(
    plugin: RlvrRewardPlugin,
    cases: list[dict[str, Any]],
    completions: list[str],
) -> dict[str, float]:
    if len(cases) != len(completions):
        raise ValueError("cases and completions length mismatch")
    if not cases:
        return {"mean_reward": 0.0, "pass_rate": 0.0}
    scores = [float(plugin.score(text, case)) for text, case in zip(completions, cases)]
    passed = sum(1 for s in scores if s >= 1.0)
    return {
        "mean_reward": sum(scores) / len(scores),
        "pass_rate": passed / len(scores),
    }


def maybe_eval(
    model: Any,
    tokenizer: Any,
    args: Any,
    step: int,
    *,
    generate_fn: Optional[Callable[..., str]] = None,
) -> dict[str, float]:
    """Score eval cases with the same verifier used for the GRPO group reward."""
    cases = _cap_cases(load_cases(args), int(getattr(args, "eval_max_cases", DEFAULT_EVAL_MAX_CASES) or 0))
    plugin = make_reward_plugin(args)
    max_tokens = int(getattr(args, "eval_max_tokens", 256) or 256)
    completions: list[str] = []
    for case in cases:
        prompt = plugin.build_prompt(case)
        try:
            if generate_fn is not None:
                text = generate_fn(model, tokenizer, prompt, max_tokens)
            else:
                text = _greedy_generate(model, tokenizer, prompt, max_tokens)
        except Exception:
            text = ""
        completions.append((text or "").strip())
    metrics = score_completions(plugin, cases, completions)
    passed = int(round(metrics["pass_rate"] * len(cases)))
    label = "Baseline" if step == 0 else "Pass rate"
    print(
        f"{label}: {metrics['pass_rate']:.1%} ({passed}/{len(cases)})  "
        f"[rlvr mean_reward={metrics['mean_reward']:.3f}]"
    )
    return metrics


def _greedy_generate(model: Any, tokenizer: Any, prompt: str, max_tokens: int) -> str:
    import mlx.core as mx
    from mlx_lm.generate import generate as mlx_generate
    from mlx_lm.sample_utils import make_sampler

    text = mlx_generate(
        model,
        tokenizer,
        prompt=prompt,
        max_tokens=max_tokens,
        sampler=make_sampler(temp=0.0),
        verbose=False,
    )
    mx.clear_cache()
    return text or ""


def mlx_load(model_id: str) -> tuple[Any, Any]:
    from mlx_lm import load

    return load(model_id)


def apply_lora(model: Any, num_layers: int, *, rank: int, dropout: float = 0.0, scale: float = 20.0) -> dict:
    from astratune.lora_io import apply_lora as _apply

    return _apply(model, num_layers, rank=rank, dropout=dropout, scale=scale)


def warm_start_lora(model: Any, adapter: Any, *, strict: bool = False) -> Any:
    from astratune.lora_io import warm_start_lora as _warm

    return _warm(model, adapter, strict=strict)


def write_adapter_config(save_dir: Any, args: Any) -> None:
    from astratune.lora_io import write_adapter_config as _write

    _write(
        save_dir,
        model=str(getattr(args, "model", "") or ""),
        num_layers=int(getattr(args, "num_layers", 0) or 0),
        rank=int(getattr(args, "lora_rank", 8) or 8),
        dropout=float(getattr(args, "lora_dropout", 0.0) or 0.0),
        scale=float(getattr(args, "lora_scale", 20.0) or 20.0),
    )


def save_final_adapter(model: Any, save_dir: Any, args: Any = None) -> Any:
    from astratune.lora_io import save_final_adapter as _save

    args = args or SimpleNamespace()
    return _save(
        model,
        save_dir,
        model_id=str(getattr(args, "model", "") or ""),
        num_layers=int(getattr(args, "num_layers", 0) or 0),
        rank=int(getattr(args, "lora_rank", 8) or 8),
        dropout=float(getattr(args, "lora_dropout", 0.0) or 0.0),
        scale=float(getattr(args, "lora_scale", 20.0) or 20.0),
    )


def save_checkpoint(model: Any, save_dir: Any, step: int) -> Any:
    from astratune.lora_io import save_lora_checkpoint

    return save_lora_checkpoint(model, save_dir, step=step)


def tokenize_prompt(tokenizer: Any, prompt_str: str) -> list[int]:
    return list(tokenizer.encode(prompt_str))


def tokenize_completion(tokenizer: Any, completion_text: str) -> list[int]:
    text = (completion_text or "").strip()
    return list(tokenizer.encode(text, add_special_tokens=False))


def make_hooks() -> SimpleNamespace:
    from astratune.lora_io import install_trainable, snapshot_trainable

    return SimpleNamespace(
        mlx_load=mlx_load,
        apply_lora=apply_lora,
        warm_start_lora=warm_start_lora,
        write_adapter_config=write_adapter_config,
        save_final_adapter=save_final_adapter,
        save_checkpoint=save_checkpoint,
        tokenize_prompt=tokenize_prompt,
        tokenize_completion=tokenize_completion,
        make_reward_plugin=make_reward_plugin,
        load_cases=load_cases,
        maybe_eval=maybe_eval,
        snapshot_trainable=snapshot_trainable,
        install_trainable=install_trainable,
    )


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m astrarl.cli grpo_generic")
    p.add_argument("--model", default="mlx-community/gemma-3-1b-it-4bit")
    p.add_argument("--adapter", default="")
    p.add_argument("--no-warmstart", dest="no_warmstart", action="store_true")
    p.add_argument("--save-dir", dest="save_dir", default="adapters/rlvr_grpo")
    p.add_argument("--num-layers", dest="num_layers", type=int, default=4)
    p.add_argument("--lora-rank", dest="lora_rank", type=int, default=8)
    p.add_argument("--lora-dropout", dest="lora_dropout", type=float, default=0.0)
    p.add_argument("--lora-scale", dest="lora_scale", type=float, default=20.0)
    p.add_argument("--iters", type=int, default=2)
    p.add_argument("--num-generations", dest="num_generations", type=int, default=2)
    p.add_argument("--temp", type=float, default=0.8)
    p.add_argument("--max-tokens", dest="max_tokens", type=int, default=64)
    p.add_argument("--eval-max-tokens", dest="eval_max_tokens", type=int, default=256)
    p.add_argument("--eval-max-cases", dest="eval_max_cases", type=int, default=DEFAULT_EVAL_MAX_CASES)
    p.add_argument("--learning-rate", dest="learning_rate", type=float, default=1e-6)
    p.add_argument("--clip-epsilon", dest="clip_epsilon", type=float, default=0.1)
    p.add_argument("--clip-epsilon-low", dest="clip_epsilon_low", type=float, default=None)
    p.add_argument("--clip-epsilon-high", dest="clip_epsilon_high", type=float, default=None)
    p.add_argument("--dynamic-sample-retries", dest="dynamic_sample_retries", type=int, default=0)
    p.add_argument("--rollout-backend", dest="rollout_backend", default="mlx")
    p.add_argument("--rollout-base-url", dest="rollout_base_url", default="")
    p.add_argument("--rollout-api-key", dest="rollout_api_key", default="")
    p.add_argument("--rollout-model", dest="rollout_model", default="default")
    p.add_argument("--max-grad-norm", dest="max_grad_norm", type=float, default=1.0)
    p.add_argument("--baseline-mode", dest="baseline_mode", default="group_mean")
    p.add_argument("--prompts-per-step", dest="prompts_per_step", type=int, default=1)
    p.add_argument("--ppo-epochs", dest="ppo_epochs", type=int, default=1)
    p.add_argument("--kl-beta", dest="kl_beta", type=float, default=0.0)
    p.add_argument("--async-overlap", dest="async_overlap", action="store_true")
    p.add_argument("--steps-per-report", dest="steps_per_report", type=int, default=1)
    p.add_argument("--steps-per-eval", dest="steps_per_eval", type=int, default=2)
    p.add_argument("--save-every", dest="save_every", type=int, default=2)
    p.add_argument("--dataset-path", dest="dataset_path", default="")
    p.add_argument("--path-verify", dest="path_verify", action="store_true")
    p.add_argument("--emit-reward-ladder", dest="emit_reward_ladder", action="store_true")
    p.add_argument("--report-window-steps", dest="report_window_steps", type=int, default=None)
    return p


def parse_args(rest: list[str]) -> argparse.Namespace:
    return build_argparser().parse_args(rest)
