"""Shared MLX LoRA apply / warm-start / save helpers (AstraTune platform).

Used by AstraRL/AstraTune ``run_*`` loops and use-case hooks so adapter
I/O is not duplicated. Requires ``mlx`` / ``mlx_lm`` at call time (Mini finetune-env).
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Mapping, Optional, Union

_NUMBERED_CKPT_RE = re.compile(r"^(\d+)_adapters\.safetensors$")
_BEST_SCORE_FILENAME = "best_score.json"


def lora_config_dict(rank: int, dropout: float, scale: float) -> dict[str, float]:
    return {"rank": int(rank), "dropout": float(dropout), "scale": float(scale)}


def apply_lora(
    model: Any,
    num_layers: int,
    *,
    rank: int,
    dropout: float = 0.0,
    scale: float = 20.0,
) -> dict[str, float]:
    """Freeze base weights and apply LoRA via ``mlx_lm.tuner.utils.linear_to_lora_layers``.

    Freezing before attaching LoRA layers prevents unquantized LayerNorm /
    scalar weights from staying trainable and leaking into
    ``adapters.safetensors`` (strictly rejected by ``mlx-lm >= 0.32``).
    """
    from mlx_lm.tuner.utils import linear_to_lora_layers

    if hasattr(model, "freeze"):
        model.freeze()
    cfg = lora_config_dict(rank, dropout, scale)
    linear_to_lora_layers(model, int(num_layers), cfg)
    return cfg


def resolve_adapter_weights_path(adapter: Union[str, Path]) -> Path:
    """Accept a directory (…/best) or a direct ``.safetensors`` path."""
    p = Path(adapter)
    if p.is_dir():
        return p / "adapters.safetensors"
    return p


def warm_start_lora(
    model: Any,
    adapter: Union[str, Path, None],
    *,
    strict: bool = False,
    allow_missing: bool = True,
) -> Optional[Path]:
    """Load LoRA weights with ``strict=False`` (shape-tolerant warm-start).

    Returns the weights path loaded, or None if skipped (missing / cold start).
    When ``allow_missing`` is False, raises FileNotFoundError if weights absent.
    """
    if adapter is None or adapter == "" or str(adapter) in ("None", "none"):
        return None
    weights_path = resolve_adapter_weights_path(adapter)
    if not weights_path.exists():
        if allow_missing:
            return None
        raise FileNotFoundError(f"adapter weights not found: {weights_path}")
    model.load_weights(str(weights_path), strict=strict)
    return weights_path


def trainable_param_counts(model: Any) -> tuple[int, int]:
    """Return ``(n_trainable, n_total)`` parameter element counts."""
    from mlx.utils import tree_flatten

    n_trainable = sum(p.size for _, p in tree_flatten(model.trainable_parameters()))
    n_total = sum(p.size for _, p in tree_flatten(model.parameters()))
    return int(n_trainable), int(n_total)


def snapshot_trainable(model: Any) -> list[tuple[str, Any]]:
    """Copy current trainable (LoRA) weights into an isolated in-memory snapshot.

    Used for 1-model KL tethering (``kl_beta > 0``) on 24 GB unified memory
    without loading a second copy of the base model.
    """
    import mlx.core as mx
    from mlx.utils import tree_flatten

    snap = [(k, mx.array(v)) for k, v in tree_flatten(model.trainable_parameters())]
    if snap:
        mx.eval([v for _, v in snap])
    return snap


def install_trainable(model: Any, snapshot: list[tuple[str, Any]]) -> None:
    """Restore trainable (LoRA) weights from a ``snapshot_trainable`` list."""
    import mlx.core as mx

    model.load_weights(snapshot, strict=False)
    mx.eval(model.trainable_parameters())


_ADAPTER_LEAF_NAMES = frozenset({"lora_a", "lora_b", "m"})


def save_lora_checkpoint(
    model: Any,
    save_dir: Union[str, Path],
    step: Optional[int] = None,
) -> Path:
    """Save trainable LoRA tensors. If ``step`` set, use ``{step:07d}_adapters.safetensors``."""
    import mlx.core as mx
    from mlx.utils import tree_flatten

    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    name = (
        f"{int(step):07d}_adapters.safetensors"
        if step is not None
        else "adapters.safetensors"
    )
    out = save_dir / name
    flat = dict(tree_flatten(model.trainable_parameters()))
    non_adapter = [k for k in flat if k.rsplit(".", 1)[-1] not in _ADAPTER_LEAF_NAMES]
    if non_adapter:
        sample = ", ".join(non_adapter[:3])
        raise ValueError(
            f"Refusing to save {len(non_adapter)} non-LoRA tensor(s) in {out} "
            f"(e.g. {sample}); call model.freeze() before linear_to_lora_layers()."
        )
    mx.save_safetensors(str(out), flat)
    return out


def write_adapter_config(
    save_dir: Union[str, Path],
    *,
    model: str,
    num_layers: int,
    rank: int,
    dropout: float,
    scale: float,
    extra: Optional[Mapping[str, Any]] = None,
) -> Path:
    """Write ``adapter_config.json`` for ``mlx_lm.server`` / ``load``."""
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    config: dict[str, Any] = {
        "fine_tune_type": "lora",
        "model": model,
        "num_layers": int(num_layers),
        "lora_parameters": {
            "rank": int(rank),
            "dropout": float(dropout),
            "scale": float(scale),
        },
    }
    if extra:
        config.update(dict(extra))
    path = save_dir / "adapter_config.json"
    with open(path, "w") as f:
        json.dump(config, f, indent=2)
    return path


def save_final_adapter(
    model: Any,
    save_dir: Union[str, Path],
    *,
    model_id: str,
    num_layers: int,
    rank: int,
    dropout: float,
    scale: float,
) -> Path:
    """Save ``adapters.safetensors`` + ``adapter_config.json``."""
    out = save_lora_checkpoint(model, save_dir, step=None)
    write_adapter_config(
        save_dir,
        model=model_id,
        num_layers=num_layers,
        rank=rank,
        dropout=dropout,
        scale=scale,
    )
    return out


def best_adapter_exists(best_dir: Union[str, Path]) -> bool:
    """True when ``best_dir/adapters.safetensors`` already exists on disk."""
    return (Path(best_dir) / "adapters.safetensors").is_file()


def load_best_score(best_dir: Union[str, Path]) -> Optional[float]:
    """Read persisted numeric best score from ``best_dir/best_score.json``, if present."""
    p = Path(best_dir) / _BEST_SCORE_FILENAME
    if not p.is_file():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        val = data.get("score") if isinstance(data, dict) else None
        return float(val) if isinstance(val, (int, float)) else None
    except Exception:
        return None


def save_best_score(best_dir: Union[str, Path], score: Optional[float]) -> None:
    """Persist ``score`` next to ``best_dir/adapters.safetensors`` for restart guards."""
    if score is None:
        return
    try:
        d = Path(best_dir)
        d.mkdir(parents=True, exist_ok=True)
        (d / _BEST_SCORE_FILENAME).write_text(
            json.dumps({"score": float(score)}, indent=2),
            encoding="utf-8",
        )
    except OSError:
        pass


def should_seed_best_at_baseline(
    best_dir: Union[str, Path],
    baseline_score: Optional[float],
    *,
    lower_is_better: bool = False,
) -> tuple[bool, Optional[float]]:
    """Decide whether step-0 baseline should write ``best/`` and what best score to track.

    - Fresh run (no ``best/adapters.safetensors``): returns ``(True, baseline_score)``.
    - Restart into an existing ``save_dir`` where ``best/adapters.safetensors``
      already exists:
        * If ``best/best_score.json`` exists and ``baseline_score`` strictly
          beats it, returns ``(True, baseline_score)``; else returns
          ``(False, prior_best)`` so a cold/bad restart never overwrites ``best/``.
        * If ``best/best_score.json`` is missing (legacy run), returns
          ``(False, baseline_score)`` so existing ``best/`` is preserved until
          an eval step strictly improves over baseline.
    """
    if not best_adapter_exists(best_dir):
        return True, baseline_score
    prior = load_best_score(best_dir)
    if prior is not None:
        if baseline_score is not None:
            beats = (
                float(baseline_score) < prior
                if lower_is_better
                else float(baseline_score) > prior
            )
            if beats:
                return True, float(baseline_score)
        return False, prior
    return False, baseline_score


def next_checkpoint_step_offset(save_dir: Union[str, Path]) -> int:
    """Highest existing numbered ``NNNNN_adapters.safetensors`` step in ``save_dir``, or 0.

    Resumed runs add this offset when calling ``save_checkpoint`` so they write
    ``0000060`` / ``0000080`` instead of overwriting prior ``0000020`` / ``0000040``.
    """
    d = Path(save_dir)
    if not d.is_dir():
        return 0
    highest = 0
    try:
        for entry in d.iterdir():
            if not entry.is_file():
                continue
            m = _NUMBERED_CKPT_RE.match(entry.name)
            if m:
                highest = max(highest, int(m.group(1)))
    except OSError:
        return 0
    return highest
