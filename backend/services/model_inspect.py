"""Read-only checkpoint inspect for non-Gym, non-LoRA registry models."""
from __future__ import annotations

import os
from typing import Any, Optional

from backend.config import settings

INSPECT_DOMAINS = frozenset({"hstu", "lstm", "embed", "rerank", "ml", "prompt"})

_TASK_COPY = {
    "lstm": {
        "title": "SPY next-day log-return forecast",
        "summary": (
            "From-scratch LSTM on frozen SPY daily log returns. "
            "Forecasting demo only — not a trading system."
        ),
    },
    "hstu": {
        "title": "MovieLens-1M next-item recommendation",
        "summary": (
            "From-scratch HSTU that ranks the next MovieLens item. "
            "Held-out Hit Rate@10 is the mission gate."
        ),
    },
    "embed": {
        "title": "Embedding retrieval",
        "summary": "Sentence-transformer checkpoint scored on triplet accuracy.",
    },
    "rerank": {
        "title": "Cross-encoder reranker",
        "summary": "Reranker checkpoint scored on held-out rerank accuracy.",
    },
    "ml": {
        "title": "Classical ML model",
        "summary": "Local scikit-learn checkpoint. Inspect the registered metric and training mission.",
    },
    "prompt": {
        "title": "Prompt edit artifact",
        "summary": "Rule-append prompt variant. There is no weight checkpoint to chat with.",
    },
}

_LSTM_METRICS = (
    "mae",
    "mae_ratio",
    "naive_mae",
    "zero_mae",
    "rmse",
    "directional_acc",
    "val_mae",
    "n_test",
)
_HSTU_METRICS = ("hr_at_10", "ndcg_at_10", "n_items")
_HP_KEYS = (
    "lookback",
    "hidden_size",
    "n_layers",
    "num_layers",
    "dropout",
    "epochs",
    "batch_size",
    "lr",
    "d_model",
    "n_heads",
    "max_len",
    "seed",
)


def task_copy(domain: str) -> dict[str, str]:
    key = (domain or "").strip().lower()
    return dict(_TASK_COPY.get(key) or {
        "title": f"{key or 'model'} checkpoint",
        "summary": "Inspect the registered metric and training mission. This checkpoint is not a chat model.",
    })


def _missions_root() -> str:
    return os.path.realpath(os.path.join(settings.data_path, "missions"))


def local_mission_checkpoint(path: Optional[str]) -> Optional[str]:
    if not path:
        return None
    real = os.path.realpath(path)
    root = _missions_root()
    if real == root or not real.startswith(root + os.sep):
        return None
    if not os.path.isfile(real):
        return None
    return real


def _as_float(value: Any) -> Optional[float]:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    return None


def _read_pt_blob(path: str) -> dict[str, Any]:
    import torch

    blob = torch.load(path, map_location="cpu", weights_only=False)
    return blob if isinstance(blob, dict) else {}


def checkpoint_inspect(path: Optional[str], domain: str) -> dict[str, Any]:
    """Scalar metrics and hyperparameters from a local .pt checkpoint."""
    local = local_mission_checkpoint(path)
    out: dict[str, Any] = {
        "metrics": {},
        "hyperparameters": {},
        "dataset_id": None,
        "dataset_rev": None,
    }
    if not local or not local.endswith(".pt"):
        return out
    try:
        blob = _read_pt_blob(local)
    except Exception:
        return out

    keys = _LSTM_METRICS if domain == "lstm" else _HSTU_METRICS if domain == "hstu" else ()
    metrics: dict[str, float] = {}
    for key in keys:
        num = _as_float(blob.get(key))
        if num is not None:
            metrics[key] = num
    args = blob.get("args") if isinstance(blob.get("args"), dict) else {}
    hps: dict[str, Any] = {}
    for key in _HP_KEYS:
        if key in args and args[key] is not None:
            hps[key] = args[key]
        elif key in blob and _as_float(blob.get(key)) is not None and key not in metrics:
            hps[key] = blob[key]
    if "n_layers" not in hps and "num_layers" in hps:
        hps["n_layers"] = hps.pop("num_layers")
    out["metrics"] = metrics
    out["hyperparameters"] = hps
    dataset_id = blob.get("dataset_id")
    dataset_rev = blob.get("dataset_rev")
    out["dataset_id"] = str(dataset_id) if dataset_id else None
    out["dataset_rev"] = int(dataset_rev) if isinstance(dataset_rev, (int, float)) else None
    return out
