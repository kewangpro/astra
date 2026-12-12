"""Per-run ``experiment_manifest.json`` for Mini reproducibility / bisect."""
from __future__ import annotations

import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Optional


def git_sha(repo_root: Optional[Path] = None) -> str:
    """Best-effort HEAD SHA (empty string when git is unavailable)."""
    root = Path(repo_root) if repo_root else Path.cwd()
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(root),
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        )
        return (out or "").strip()
    except Exception:
        return os.environ.get("ASTRA_GIT_SHA", "") or ""


def write_experiment_manifest(
    save_dir: str | Path,
    *,
    recipe: Optional[Mapping[str, Any]] = None,
    hyperparams: Optional[Mapping[str, Any]] = None,
    dataset_id: str = "",
    dataset_rev: Any = "",
    suite_id: str = "",
    suite_rev: Any = "",
    warm_start_adapter: str = "",
    step_metrics: Optional[Mapping[str, Any]] = None,
    learner_id: str = "",
    task_type: str = "",
    extra: Optional[Mapping[str, Any]] = None,
    git_repo: Optional[Path] = None,
) -> Path:
    """Write ``experiment_manifest.json`` under ``save_dir``; return path."""
    out_dir = Path(save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "schema": "astra.experiment_manifest.v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "git_sha": git_sha(git_repo),
        "learner_id": learner_id,
        "task_type": task_type,
        "recipe": dict(recipe or {}),
        "hyperparams": dict(hyperparams or {}),
        "dataset_id": dataset_id,
        "dataset_rev": dataset_rev,
        "dataset_ref": (
            f"{dataset_id}@{dataset_rev}" if dataset_id and dataset_rev != "" else dataset_id
        ),
        "suite_id": suite_id,
        "suite_rev": suite_rev,
        "suite_ref": (
            f"{suite_id}@{suite_rev}" if suite_id and suite_rev != "" else suite_id
        ),
        "warm_start_adapter": warm_start_adapter,
        "step_metrics": dict(step_metrics or {}),
    }
    if extra:
        payload["extra"] = dict(extra)
    path = out_dir / "experiment_manifest.json"
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"experiment_manifest → {path}")
    return path


def maybe_write_from_args(
    args: Any,
    *,
    step_metrics: Optional[Mapping[str, Any]] = None,
    extra: Optional[Mapping[str, Any]] = None,
) -> Optional[Path]:
    """Convenience for trainers: pull fields from argparse/SimpleNamespace."""
    save_dir = getattr(args, "save_dir", None) or getattr(args, "out_dir", None)
    if not save_dir:
        return None
    hp = {
        k: getattr(args, k)
        for k in (
            "iters", "num_generations", "learning_rate", "prompts_per_step",
            "baseline_mode", "kl_beta", "ppo_epochs", "temp", "max_tokens",
            "lora_rank", "num_layers", "async_overlap",
        )
        if hasattr(args, k)
    }
    return write_experiment_manifest(
        save_dir,
        hyperparams=hp,
        dataset_id=str(getattr(args, "dataset_id", "") or ""),
        dataset_rev=getattr(args, "dataset_rev", "") or "",
        suite_id=str(getattr(args, "suite_id", "") or getattr(args, "eval_suite", "") or ""),
        suite_rev=getattr(args, "suite_rev", "") or "",
        warm_start_adapter=str(getattr(args, "adapter", "") or ""),
        step_metrics=step_metrics,
        learner_id=str(getattr(args, "learner_id", "") or ""),
        task_type=str(getattr(args, "task_type", "") or ""),
        recipe={"name": getattr(args, "recipe", "") or ""},
        extra=extra,
    )
