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


def build_criterion(
    *,
    reward_schema: str = "",
    criterion_rev: Any = "",
    strictness_rung: str = "",
    report_window_steps: Any = "",
    oracle_id: str = "",
    path_verify: bool = False,
    extra: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Assemble the evaluation-ruler block stamped into experiment manifests."""
    crit: dict[str, Any] = {}
    if reward_schema:
        crit["reward_schema"] = str(reward_schema)
    if criterion_rev != "" and criterion_rev is not None:
        crit["criterion_rev"] = criterion_rev
    if strictness_rung:
        crit["strictness_rung"] = str(strictness_rung)
    if report_window_steps != "" and report_window_steps is not None:
        try:
            crit["report_window_steps"] = int(report_window_steps)
        except (TypeError, ValueError):
            crit["report_window_steps"] = report_window_steps
    if oracle_id:
        crit["oracle_id"] = str(oracle_id)
    if path_verify:
        crit["path_verify"] = True
    if extra:
        for k, v in extra.items():
            if v is not None and v != "":
                crit[k] = v
    return crit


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
    criterion: Optional[Mapping[str, Any]] = None,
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
    if criterion:
        payload["criterion"] = dict(criterion)
    if extra:
        payload["extra"] = dict(extra)
    path = out_dir / "experiment_manifest.json"
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"experiment_manifest → {path}")
    return path


def criterion_from_args(args: Any) -> dict[str, Any]:
    """Pull ruler fields from argparse/SimpleNamespace for trainers."""
    report_window = getattr(args, "report_window_steps", None)
    if report_window in (None, ""):
        # Default report horizon = train length (pre-specified; avoid early-window claims).
        report_window = getattr(args, "iters", None)
    return build_criterion(
        reward_schema=str(getattr(args, "reward_schema", "") or ""),
        criterion_rev=getattr(args, "criterion_rev", "") or "",
        strictness_rung=str(getattr(args, "strictness_rung", "") or ""),
        report_window_steps=report_window if report_window not in (None, "") else "",
        oracle_id=str(getattr(args, "oracle_id", "") or ""),
        path_verify=bool(getattr(args, "path_verify", False)),
    )


def maybe_write_from_args(
    args: Any,
    *,
    step_metrics: Optional[Mapping[str, Any]] = None,
    criterion: Optional[Mapping[str, Any]] = None,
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
            "lora_rank", "num_layers", "async_overlap", "reward_schema",
            "report_window_steps", "path_verify",
        )
        if hasattr(args, k)
    }
    crit = dict(criterion) if criterion else criterion_from_args(args)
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
        criterion=crit or None,
        extra=extra,
    )
