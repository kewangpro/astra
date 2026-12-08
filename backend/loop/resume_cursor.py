"""
Stage resume cursor — separate from metric-beat last_checkpoint_path chaining.

When Astra restarts mid-GRPO/DPO, mid-run saves like
``adapters/astra_<id>_stage3_grpo_iter0/0000050_adapters.safetensors`` exist on
disk but are ignored if pass_rate never beat the prior best tip (often still
the DPO adapter). The resume cursor tracks the latest mid-stage weights so a
same-stage relaunch warm-starts from those weights instead of rewinding.
"""
from __future__ import annotations

import os
import re
from typing import Any, Dict, Optional, Tuple

# Saved checkpoint → .../0000050_adapters.safetensors
# Saved final adapter → .../adapters.safetensors  or  .../best/adapters.safetensors
_CKPT_SAVE_RE = re.compile(
    r"Saved (?:checkpoint|final adapter)\s*→\s*(\S+adapters\.safetensors)",
    re.IGNORECASE,
)
_STEP_FILE_RE = re.compile(r"/(\d+)_adapters\.safetensors$")
_STEP_LOG_RE = re.compile(r"Step\s+(\d+)\s*/\s*(\d+)", re.IGNORECASE)

_ADAPTER_TASKS = frozenset({
    "dpo", "grpo", "agrpo", "rft", "distill", "star", "opd", "rlcd",
})


def parse_checkpoint_save_line(line: str) -> Optional[Tuple[str, Optional[int], str]]:
    """
    Parse a trainer save log line.

    Returns (resume_adapter_dir, step_or_None, resume_save_dir).
    ``resume_adapter_dir`` is a directory containing (or whose ``best/`` child
    contains) ``adapters.safetensors``.
    """
    m = _CKPT_SAVE_RE.search((line or "").strip())
    if not m:
        return None
    file_path = m.group(1).rstrip(".,;").replace("\\", "/")
    if not file_path.endswith("adapters.safetensors"):
        return None

    parent = os.path.dirname(file_path)  # dir holding the safetensors file
    base = os.path.basename(file_path)

    step: Optional[int] = None
    sm = _STEP_FILE_RE.search(file_path)
    if sm:
        step = int(sm.group(1))
        # Numbered mid-save lives in save_dir itself (not a subdir).
        save_dir = parent
        # Tip: save_dir/best once trainer syncs it; until then save_dir.
        adapter_dir = os.path.join(save_dir, "best")
        return adapter_dir, step, save_dir

    if os.path.basename(parent) == "best":
        adapter_dir = parent
        save_dir = os.path.dirname(parent)
        return adapter_dir, None, save_dir

    # .../save_dir/adapters.safetensors
    adapter_dir = parent
    save_dir = parent
    return adapter_dir, None, save_dir


def parse_step_from_log_line(line: str) -> Optional[int]:
    m = _STEP_LOG_RE.search(line or "")
    if not m:
        return None
    return int(m.group(1))


def update_plan_resume_cursor(plan: Dict[str, Any], line: str) -> bool:
    """Update plan resume_* fields from one log line. True if modified."""
    if not isinstance(plan, dict):
        return False
    changed = False
    parsed = parse_checkpoint_save_line(line)
    if parsed:
        adapter_dir, step, save_dir = parsed
        plan["resume_adapter"] = adapter_dir
        plan["resume_save_dir"] = save_dir
        if step is not None:
            prev = plan.get("resume_step")
            if prev is None or int(step) >= int(prev):
                plan["resume_step"] = int(step)
        changed = True

    step_only = parse_step_from_log_line(line)
    if step_only is not None:
        prev = plan.get("resume_step")
        if prev is None or int(step_only) >= int(prev):
            plan["resume_step"] = int(step_only)
            changed = True
    return changed


def update_plan_resume_cursor_from_text(plan: Dict[str, Any], text: str) -> bool:
    changed = False
    for line in (text or "").splitlines():
        if update_plan_resume_cursor(plan, line):
            changed = True
    return changed


def remaining_iters(planned_iters: int, resume_step: Optional[int]) -> int:
    """Iters left after an interrupted run at resume_step."""
    try:
        planned = int(planned_iters)
    except (TypeError, ValueError):
        planned = 0
    if planned <= 0:
        return planned
    if resume_step is None:
        return planned
    try:
        step = int(resume_step)
    except (TypeError, ValueError):
        return planned
    return max(1, planned - step)


def select_warm_start_adapter(
    plan: Optional[Dict[str, Any]],
    last_checkpoint_path: Optional[str],
) -> Optional[str]:
    """
    Prefer same-stage resume_adapter over metric-beat last_checkpoint_path.
    """
    if not plan:
        return last_checkpoint_path
    resume = plan.get("resume_adapter")
    if not resume or not isinstance(resume, str):
        return last_checkpoint_path

    task = plan.get("task_type") or ""
    active = plan.get("active_task_type") or task
    if task == "post-training":
        if active not in _ADAPTER_TASKS:
            return last_checkpoint_path
    elif task not in _ADAPTER_TASKS:
        return last_checkpoint_path

    return resume


def apply_resume_iters_to_plan(plan: Dict[str, Any]) -> Optional[int]:
    """
    Mutate plan['hyperparameters']['iters'] down to remaining when resume_step set.

    Uses ``resume_total_iters`` (captured once from the original planned iters)
    so repeated relaunches do not subtract from an already-shortened value.
    Returns the new iters value, or None if unchanged.
    """
    if not isinstance(plan, dict):
        return None
    step = plan.get("resume_step")
    if step is None:
        return None
    hp = plan.setdefault("hyperparameters", {})
    if not isinstance(hp, dict):
        return None
    if plan.get("resume_total_iters") is None:
        planned = hp.get("iters")
        if planned is None:
            return None
        plan["resume_total_iters"] = int(planned)
    total = int(plan["resume_total_iters"])
    new_iters = remaining_iters(total, int(step))
    if hp.get("iters") == new_iters:
        return None
    hp["iters"] = new_iters
    return new_iters


def clear_resume_cursor(plan: Dict[str, Any]) -> None:
    """Clear resume cursor when advancing to the next post-training stage."""
    if not isinstance(plan, dict):
        return
    for k in ("resume_adapter", "resume_step", "resume_save_dir", "resume_total_iters"):
        plan.pop(k, None)
