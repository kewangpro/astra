"""
Stage resume cursor — separate from metric-beat last_checkpoint_path chaining.

When Astra restarts mid-GRPO/DPO, mid-run saves like
``adapters/astra_<id>_stage3_grpo_iter0/0000050_adapters.safetensors`` exist on
disk (often on the remote SSH Mini host) even when ``pass_rate`` never beat the
baseline and ``best/`` was never promoted. The resume cursor tracks the exact
numbered checkpoint file and its saved step so a same-stage relaunch warm-starts
directly from ``0000050_adapters.safetensors`` (zero-copy, works identically
local and over SSH) without touching or clobbering ``best/``.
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
    "dpo", "grpo", "agrpo", "rft", "distill", "star", "opd", "rlcd", "cpt", "rpt",
})


def parse_checkpoint_save_line(
    line: str,
) -> Optional[Tuple[str, Optional[int], str, Optional[str]]]:
    """
    Parse a trainer save log line.

    Returns
    ``(resume_adapter_dir, step_or_None, resume_save_dir, checkpoint_file_or_None)``.
    ``resume_adapter_dir`` is the tip directory (``save_dir/best`` or
    ``save_dir``). For numbered mid-saves, ``checkpoint_file`` is the exact
    ``NNNNN_adapters.safetensors`` path so a mid-run relaunch warm-starts
    directly from those weights without copying over ``best/``.
    """
    m = _CKPT_SAVE_RE.search((line or "").strip())
    if not m:
        return None
    file_path = m.group(1).rstrip(".,;").replace("\\", "/")
    if not file_path.endswith("adapters.safetensors"):
        return None

    parent = os.path.dirname(file_path)  # dir holding the safetensors file

    sm = _STEP_FILE_RE.search(file_path)
    if sm:
        step = int(sm.group(1))
        save_dir = parent
        adapter_dir = os.path.join(save_dir, "best")
        return adapter_dir, step, save_dir, file_path

    if os.path.basename(parent) == "best":
        adapter_dir = parent
        save_dir = os.path.dirname(parent)
        return adapter_dir, None, save_dir, file_path

    # .../save_dir/adapters.safetensors
    adapter_dir = parent
    save_dir = parent
    return adapter_dir, None, save_dir, file_path


def parse_step_from_log_line(line: str) -> Optional[int]:
    m = _STEP_LOG_RE.search(line or "")
    if not m:
        return None
    return int(m.group(1))


def _step_from_checkpoint_file(path: str) -> Optional[int]:
    m = _STEP_FILE_RE.search((path or "").replace("\\", "/"))
    return int(m.group(1)) if m else None


def update_plan_resume_cursor(plan: Dict[str, Any], line: str) -> bool:
    """Update plan resume_* fields from one log line. True if modified.

    ``resume_step`` tracks the last **saved** numbered checkpoint step so
    ``remaining_iters`` never skips unsaved steps (e.g. dying at Step 50 when
    the last saved file is ``0000040_adapters.safetensors`` resumes with 40
    steps left, not 30). Step-0 ``Saved final adapter → .../best`` banners do
    not overwrite an existing numbered ``resume_checkpoint_file``.
    """
    if not isinstance(plan, dict):
        return False
    parsed = parse_checkpoint_save_line(line)
    if not parsed:
        return False

    adapter_dir, step, save_dir, ckpt_file = parsed
    plan["resume_adapter"] = adapter_dir
    plan["resume_save_dir"] = save_dir
    if step is not None:
        prev_ckpt = plan.get("resume_ckpt_step")
        if prev_ckpt is None or int(step) >= int(prev_ckpt):
            plan["resume_ckpt_step"] = int(step)
            plan["resume_step"] = int(step)
            if ckpt_file:
                plan["resume_checkpoint_file"] = ckpt_file
    elif ckpt_file:
        # Only seed resume_checkpoint_file from best/ when no numbered mid-save
        # exists yet — prevents a step-0 baseline save on restart from erasing
        # a numbered checkpoint pointer (e.g. 0000040_adapters.safetensors).
        if plan.get("resume_ckpt_step") is None and not _step_from_checkpoint_file(
            str(plan.get("resume_checkpoint_file") or "")
        ):
            plan["resume_checkpoint_file"] = ckpt_file
    return True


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
    Prefer same-stage resume checkpoint over metric-beat last_checkpoint_path.

    During a mid-run resume (``resume_step`` is set), return the exact numbered
    ``resume_checkpoint_file`` (e.g. ``.../0000040_adapters.safetensors``) when
    present so trainers load those weights directly via ``warm_start_lora`` —
    works identically on local and remote SSH hosts without mutating ``best/``.
    After a completed run (``resume_step`` cleared), falls back to
    ``resume_adapter`` (``.../best``).
    """
    if not plan:
        return last_checkpoint_path

    task = plan.get("task_type") or ""
    active = plan.get("active_task_type") or task
    if task == "post-training":
        if active not in _ADAPTER_TASKS:
            return last_checkpoint_path
    elif task not in _ADAPTER_TASKS:
        return last_checkpoint_path

    ckpt_file = plan.get("resume_checkpoint_file")
    if (
        plan.get("resume_step") is not None
        and isinstance(ckpt_file, str)
        and ckpt_file.endswith("adapters.safetensors")
    ):
        return ckpt_file

    resume = plan.get("resume_adapter")
    if not resume or not isinstance(resume, str):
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


def resume_iters_from_plan(plan: Optional[Dict[str, Any]]) -> Optional[int]:
    """Return system-shortened remaining iters when a mid-run resume is active."""
    if not isinstance(plan, dict):
        return None
    if plan.get("resume_step") is None or plan.get("resume_total_iters") is None:
        return None
    hp = plan.get("hyperparameters")
    if not isinstance(hp, dict):
        return None
    try:
        val = int(hp.get("iters") or 0)
    except (TypeError, ValueError):
        return None
    return val if val > 0 else None


def clear_resume_cursor(plan: Dict[str, Any]) -> None:
    """Clear resume cursor when advancing to the next post-training stage."""
    if not isinstance(plan, dict):
        return
    for k in (
        "resume_adapter",
        "resume_step",
        "resume_ckpt_step",
        "resume_save_dir",
        "resume_total_iters",
        "resume_checkpoint_file",
    ):
        plan.pop(k, None)
