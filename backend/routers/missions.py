from __future__ import annotations

import os
import re
import shutil
from typing import Optional, List
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from backend.config import settings
from backend.logging_config import get_logger
from backend.database import get_db
from backend.models.mission import (
    Mission,
    MissionStatus,
    ERROR_STOPPED_BY_REQUEST,
    is_convergence_stall,
)
from backend.models.manifest import RequirementManifest
from backend.models.approval import ApprovalGate, ApprovalStatus
from backend.schemas.mission import MissionCreate, MissionRead, MissionUpdate
from backend.routers.registry import purge_models_for_mission

router = APIRouter(prefix="/missions", tags=["missions"])

# A target may sit this far above a recipe's declared ceiling before creation is
# rejected — covers eval noise and small measurement drift, not a real gap.
_CEILING_TARGET_MARGIN = 0.005


def _reject_unreachable_target(
    task_type: str, target_metric: dict, recipe: str = "",
) -> None:
    """Reject a mission whose target exceeds the recipe's empirically-observed
    ceiling. Real incident: mission ce2828f4 (DPO, target pass_rate=0.85) ran
    700+ iterations / 20 days stuck at 0.833 — the model was already converged
    and no in-loop lever could close the last 0.017. Sister mission 43517dd5,
    same recipe with target 0.80, completed at 0.833 immediately.

    A named recipe's own ``metric_ceiling`` wins over the task-type default.
    Focused RFT dispatches are task_type ``rft`` but their ceiling lives on
    the focus yaml; using only the cold-start file rejects a 54/54 follow-up
    after the cold-start ceiling (0.96) has already been beaten.
    """
    if not target_metric or not (task_type or recipe):
        return
    from backend.agent.code_generator import recipe_metric_ceiling

    ceiling = recipe_metric_ceiling(recipe) if recipe else {}
    if not ceiling:
        ceiling = recipe_metric_ceiling(task_type)

    # Prefer AstraEval suite ceiling when recipe declares eval_suite / suite_id.
    suite_ref = ""
    try:
        from backend.services.recipe_paths import find_recipe_file
        import yaml

        stem = (recipe or "").removesuffix(".yaml").removesuffix(".yml")
        if stem:
            fpath = find_recipe_file(stem)
            if fpath:
                with open(fpath) as f:
                    rc = yaml.safe_load(f) or {}
                sid = rc.get("eval_suite") or rc.get("suite_id")
                srev = rc.get("suite_rev", 1)
                if sid:
                    suite_ref = f"{sid}@{srev}"
                    from astraeval.gate import suite_ceiling

                    suite_cap = suite_ceiling(
                        suite_ref,
                        override=rc.get("metric_ceiling")
                        if isinstance(rc.get("metric_ceiling"), dict)
                        else None,
                    )
                    if suite_cap:
                        ceiling = suite_cap
    except Exception:
        pass

    for name, tgt in target_metric.items():
        cap = ceiling.get(name)
        if cap is None:
            continue
        try:
            if float(tgt) > float(cap) + _CEILING_TARGET_MARGIN:
                where = f"suite {suite_ref}" if suite_ref else f"'{task_type}' recipe"
                raise HTTPException(
                    status_code=422,
                    detail=(
                        f"target {name}={tgt} exceeds the empirically-observed ceiling for the "
                        f"{where} ({name}≈{cap}). Lower the target, or raise "
                        f"metric_ceiling / suite ceiling if that ceiling has genuinely been beaten."
                    ),
                )
        except HTTPException:
            raise
        except (TypeError, ValueError):
            continue


_PROVENANCE_PREFIX_RE = re.compile(
    r"(?:"
    r"\bwarm[- ]?start(?:ing|ed)?(?:\s+from)?"
    r"|\bafter"
    r"|\bfrom(?:\s+the)?"
    r"|\bfollowing"
    r"|\bresum(?:e|ing)(?:\s+from)?"
    r"|\bon\s+top\s+of"
    r")\s+(?:an?\s+|the\s+|prior\s+|previous\s+)?$",
    re.IGNORECASE,
)

# Ordered pattern table: (task_type, regex, specificity).
# Earliest non-provenance match wins; higher specificity breaks ties at the same
# start offset (e.g. "on-policy distill" > "distill", "agent grpo" > "grpo").
_GOAL_METHOD_PATTERNS: tuple[tuple[str, re.Pattern[str], int], ...] = (
    ("opd", re.compile(r"\bon[- ]policy\s+distill(?:ation)?\b|\bopd\b"), 3),
    ("agrpo", re.compile(r"\b(?:agent\s+grpo|agentic\s+rl|trajectory\s+grpo|multi[- ]?turn\s+tool|agrpo)\b"), 3),
    ("rpt", re.compile(r"\b(?:reinforcement\s+pre[- ]?train(?:ing)?|rpt)\b"), 3),
    ("cpt", re.compile(r"\b(?:continued\s+pre[- ]?train(?:ing)?|cpt)\b"), 3),
    ("rlcd", re.compile(r"\b(?:calibrated\s+decision|decision\s+foundation|rlcd)\b"), 3),
    ("rft", re.compile(r"\b(?:rejection[- ]sampling|rft)\b"), 3),
    ("star", re.compile(r"\b(?:self[- ]taught\s+reasoner|star)\b|rationaliz"), 3),
    ("dpo", re.compile(r"\bdpo\b"), 2),
    ("grpo", re.compile(r"\bgrpo\b"), 2),
    # Exclude hyphen/slash-joined model names such as DeepSeek-R1-Distill-Qwen.
    ("distill", re.compile(r"(?<![-/])\bdistill(?:ation)?\b(?![-/])"), 2),
    ("sft", re.compile(r"\b(?:supervised\s+fine[- ]?tuning|sft)\b"), 2),
    ("mlx_lora", re.compile(r"\bmlx[-_ ]lora\b"), 2),
    ("hstu", re.compile(r"\b(?:hstu|movielens)\b|generative\s+recommend"), 2),
    ("lstm", re.compile(r"\blstm\b|\bstock\b|\bspy\b|stock\s+price"), 2),
    ("ml", re.compile(r"\b(?:scikit-learn|sklearn|classifier|randomforest|logisticregression|iris|digits|breast_cancer|wine)\b"), 2),
)


def _infer_task_type_from_goal(goal: str, default: str = "rl") -> str:
    """Infer task_type from semantic keywords in the goal text.

    Prefers primary (non-provenance) mentions over warm-start/parent references
    (e.g. "GRPO warm-start distill 8ff3d13d" → "grpo", "After distill, run GRPO"
    → "grpo") and ignores hyphenated model names like "DeepSeek-R1-Distill-Qwen".
    """
    g = goal.lower()
    if "post-training" in g or "post training" in g or "post_training" in g:
        return "post-training"

    candidates: list[tuple[int, int, int, str]] = []
    for task_type, pattern, specificity in _GOAL_METHOD_PATTERNS:
        for m in pattern.finditer(g):
            prefix = g[max(0, m.start() - 40) : m.start()]
            is_provenance = 1 if _PROVENANCE_PREFIX_RE.search(prefix) else 0
            candidates.append((is_provenance, m.start(), -specificity, task_type))

    if candidates:
        candidates.sort()
        return candidates[0][3]

    if "prompt" in g and any(k in g for k in ("optimi", "variant", "conductor", "routing")):
        return "prompt"
    return default


def _parse_target_metric(goal: str) -> dict:
    """Extract a target metric dict from free-text goal. Returns {} if nothing recognized."""
    # 1. Percentages: e.g. 90% accuracy, 90% pass rate, 90% pass_rate
    m = re.search(r"(\d+(?:\.\d+)?)\s*%\s*(accuracy|pass_?rate|pass\s+rate)", goal, re.IGNORECASE)
    if m:
        name = "pass_rate" if "pass" in m.group(2).lower() else "accuracy"
        return {name: float(m.group(1)) / 100}

    # 2. 'accuracy/pass_rate of X' or 'pass rate to/reach X'
    m = re.search(r"(accuracy|pass_?rate|pass\s+rate)\s+(?:of|to|reach|at\s+least|>=?)\s*(\d+(?:\.\d+)?)%?", goal, re.IGNORECASE)
    if m:
        val = float(m.group(2))
        name = "pass_rate" if "pass" in m.group(1).lower() else "accuracy"
        return {name: val if val <= 1.0 else val / 100}

    # 3. 'reach/achieve/target/hit X% [metric]'
    m = re.search(r"(?:reach|achieve|target|hit|hitting)\s+(?:a\s+)?(\d+(?:\.\d+)?)\s*%\s*([\w\s]+?)(?:\s+(?:in|per|on|within)\b|$)", goal, re.IGNORECASE)
    if m:
        metric_name = re.sub(r"\s+", "_", m.group(2).strip().lower())
        return {metric_name: float(m.group(1)) / 100}

    # 4. Standard reward / loss patterns
    m = re.search(r"(?:mean_?)?reward\s+of\s+(\d+(?:\.\d+)?)", goal, re.IGNORECASE)
    if m:
        return {"mean_reward": float(m.group(1))}
    m = re.search(r"(?:eval_)?loss\s+(?:of\s+|<=?\s*)(\d+(?:\.\d+)?)", goal, re.IGNORECASE)
    if m:
        return {"eval_loss": float(m.group(1))}

    # 5. Generic: "(achieve|reach|target|hit) {metric name} of {value}"
    m = re.search(
        r"(?:achieve|reach|target|hit)\s+([\w][\w\s]*?)\s+of\s+(\d+(?:\.\d+)?)",
        goal, re.IGNORECASE,
    )
    if m:
        metric_name = re.sub(r"\s+", "_", m.group(1).strip().lower())
        return {metric_name: float(m.group(2))}

    # 6. Generic: "(achieve|reach|target|hit) {value} {metric name}"
    m = re.search(
        r"(?:achieve|reach|target|hit)\s+(\d+(?:\.\d+)?)\s+([\w][\w\s]*?)(?:\s+(?:in|per|on|within)\b|$)",
        goal, re.IGNORECASE,
    )
    if m:
        metric_name = re.sub(r"\s+", "_", m.group(2).strip().lower())
        return {metric_name: float(m.group(1))}
    return {}


logger = get_logger(__name__)


#: Goal metrics that only a fine-tune/prompt mission can produce. An RL mission
#: scores via _run_goal_metric_eval, which needs a Gym env and an SB3/actor-critic
#: checkpoint; it has no way to produce a routing pass_rate at all.
_FINETUNE_ONLY_METRICS = frozenset({"pass_rate"})

#: task_type is Optional[str] = "rl" in the schema, so an omitted field and an
#: explicit "rl" both arrive as "rl". _infer_task_type_from_goal catches goals
#: that NAME their method, but an unnamed one ("fine-tune the model to 90% pass
#: rate") falls through to the default and would dispatch down the RL path —
#: the same failure as mission 6d999c84, now originating server-side rather than
#: from the UI. Before task_type became optional this was a 422; keep it loud.
_RL_TASK_TYPES = frozenset({"rl"})


def _reject_incoherent_task_type(task_type: str, target_metric: dict) -> None:
    """422 when the task type cannot produce the metric the goal asks for.

    Cheap to check at creation, and the alternative is a mission that dispatches,
    trains something, and reports success without ever producing the number its
    goal named.
    """
    if task_type not in _RL_TASK_TYPES or not target_metric:
        return
    clash = _FINETUNE_ONLY_METRICS & set(target_metric)
    if not clash:
        return
    name = sorted(clash)[0]
    raise HTTPException(
        status_code=422,
        detail=(
            f"task_type 'rl' cannot produce '{name}' — RL missions are scored by "
            f"rollout in a Gym environment and have no routing eval. The goal text "
            f"did not name a method, so task_type fell back to the 'rl' default. "
            f"Set task_type explicitly (rft / distill / opd / dpo / grpo / prompt / sft / "
            f"mlx_lora / ml), or name the method in the goal."
        ),
    )


@router.post("", response_model=MissionRead, status_code=status.HTTP_201_CREATED)
async def create_mission(payload: MissionCreate, db: AsyncSession = Depends(get_db)):
    from backend.services.mission_service import prepare_mission_params

    mission_dict = await prepare_mission_params(payload, db)

    if not mission_dict.get("target_metric"):
        mission_dict["target_metric"] = _parse_target_metric(mission_dict["goal"])

    # Reconcile task_type only when NOT already pinned by a named recipe.
    # A dispatched recipe's task_type is authoritative; goal prose mentioning a
    # warm-start parent or distilled base model must never override it
    # (incidents 93960a4c, 2580c81c).
    submitted_type = payload.task_type
    if not payload.recipe:
        inferred_type = _infer_task_type_from_goal(
            mission_dict["goal"], default=mission_dict["task_type"]
        )
        if not submitted_type or submitted_type == "auto":
            mission_dict["task_type"] = inferred_type
        elif submitted_type == "rl" and inferred_type != "rl":
            logger.info(
                "Mission create: task_type 'rl' overridden to '%s' from goal text — "
                "pass an explicit non-rl task_type, or 'auto', to silence this",
                inferred_type,
            )
            mission_dict["task_type"] = inferred_type

    _reject_incoherent_task_type(
        mission_dict.get("task_type", ""), mission_dict.get("target_metric") or {}
    )
    _plan = mission_dict.get("current_plan") or {}
    _recipe_name = _plan.get("recipe") if isinstance(_plan, dict) else ""
    _reject_unreachable_target(
        mission_dict.get("task_type", ""),
        mission_dict.get("target_metric") or {},
        recipe=_recipe_name or "",
    )

    import uuid

    if not mission_dict.get("id"):
        mission_dict["id"] = str(uuid.uuid4())

    mission = Mission(**mission_dict)
    db.add(mission)
    await db.commit()
    await db.refresh(mission)

    if payload.auto_start:
        import asyncio
        from backend.routers.agent import _build_loop, register_loop_task

        loop = _build_loop()
        task = asyncio.create_task(loop.run(mission.id))
        register_loop_task(mission.id, loop, task)
        logger.info("Missions: auto-started loop for mission=%s", mission.id)

    return mission


@router.get("", response_model=List[MissionRead])
async def list_missions(status_filter: Optional[str] = None, db: AsyncSession = Depends(get_db)):
    q = select(Mission)
    if status_filter:
        q = q.where(Mission.status == status_filter)
    result = await db.execute(q.order_by(Mission.created_at.desc()))
    return result.scalars().all()


@router.get("/{mission_id}", response_model=MissionRead)
async def get_mission(mission_id: str, db: AsyncSession = Depends(get_db)):
    mission = await db.get(Mission, mission_id)
    if not mission:
        raise HTTPException(status_code=404, detail="Mission not found")
    return mission


def coerce_patch_status(
    requested_status: Optional[str],
    requested_error_log: Optional[str],
    existing_error_log: Optional[str],
) -> tuple[Optional[str], Optional[str]]:
    """STALLED is loop-only (`is_converged()`). A PATCH that asks for stalled
    without a `converged_below_target:` error_log is coerced to FAILED so
    Stop / manual edits cannot mint a stall."""
    if requested_status != MissionStatus.STALLED.value:
        return requested_status, requested_error_log
    elog = requested_error_log if requested_error_log is not None else existing_error_log
    if is_convergence_stall(elog):
        return requested_status, requested_error_log
    return (
        MissionStatus.FAILED.value,
        requested_error_log
        if requested_error_log is not None
        else f"{ERROR_STOPPED_BY_REQUEST} stalled is reserved for convergence stop",
    )


@router.patch("/{mission_id}", response_model=MissionRead)
async def update_mission(mission_id: str, payload: MissionUpdate, db: AsyncSession = Depends(get_db)):
    mission = await db.get(Mission, mission_id)
    if not mission:
        raise HTTPException(status_code=404, detail="Mission not found")
    from sqlalchemy.orm.attributes import flag_modified
    updates = payload.model_dump(exclude_none=True)
    if "status" in updates:
        raw = updates["status"]
        status_val = raw.value if isinstance(raw, MissionStatus) else raw
        new_status, new_elog = coerce_patch_status(
            status_val, updates.get("error_log"), mission.error_log,
        )
        updates["status"] = new_status
        if new_elog is not None:
            updates["error_log"] = new_elog
    for k, v in updates.items():
        if k == "status" and v is not None:
            setattr(mission, k, v.value if isinstance(v, MissionStatus) else v)
        else:
            setattr(mission, k, v)
            if isinstance(v, dict):
                flag_modified(mission, k)
    await db.commit()
    await db.refresh(mission)
    return mission


@router.get("/{mission_id}/manifest")
async def get_manifest(mission_id: str, db: AsyncSession = Depends(get_db)):
    """Return the requirement manifest for a mission."""
    mission = await db.get(Mission, mission_id)
    if not mission:
        raise HTTPException(status_code=404, detail="Mission not found")
    path = os.path.join(settings.data_path, "missions", mission_id, "requirements.json")
    if not os.path.isfile(path):
        raise HTTPException(status_code=404, detail="Manifest not yet generated (mission has not started)")
    return RequirementManifest.load(path).to_dict()


@router.delete("/{mission_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_mission(mission_id: str, db: AsyncSession = Depends(get_db)):
    mission = await db.get(Mission, mission_id)
    if not mission:
        raise HTTPException(status_code=404, detail="Mission not found")

    # Cancel running loop task (set user-cancel flag first — same as Stop)
    from backend.routers.agent import _running_loops, _running_tasks
    loop = _running_loops.pop(mission_id, None)
    if loop is not None:
        loop.request_user_cancel()
    task = _running_tasks.pop(mission_id, None)
    if task and not task.done():
        task.cancel()

    # Reject all pending approval gates so the loop (if still polling) unblocks and exits
    result = await db.execute(
        select(ApprovalGate).where(
            ApprovalGate.mission_id == mission_id,
            ApprovalGate.status == ApprovalStatus.PENDING.value,
        )
    )
    for gate in result.scalars().all():
        gate.status = ApprovalStatus.REJECTED.value
        gate.reviewer_note = "mission deleted"

    await purge_models_for_mission(db, mission_id)
    await db.delete(mission)
    await db.commit()
    _remove_mission_workdir(mission_id)


def _remove_mission_workdir(mission_id: str) -> None:
    """Delete data/missions/<id> so leftover zips cannot re-sync into the registry."""
    root = os.path.abspath(os.path.join(settings.data_path, "missions"))
    mission_dir = os.path.abspath(os.path.join(root, mission_id))
    if not mission_dir.startswith(root + os.sep):
        return
    if os.path.isdir(mission_dir):
        shutil.rmtree(mission_dir, ignore_errors=True)
