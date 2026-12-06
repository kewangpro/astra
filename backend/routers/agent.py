"""
Agent router — triggers the autonomous loop for a mission.
POST /agent/missions/{id}/run  → launches the loop as a background task.
GET  /agent/missions/{id}/plan → returns the current plan.
"""
from __future__ import annotations

import asyncio
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession

from backend.config import settings
from backend.database import get_db
from backend.models.mission import Mission
from backend.agent.inference.base import InferenceProvider
from backend.agent.inference.mock_provider import MockProvider
from backend.agent.inference.mlx_provider import MLXProvider
from backend.agent.inference.mlx_worker_provider import MLXWorkerProvider
from backend.agent.inference.ollama_provider import OllamaProvider
from backend.agent.lead_agent import LeadAgent
from backend.agent.code_generator import CodeGenerator
from backend.agent.error_analyzer import ErrorAnalyzer
from backend.agent.model_manager import ModelManager
from backend.sandbox.manager import sandbox_manager
from backend.evaluator.specialist import SpecialistEvaluator
from backend.agent.critic_agent import CriticAgent
from backend.loop.state_machine import LoopStateMachine
from backend.logging_config import get_logger

logger = get_logger(__name__)
router = APIRouter(prefix="/agent", tags=["agent"])


def _make_provider(provider_type: str, model: str) -> InferenceProvider:
    if provider_type == "ollama":
        return OllamaProvider(model_id=model, base_url=settings.ollama_base_url)
    if provider_type == "mlx":
        if settings.mlx_isolated:
            return MLXWorkerProvider(model_id=model)
        return MLXProvider(model_id=model)
    return MockProvider()


def _build_loop() -> LoopStateMachine:
    """
    Build a LoopStateMachine with configured inference providers.

    lead_provider  → LeadAgent (planning, pivots)     default: MLX → local MacBook
    code_provider  → CodeGenerator + ErrorAnalyzer     default: MLX → local MacBook
    """
    lead_provider = _make_provider(settings.lead_provider, settings.lead_model)
    code_provider = get_code_provider()

    model_manager = ModelManager()
    model_manager.register("lead", lead_provider)
    model_manager.register("code", code_provider)

    logger.info(
        "Agent: lead=%s/%s  code=%s/%s",
        settings.lead_provider, settings.lead_model,
        settings.code_provider, settings.code_model,
    )

    return LoopStateMachine(
        lead_agent=LeadAgent(lead_provider),
        code_generator=CodeGenerator(code_provider),
        error_analyzer=ErrorAnalyzer(code_provider),
        model_manager=model_manager,
        sandbox_manager=sandbox_manager,
        evaluator=SpecialistEvaluator(),
        critic=CriticAgent(lead_provider),
    )


# Tracks running mission tasks so they can be cancelled on shutdown
_running_tasks: dict[str, asyncio.Task] = {}
_running_loops: dict[str, LoopStateMachine] = {}

# Shared code provider — reused by the approvals auto-approve endpoint
_code_provider: Optional[InferenceProvider] = None


def get_code_provider() -> InferenceProvider:
    """Return the shared code inference provider, creating it if needed."""
    global _code_provider
    if _code_provider is None:
        _code_provider = _make_provider(settings.code_provider, settings.code_model)
    return _code_provider


def register_loop_task(
    mission_id: str,
    loop: LoopStateMachine,
    task: "asyncio.Task",
) -> "asyncio.Task":
    """Register a live loop in both maps so cancel can set ``_user_cancelled``.

    Dispatch ``auto_start`` and boot state-recovery historically only filled
    ``_running_tasks``. Cancel then called ``task.cancel()`` without
    ``request_user_cancel()``, so CancelledError was treated as uvicorn
    shutdown (PENDING) — and concurrent MLX plan loads under memory pressure
    could kill the backend. Always pair task + loop.
    """
    _running_tasks[mission_id] = task
    _running_loops[mission_id] = loop

    def _cleanup(_t: asyncio.Task, mid: str = mission_id) -> None:
        _running_tasks.pop(mid, None)
        _running_loops.pop(mid, None)

    task.add_done_callback(_cleanup)
    return task


@router.post("/missions/{mission_id}/run", status_code=202)
@router.post("/missions/{mission_id}/resume", status_code=202)
async def run_mission(mission_id: str, db: AsyncSession = Depends(get_db)):
    """Launch or resume the autonomous loop for a mission as a cancellable asyncio task."""
    mission = await db.get(Mission, mission_id)
    if not mission:
        raise HTTPException(status_code=404, detail="Mission not found")
    if mission.status == "stalled":
        raise HTTPException(
            status_code=409,
            detail="Mission is stalled (search exhausted). Start a new mission instead of resuming.",
        )
    if mission.status not in ("pending", "paused", "failed"):
        raise HTTPException(status_code=409, detail=f"Mission is already in state '{mission.status}'")
    if mission_id in _running_tasks and not _running_tasks[mission_id].done():
        raise HTTPException(status_code=409, detail="Mission loop already running")

    if mission.status == "failed":
        mission.status = "pending"
        mission.error_log = None
        mission.completed_at = None
        await db.commit()

    loop = _build_loop()
    task = asyncio.create_task(loop.run(mission_id))
    register_loop_task(mission_id, loop, task)
    logger.info("Agent: launched loop for mission=%s", mission_id)
    return {"mission_id": mission_id, "status": "loop_started"}


@router.post("/missions/{mission_id}/cancel", status_code=202)
async def cancel_mission(mission_id: str, db: AsyncSession = Depends(get_db)):
    """Cancel a running mission loop. User Stop marks FAILED (`cancelled_by_user`);
    process shutdown CancelledError without this flag still resets to pending.

    If the DB still says running/planning/evaluating but this process has no live
    loop task (uvicorn died, in-memory maps empty), mark FAILED immediately —
    otherwise the next boot's state recovery treats it as interrupted and
    auto-restarts a zombie duplicate (f8af8029 after 3126f5e4 completed).
    """
    from datetime import datetime, timezone

    from backend.models.mission import ERROR_CANCELLED_BY_USER, MissionStatus

    mission = await db.get(Mission, mission_id)
    if not mission:
        raise HTTPException(status_code=404, detail="Mission not found")
    if mission.status not in ("running", "planning", "evaluating"):
        raise HTTPException(status_code=409, detail=f"Mission is not running (status='{mission.status}')")

    loop = _running_loops.get(mission_id)
    if loop is not None:
        loop.request_user_cancel()
    task = _running_tasks.get(mission_id)
    if task and not task.done():
        task.cancel()
        return {"mission_id": mission_id, "status": "cancelling"}

    # Orphan active row — no asyncio task to deliver CancelledError.
    mission.status = MissionStatus.FAILED.value
    mission.error_log = f"{ERROR_CANCELLED_BY_USER} stop requested (no live loop)"
    mission.remote_pid = None
    mission.subprocess_pid = None
    mission.container_id = None
    mission.completed_at = datetime.now(timezone.utc)
    await db.commit()
    try:
        sandbox_manager.terminate(mission_id)
    except Exception as exc:
        logger.warning("Agent: orphan cancel terminate(%s) failed: %s", mission_id, exc)
    logger.info("Agent: orphan cancel marked mission=%s FAILED (no live loop)", mission_id)
    return {"mission_id": mission_id, "status": "failed"}


@router.get("/missions/{mission_id}/plan")
async def get_plan(mission_id: str, db: AsyncSession = Depends(get_db)):
    mission = await db.get(Mission, mission_id)
    if not mission:
        raise HTTPException(status_code=404, detail="Mission not found")
    return {"mission_id": mission_id, "plan": mission.current_plan}
