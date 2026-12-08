"""
Boot-time state recovery.

Step 1.2: atomically resets RUNNING/PAUSED missions to PENDING.
Step 2.1: extended with sandbox re-attachment — keeps missions RUNNING if their
          sandbox is still alive; resets to PENDING only when the sandbox is gone.
Step 2.2: SSH host unreachable is NOT treated as dead — remote_pid is kept and
          the mission is left alone so a later resume/reattach can succeed.
"""
from __future__ import annotations

import asyncio

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from backend.models.mission import Mission, MissionStatus
from backend.database import AsyncSessionLocal
from backend.logging_config import get_logger

logger = get_logger(__name__)

# Retries when recover() returns unreachable (Mini briefly offline on boot).
_UNREACHABLE_RETRIES = 3
_UNREACHABLE_BACKOFF_S = (1.0, 2.0, 4.0)


async def recover_interrupted_missions() -> dict:
    """
    Called once on application startup. For each RUNNING/PAUSED mission:
      - Sandbox still running → reattach and resume polling it in place;
        mission keeps its status/remote_pid/subprocess_pid untouched.
      - Sandbox host unreachable (SSH fail) → leave mission alone; do not clear
        remote_pid or reset to PENDING.
      - Sandbox gone → reset to PENDING; loop re-launches from checkpoint.

    Returns {"restart": [...], "resume": [...], "unreachable": [...]} —
    mission IDs needing a fresh `loop.run()`, a
    `loop.run(resume_existing_sandbox=True)` reattach, or deferred (host down).
    """
    from backend.sandbox.manager import sandbox_manager   # late import to avoid circular dep

    recoverable = [
        MissionStatus.RUNNING.value,
        MissionStatus.PAUSED.value,
        MissionStatus.PLANNING.value,
        MissionStatus.EVALUATING.value,
    ]

    async with AsyncSessionLocal() as session:
        async with session.begin():
            result = await session.execute(
                select(Mission).where(Mission.status.in_(recoverable))
            )
            missions = result.scalars().all()

            if not missions:
                logger.info("State recovery: no interrupted missions found.")
                return {"restart": [], "resume": [], "unreachable": []}

            resume_ids = []        # still alive — reattach in place, don't touch
            reset_ids = []         # sandbox gone — restart fresh
            unreachable_ids = []   # host down — leave status/pids alone

            for mission in missions:
                outcome = await _recover_with_unreachable_retries(
                    sandbox_manager,
                    mission.id,
                    mission.subprocess_pid,
                    mission.container_id,
                    remote_pid=mission.remote_pid,
                )
                if outcome == "reattached":
                    resume_ids.append(mission.id)
                elif outcome == "unreachable":
                    unreachable_ids.append(mission.id)
                else:
                    reset_ids.append(mission.id)

            if reset_ids:
                await session.execute(
                    update(Mission)
                    .where(Mission.id.in_(reset_ids))
                    .values(
                        status=MissionStatus.PENDING.value,
                        container_id=None,
                        subprocess_pid=None,
                        remote_pid=None,
                    )
                )

        if resume_ids:
            logger.info(
                "State recovery: %d mission(s) reattached and resuming in place: %s",
                len(resume_ids), resume_ids,
            )
        if unreachable_ids:
            logger.warning(
                "State recovery: %d mission(s) left alone (sandbox_host_unreachable): %s",
                len(unreachable_ids), unreachable_ids,
            )
        if reset_ids:
            logger.info(
                "State recovery: %d mission(s) reset to PENDING (sandbox gone): %s",
                len(reset_ids), reset_ids,
            )

        return {
            "restart": reset_ids,
            "resume": resume_ids,
            "unreachable": unreachable_ids,
        }


async def _recover_with_unreachable_retries(
    sandbox_manager,
    mission_id: str,
    subprocess_pid,
    container_id,
    remote_pid=None,
) -> str:
    """Call recover(); on unreachable, backoff and retry a few times."""
    outcome = sandbox_manager.recover(
        mission_id, subprocess_pid, container_id, remote_pid=remote_pid,
    )
    if outcome != "unreachable" or remote_pid is None:
        return outcome
    for attempt, delay in enumerate(_UNREACHABLE_BACKOFF_S[:_UNREACHABLE_RETRIES], start=1):
        logger.info(
            "State recovery: unreachable mission=%s — retry %d/%d in %.1fs",
            mission_id, attempt, _UNREACHABLE_RETRIES, delay,
        )
        await asyncio.sleep(delay)
        outcome = sandbox_manager.recover(
            mission_id, subprocess_pid, container_id, remote_pid=remote_pid,
        )
        if outcome != "unreachable":
            return outcome
    return "unreachable"
