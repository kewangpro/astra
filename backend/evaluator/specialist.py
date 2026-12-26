"""
SpecialistEvaluator — Step 3.4.

Checkpoint discovery for the Eval phase. Authoritative scoring is owned by
AstraEval (GymSuite / HSTU / routing) when ``suite_id`` / ``eval_suite`` is
stamped; otherwise the loop falls back to ``_run_goal_metric_eval``.
"""
from __future__ import annotations

import os
from typing import Optional

from backend.config import settings
from backend.logging_config import get_logger

logger = get_logger(__name__)


class SpecialistEvaluator:
    def __init__(self) -> None:
        pass

    async def evaluate(self, mission_id: str, plan: dict) -> dict:
        """Locate the latest checkpoint and return a checkpoint-only verdict.

        Does not run Golden Sets or StressTester — those paths were removed.
        """
        checkpoint_dir = os.path.join(settings.data_path, "missions", mission_id, "checkpoints")
        checkpoint_path = self._latest_checkpoint(checkpoint_dir)
        if not checkpoint_path:
            logger.warning("SpecialistEvaluator: no checkpoint found for mission=%s", mission_id)
            return {"metrics": {}, "verdict": "no_checkpoint"}

        logger.info("SpecialistEvaluator: evaluating mission=%s checkpoint=%s", mission_id, checkpoint_path)

        if self._astraeval_owns(plan):
            logger.info(
                "SpecialistEvaluator: AstraEval owns mission=%s suite=%s",
                mission_id,
                plan.get("suite_id") or plan.get("eval_suite"),
            )
            return {
                "metrics": {},
                "verdict": "astraeval",
                "checkpoint_path": checkpoint_path,
            }

        return {
            "metrics": {},
            "verdict": "no_suite",
            "checkpoint_path": checkpoint_path,
        }

    @staticmethod
    def _astraeval_owns(plan: dict) -> bool:
        from astraeval.suites.gym import GYM_SPECS

        sid = str(plan.get("suite_id") or plan.get("eval_suite") or "").strip()
        if not sid:
            return False
        if sid in GYM_SPECS or sid.startswith("hstu") or sid.startswith("spy_return") or "routing" in sid:
            return True
        return sid in ("hstu_hr10", "routing_bare", "spy_return_mae")

    @staticmethod
    def _latest_checkpoint(checkpoint_dir: str) -> Optional[str]:
        if not os.path.isdir(checkpoint_dir):
            return None
        # Prefer best_model.zip (saved at peak reward) over last_model.zip (final, often degraded)
        best = os.path.join(checkpoint_dir, "best_model.zip")
        if os.path.isfile(best):
            return best
        entries = [
            os.path.join(checkpoint_dir, f)
            for f in os.listdir(checkpoint_dir)
            if not f.startswith(".")
        ]
        if not entries:
            return None
        return max(entries, key=os.path.getmtime)
