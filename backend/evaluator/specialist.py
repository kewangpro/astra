"""
SpecialistEvaluator — Step 3.4.

Independent evaluation agent that runs BenchmarkSuite + StressTester
and aggregates results into a final verdict for the Loop State Machine.
This runs after each training iteration and is the mandatory gatekeeper
for the Eval phase.
"""
from __future__ import annotations

import os
from typing import Optional

from backend.evaluator.benchmark import BenchmarkSuite
from backend.evaluator.stress_tester import StressTester
from backend.config import settings
from backend.logging_config import get_logger

logger = get_logger(__name__)


class SpecialistEvaluator:
    def __init__(self) -> None:
        pass

    async def evaluate(self, mission_id: str, plan: dict) -> dict:
        """
        Run the full evaluation suite for a completed training iteration.
        Returns a dict with metrics, benchmark results, and stress test results.

        When the plan stamps an AstraEval suite (HSTU / routing / Gym), skip the
        legacy BenchmarkSuite + StressTester — the loop's suite gate is authoritative.
        """
        task_type = plan.get("task_type", "rl")
        domain = self._domain_for_plan(plan, task_type)
        checkpoint_dir = os.path.join(settings.data_path, "missions", mission_id, "checkpoints")

        # Find the latest checkpoint
        checkpoint_path = self._latest_checkpoint(checkpoint_dir)
        if not checkpoint_path:
            logger.warning("SpecialistEvaluator: no checkpoint found for mission=%s", mission_id)
            return {"metrics": {}, "benchmark": {}, "stress": {}, "verdict": "no_checkpoint"}

        logger.info("SpecialistEvaluator: evaluating mission=%s checkpoint=%s", mission_id, checkpoint_path)

        if self._astraeval_owns(plan):
            logger.info(
                "SpecialistEvaluator: skipping Golden Set/stress — AstraEval owns mission=%s suite=%s",
                mission_id,
                plan.get("suite_id") or plan.get("eval_suite"),
            )
            return {
                "metrics": {},
                "benchmark": {"skipped": True, "reason": "astraeval"},
                "stress": {"skipped": True, "reason": "astraeval"},
                "verdict": "astraeval",
                "checkpoint_path": checkpoint_path,
            }

        # Run Golden Set benchmark
        benchmark = BenchmarkSuite(domain)
        benchmark_results = benchmark.run(checkpoint_path)

        # Run stress tests
        stress = StressTester(task_type)
        stress_results = stress.run(checkpoint_path)

        # Extract primary metrics from benchmark results
        metrics: dict = {}
        for r in benchmark_results.get("results", []):
            metrics.update(r.get("metrics", {}))

        verdict = "pass" if benchmark_results.get("failed", 1) == 0 else "fail"
        logger.info(
            "SpecialistEvaluator: mission=%s verdict=%s (passed=%d failed=%d)",
            mission_id, verdict,
            benchmark_results.get("passed", 0),
            benchmark_results.get("failed", 0),
        )

        return {
            "metrics": metrics,
            "benchmark": benchmark_results,
            "stress": stress_results,
            "verdict": verdict,
            "checkpoint_path": checkpoint_path,
        }

    @staticmethod
    def _astraeval_owns(plan: dict) -> bool:
        from astraeval.suites.gym import GYM_SPECS

        sid = str(plan.get("suite_id") or plan.get("eval_suite") or "").strip()
        if not sid:
            return False
        if sid in GYM_SPECS or sid.startswith("hstu") or "routing" in sid:
            return True
        return sid in ("hstu_hr10", "routing_bare")

    @staticmethod
    def _domain_for_plan(plan: dict, task_type: str) -> str:
        if task_type in (
            "dpo", "grpo", "distill", "rft", "opd", "rlcd", "prompt",
            "sft", "post-training", "embed", "rerank", "hstu", "agrpo",
            "cpt", "rpt",
        ):
            return "nlp"
        env_id = (plan.get("env_id") or "").lower()
        if "tetris" in env_id:
            return "tetris"
        if "snake" in env_id:
            return "snake"
        if "rubik" in env_id:
            return "rubiks"
        if "2048" in env_id or "game2048" in env_id:
            return "game2048"
        if "pacman" in env_id or "pac-man" in env_id:
            return "pacman"
        if "minatar" in env_id or "breakout" in env_id or "seaquest" in env_id:
            return "minatar"
        if "agentgym" in env_id or "multiturnagent" in env_id:
            return "agentgym"
        return str(plan.get("domain") or task_type or "rl").lower()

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
