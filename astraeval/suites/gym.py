"""AstraEval GymSuite — per-env registered suites for Environment RL.

Suite-rev=1 specs are frozen (fingerprint test). Intentional changes bump
``suite_rev`` and recipe ``eval_suite`` stamps, same as HSTU / routing.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence

from astraeval.protocol import SuiteResult

Aggregation = Literal["max", "mean"]

# Suite eval seeds stay off the tournament base (2000+ep).
SUITE_EVAL_SEED_BASE = 1000
DEFAULT_EPISODES = 10


@dataclass(frozen=True)
class GymSuiteSpec:
    suite_id: str
    env_id: str
    primary_metric: str
    aggregation: Aggregation
    ceiling: Dict[str, float]
    pinned_env_kwargs: Dict[str, Any] = field(default_factory=dict)
    episodes: int = DEFAULT_EPISODES
    seed_base: int = SUITE_EVAL_SEED_BASE


# Frozen suite_rev=1 table. Ceilings mirror platform recipe metric_ceiling values.
GYM_SPECS: Dict[str, GymSuiteSpec] = {
    "snake": GymSuiteSpec(
        suite_id="snake",
        env_id="Snake-v0",
        primary_metric="food_eaten",
        aggregation="max",
        ceiling={"food_eaten": 100.0},
        pinned_env_kwargs={"obs_type": "features", "max_steps": 2000},
    ),
    "tetris": GymSuiteSpec(
        suite_id="tetris",
        env_id="Tetris-v0",
        primary_metric="lines_cleared",
        aggregation="max",
        ceiling={"lines_cleared": 500.0},
        pinned_env_kwargs={"max_steps": 500},
    ),
    "game2048": GymSuiteSpec(
        suite_id="game2048",
        env_id="Game2048-v0",
        primary_metric="score",
        aggregation="max",
        ceiling={"score": 32768.0},
    ),
    "rubiks_cube": GymSuiteSpec(
        suite_id="rubiks_cube",
        env_id="RubiksCube-v0",
        primary_metric="solve_rate",
        aggregation="mean",
        ceiling={"solve_rate": 1.0},
        # Mission gate reads scramble_moves from train_config; do not pin depth.
        pinned_env_kwargs={"max_steps": 100},
    ),
    "grid_pacman": GymSuiteSpec(
        suite_id="grid_pacman",
        env_id="GridPacMan-v0",
        primary_metric="score",
        aggregation="max",
        ceiling={"score": 200.0},
    ),
    "minatar_breakout": GymSuiteSpec(
        suite_id="minatar_breakout",
        env_id="MinAtar-Breakout-v0",
        primary_metric="score",
        aggregation="max",
        ceiling={"score": 100.0},
    ),
    "minatar_space_invaders": GymSuiteSpec(
        suite_id="minatar_space_invaders",
        env_id="MinAtar-SpaceInvaders-v0",
        primary_metric="score",
        aggregation="max",
        ceiling={"score": 100.0},
    ),
    "minatar_asteroids": GymSuiteSpec(
        suite_id="minatar_asteroids",
        env_id="MinAtar-Asteroids-v0",
        primary_metric="score",
        aggregation="max",
        ceiling={"score": 100.0},
    ),
    "minatar_freeway": GymSuiteSpec(
        suite_id="minatar_freeway",
        env_id="MinAtar-Freeway-v0",
        primary_metric="score",
        aggregation="max",
        ceiling={"score": 100.0},
    ),
    "minatar_seaquest": GymSuiteSpec(
        suite_id="minatar_seaquest",
        env_id="MinAtar-Seaquest-v0",
        primary_metric="score",
        aggregation="max",
        ceiling={"score": 100.0},
    ),
    "minatar_asterix": GymSuiteSpec(
        suite_id="minatar_asterix",
        env_id="MinAtar-Asterix-v0",
        primary_metric="score",
        aggregation="max",
        ceiling={"score": 80.0},
    ),
    "agent_gym": GymSuiteSpec(
        suite_id="agent_gym",
        env_id="MultiTurnAgentGym-v0",
        primary_metric="task_success",
        aggregation="mean",
        ceiling={"task_success": 1.0},
        pinned_env_kwargs={"max_steps": 8},
    ),
}

ENV_ID_TO_SUITE: Dict[str, str] = {
    spec.env_id: sid for sid, spec in GYM_SPECS.items()
}


def suite_id_for_env(env_id: str) -> Optional[str]:
    """Map a Gymnasium env id to its registered AstraEval suite_id."""
    if not env_id:
        return None
    if env_id in ENV_ID_TO_SUITE:
        return ENV_ID_TO_SUITE[env_id]
    # Soft match for aliases.
    low = env_id.lower()
    for eid, sid in ENV_ID_TO_SUITE.items():
        if eid.lower() == low:
            return sid
    return None


def suite_eval_seeds(episodes: int, seed_base: int = SUITE_EVAL_SEED_BASE) -> List[int]:
    return [int(seed_base) + i for i in range(int(episodes))]


def fingerprint_spec(spec: GymSuiteSpec) -> str:
    """Stable fingerprint of frozen suite_rev=1 contract fields."""
    blob = json.dumps(
        {
            "suite_id": spec.suite_id,
            "env_id": spec.env_id,
            "primary_metric": spec.primary_metric,
            "aggregation": spec.aggregation,
            "ceiling": spec.ceiling,
            "pinned_env_kwargs": spec.pinned_env_kwargs,
            "episodes": spec.episodes,
            "seed_base": spec.seed_base,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


# Locked hashes for suite_rev=1 — bump suite_rev (and this map) on intentional change.
FROZEN_FINGERPRINTS_V1: Dict[str, str] = {
    sid: fingerprint_spec(spec) for sid, spec in GYM_SPECS.items()
}


class GymSuite:
    """One class, many registrations — constructed with a known ``suite_id``."""

    def __init__(self, suite_id: str, suite_rev: int = 1, **_kwargs: Any) -> None:
        if suite_id not in GYM_SPECS:
            raise KeyError(f"unknown Gym suite_id: {suite_id!r}")
        self.suite_id = suite_id
        self.suite_rev = int(suite_rev)
        self.spec = GYM_SPECS[suite_id]
        self.primary_metric = self.spec.primary_metric
        self.ceiling: Dict[str, float] = dict(self.spec.ceiling)
        self.env_id = self.spec.env_id

    def run(self, ckpt: Any, **kwargs: Any) -> SuiteResult:
        """Score a Gym checkpoint.

        ``ckpt`` may be:
        - checkpoint path (``.zip`` / ``.pth`` / dir with ``best_model.zip``)
        - dict report for hermetic tests: ``primary``, optional ``scores`` /
          ``case_ids`` / ``diagnostics``
        - float primary (tests)

        kwargs:
        - ``report``: same as dict ckpt
        - ``env_kwargs``: overlay (tournament may pin Rubik depth-10 here)
        - ``seeds``: override suite eval seeds
        - ``n_episodes``: override episode count
        """
        report = kwargs.get("report")
        if isinstance(report, dict):
            return self._from_report(report)
        if isinstance(ckpt, dict) and "primary" in ckpt:
            return self._from_report(ckpt)
        if isinstance(ckpt, (int, float)):
            return self._from_report({"primary": float(ckpt)})

        path = self._resolve_ckpt_path(ckpt)
        seeds = list(kwargs.get("seeds") or suite_eval_seeds(
            int(kwargs.get("n_episodes") or self.spec.episodes),
            self.spec.seed_base,
        ))
        env_kwargs = self._resolve_env_kwargs(path, kwargs.get("env_kwargs"))

        from backend.evaluator.benchmark import seeded_metric_rollout

        per_seed = seeded_metric_rollout(
            path,
            self.env_id,
            seeds=seeds,
            primary_metric=self.primary_metric,
            env_kwargs=env_kwargs,
        )
        values = [float(v) for v in per_seed]
        if self.spec.aggregation == "mean":
            primary = float(sum(values) / max(1, len(values)))
        else:
            primary = float(max(values)) if values else 0.0

        case_ids = self._case_ids(seeds, values)
        mean_v = float(sum(values) / max(1, len(values))) if values else 0.0
        max_v = float(max(values)) if values else 0.0
        diagnostics = {
            "scores": values,
            "seeds": seeds,
            "mean": mean_v,
            "max": max_v,
            "aggregation": self.spec.aggregation,
            "env_kwargs": env_kwargs,
            "env_id": self.env_id,
        }
        return SuiteResult(
            primary=primary,
            primary_metric=self.primary_metric,
            case_ids=case_ids,
            diagnostics=diagnostics,
            population_fingerprint=self._population_fingerprint(seeds, env_kwargs),
            suite_id=self.suite_id,
            suite_rev=self.suite_rev,
        )

    def _from_report(self, report: Dict[str, Any]) -> SuiteResult:
        scores = [float(x) for x in (report.get("scores") or [])]
        seeds = [int(x) for x in (report.get("seeds") or [])]
        if not seeds and scores:
            seeds = suite_eval_seeds(len(scores), self.spec.seed_base)
        case_ids = [str(x) for x in (report.get("case_ids") or [])]
        if not case_ids and seeds and scores:
            case_ids = self._case_ids(seeds, scores)
        env_kwargs = dict(report.get("env_kwargs") or self.spec.pinned_env_kwargs)
        diagnostics = dict(report.get("diagnostics") or {})
        if scores and "scores" not in diagnostics:
            diagnostics["scores"] = scores
            diagnostics["mean"] = float(sum(scores) / len(scores))
            diagnostics["max"] = float(max(scores))
        return SuiteResult(
            primary=float(report["primary"]),
            primary_metric=str(report.get("primary_metric") or self.primary_metric),
            case_ids=case_ids,
            diagnostics=diagnostics,
            population_fingerprint=str(
                report.get("population_fingerprint")
                or self._population_fingerprint(seeds, env_kwargs)
            ),
            suite_id=self.suite_id,
            suite_rev=self.suite_rev,
        )

    def _resolve_env_kwargs(
        self, checkpoint_path: str, overlay: Optional[Dict[str, Any]]
    ) -> Dict[str, Any]:
        from backend.evaluator.benchmark import _load_env_kwargs

        kw = dict(_load_env_kwargs(checkpoint_path))
        kw.update(self.spec.pinned_env_kwargs)
        if isinstance(overlay, dict):
            kw.update({k: v for k, v in overlay.items() if k not in ("suite_id", "suite_rev")})
        return kw

    def _population_fingerprint(
        self, seeds: Sequence[int], env_kwargs: Dict[str, Any]
    ) -> str:
        blob = json.dumps(
            {
                "suite_id": self.suite_id,
                "suite_rev": self.suite_rev,
                "env_id": self.env_id,
                "primary_metric": self.primary_metric,
                "aggregation": self.spec.aggregation,
                "seeds": list(seeds),
                "pinned": self.spec.pinned_env_kwargs,
                "env_kwargs": {
                    k: env_kwargs.get(k)
                    for k in sorted(set(self.spec.pinned_env_kwargs) | {"scramble_moves"})
                    if k in env_kwargs
                },
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(blob.encode()).hexdigest()[:16]

    @staticmethod
    def _case_ids(seeds: Sequence[int], values: Sequence[float]) -> List[str]:
        if not seeds or not values:
            return []
        # Rate-like: failed episodes. Peak-like: all seeds at the worst score.
        if all(0.0 <= float(v) <= 1.0 for v in values) and max(values) <= 1.0:
            failed = [f"seed:{s}" for s, v in zip(seeds, values) if float(v) <= 0.0]
            if failed:
                return failed
        worst = min(values)
        return [f"seed:{s}" for s, v in zip(seeds, values) if float(v) == float(worst)]

    @staticmethod
    def _resolve_ckpt_path(ckpt: Any) -> str:
        path = Path(str(ckpt))
        if path.is_dir():
            for name in (
                "best_model.zip",
                "best_model.pth",
                "value_net.pt",
                "last_model.zip",
            ):
                cand = path / name
                if cand.is_file():
                    # value_net.pt needs a sibling path that _is_autodidactic accepts
                    return str(cand if name != "value_net.pt" else cand)
            return str(path)
        return str(path)


class _GymSuiteFactory:
    """Callable registered in ``_SUITE_TYPES`` so ``get_suite(sid)`` works."""

    def __init__(self, suite_id: str) -> None:
        self.suite_id = suite_id

    def __call__(self, suite_rev: int = 1, **kwargs: Any) -> GymSuite:
        return GymSuite(suite_id=self.suite_id, suite_rev=suite_rev, **kwargs)
