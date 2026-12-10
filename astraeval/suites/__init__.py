"""Built-in AstraEval suites."""
from __future__ import annotations

from astraeval.suites.gym import (
    ENV_ID_TO_SUITE,
    GYM_SPECS,
    GymSuite,
    suite_id_for_env,
)
from astraeval.suites.hstu_hr10 import HstuHr10Suite
from astraeval.suites.routing_bare import RoutingBareEvalSuite

__all__ = [
    "ENV_ID_TO_SUITE",
    "GYM_SPECS",
    "GymSuite",
    "HstuHr10Suite",
    "RoutingBareEvalSuite",
    "suite_id_for_env",
]
