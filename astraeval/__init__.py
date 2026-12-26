"""AstraEval — authoritative suites (suite_id@rev) for the flywheel truth edge."""
from __future__ import annotations

from astraeval.gate import reject_over_ceiling, suite_ceiling
from astraeval.protocol import Suite, SuiteResult
from astraeval.registry import ensure_suite, get_suite, parse_suite_ref, tournament_seed
from astraeval.suites.gym import GymSuite, suite_id_for_env
from astraeval.suites.hstu_hr10 import HstuHr10Suite
from astraeval.suites.routing_bare import RoutingBareEvalSuite
from astraeval.suites.spy_return_mae import SpyReturnMaeSuite

__all__ = [
    "GymSuite",
    "HstuHr10Suite",
    "RoutingBareEvalSuite",
    "SpyReturnMaeSuite",
    "Suite",
    "SuiteResult",
    "ensure_suite",
    "get_suite",
    "parse_suite_ref",
    "reject_over_ceiling",
    "suite_ceiling",
    "suite_id_for_env",
    "tournament_seed",
]
