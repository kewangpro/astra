"""Registry of AstraPreTrain MLX learner entrypoints."""
from __future__ import annotations

ENTRYPOINTS = {
    "mlx_cpt": "cpt",
    "mlx_rpt": "rpt",
}

CLI_MODULE = "astrapretrain.cli"


def entrypoint_for(learner_id: str) -> str:
    try:
        return ENTRYPOINTS[learner_id]
    except KeyError as exc:
        raise ValueError(
            f"not an AstraPreTrain MLX learner_id: {learner_id!r}"
        ) from exc
