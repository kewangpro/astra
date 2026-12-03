"""MLX facade for AstraPreTrain — same execv triad as AstraTune."""
from __future__ import annotations

from typing import Any

from astrarl.mlx_facade import (
    FacadeConfig,
    MLXLearnerFacade,
    kwargs_to_argv as _shared_kwargs_to_argv,
)
from astrapretrain.mlx_learners import CLI_MODULE, ENTRYPOINTS, entrypoint_for

_FACADE_ONLY = frozenset({
    "finetune_dir",
    "python_bin",
    "extra_argv",
    "use_execv",
    "env",
    "cwd",
    "check",
    "gym_id",
    "learner_id",
    "task_type",
    "algorithm",
    "gym",
})


def _map_timesteps(learner_id: str, merged: dict[str, Any], total_timesteps: int) -> None:
    if "iters" not in merged:
        merged["iters"] = int(total_timesteps)


FACADE_CONFIG = FacadeConfig(
    entrypoints=ENTRYPOINTS,
    entrypoint_for=entrypoint_for,
    facade_only=_FACADE_ONLY,
    cli_module=CLI_MODULE,
    flag_aliases={},
    resolve_gym_id=None,
    map_total_timesteps=_map_timesteps,
    unknown_learner_fmt="not an AstraPreTrain MLX learner_id: {learner_id!r}",
    predict_msg_fmt=(
        "{learner_id}: inference is served by product MLX endpoints, "
        "not astrapretrain.MLXLearnerFacade.predict()"
    ),
)


def kwargs_to_argv(kwargs: dict[str, Any]) -> list[str]:
    return _shared_kwargs_to_argv(kwargs, facade_only=_FACADE_ONLY, flag_aliases={})


def make_mlx_facade(learner_id: str, gym: Any = None, **kwargs: Any) -> MLXLearnerFacade:
    return MLXLearnerFacade(learner_id, gym, config=FACADE_CONFIG, **kwargs)


__all__ = ["FACADE_CONFIG", "MLXLearnerFacade", "kwargs_to_argv", "make_mlx_facade"]
