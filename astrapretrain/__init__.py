"""AstraPreTrain — continued pre-training workers.

Owns corpus-fuelled LM pre-training: offline next-token CE (CPT) and online
prefix GRPO (RPT). CPT shares AstraTune's LoRA I/O; RPT reuses AstraRL's
``collect_group`` and ``grpo_math`` and does not become routing GRPO.
"""
from __future__ import annotations

from astrapretrain.mlx_facade import make_mlx_facade

__all__ = ["make"]


def make(learner_id: str, gym=None, **kwargs):
    """Build an MLX learner facade (``mlx_rpt``)."""
    return make_mlx_facade(learner_id, gym, **kwargs)
