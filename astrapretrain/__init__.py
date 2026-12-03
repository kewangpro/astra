"""AstraPreTrain — continued pre-training workers.

Owns corpus-fuelled LM pre-training: offline full-sequence CE (CPT, ``mlx_cpt``)
and online prefix GRPO (RPT, ``mlx_rpt``). CPT calls ``mlx_lm.lora`` with the
prompt unmasked. RPT reuses AstraRL's ``collect_group`` and ``grpo_math``.
Routing GRPO stays in AstraRL.
"""
from __future__ import annotations

from astrapretrain.mlx_facade import make_mlx_facade

__all__ = ["make"]


def make(learner_id: str, gym=None, **kwargs):
    """Build an MLX learner facade (``mlx_rpt``)."""
    return make_mlx_facade(learner_id, gym, **kwargs)
