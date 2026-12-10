"""AstraData — versioned fuel for the flywheel (dataset_id@rev + FailSlice bank)."""
from __future__ import annotations

from astradata.fail_slice import FailSlice, FailSliceStore
from astradata.grft import (
    BranchPoint,
    FactGraph,
    GRFTHarvester,
    HarvestStats,
    default_extract_facts,
    make_agent_gym_prefix_runner,
)
from astradata.pretrain_corpus import materialize_pretrain_corpus
from astradata.registry import DatasetHandle, ensure_dataset, parse_ref, resolve
from astradata.trajectories import (
    Trajectory,
    TrajectoryStep,
    deduplicate_verified_trajectories,
    export_trajectories_jsonl,
    export_verified_sft_jsonl,
    load_trajectories_jsonl,
)

__all__ = [
    "BranchPoint",
    "DatasetHandle",
    "FactGraph",
    "FailSlice",
    "FailSliceStore",
    "GRFTHarvester",
    "HarvestStats",
    "Trajectory",
    "TrajectoryStep",
    "deduplicate_verified_trajectories",
    "default_extract_facts",
    "ensure_dataset",
    "export_trajectories_jsonl",
    "export_verified_sft_jsonl",
    "load_trajectories_jsonl",
    "make_agent_gym_prefix_runner",
    "materialize_pretrain_corpus",
    "parse_ref",
    "resolve",
]
