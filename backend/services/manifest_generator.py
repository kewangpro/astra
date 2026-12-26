"""
ManifestGenerator — Step 7.2.

Generates a RequirementManifest from a mission's goal, task_type,
and target_metric using rule-based logic.

Rules applied (in order):
  1. stability   — training must complete without sandbox errors (always added)
  2. artifact    — checkpoint file must be saved to disk (always added)
  3. performance — one metric_threshold requirement per entry in target_metric
"""
from __future__ import annotations

from backend.models.manifest import Requirement, RequirementManifest
from backend.logging_config import get_logger

logger = get_logger(__name__)

# Checkpoint glob patterns per task type
# rl accepts both SB3 .zip and actor_critic .pth checkpoints
_CHECKPOINT_PATTERNS: dict = {
    "ml":   "checkpoints/model.*",
    "rl":   "checkpoints/*.{zip,pth}",
    "sft":  "checkpoints/*/",
    "dpo":  "checkpoints/best/",
    "grpo": "checkpoints/best/",
    "agrpo": "checkpoints/best/",
    "distill": "checkpoints/best/",
    "rft": "checkpoints/best/",
    "opd": "checkpoints/best/",
    "rlcd": "checkpoints/best/",
    # A prompt mission's artifact is a candidate PROMPT FILE, not an adapter —
    # astra never edits the product's committed conductor prompt, so a winning
    # variant is a proposal a human promotes, not a change astra makes.
    "prompt": "checkpoints/conductor_variant.md",
    "post-training": "checkpoints/*/",
    "star": "checkpoints/best/",
    "rpt": "checkpoints/best/",
    "cpt": "checkpoints/best/",
    # sentence-transformers save layout (modules.json at out root)
    "embed": "checkpoints/modules.json",
    # CrossEncoder also writes config.json; modules.json may be absent — accept either
    "rerank": "checkpoints/config.json",
    # hstu_train.py writes best.pt / last.pt under the mission checkpoint dir.
    "hstu": "checkpoints/*.pt",
    # lstm_train.py writes best.pt / last.pt under the mission checkpoint dir.
    "lstm": "checkpoints/*.pt",
}

# For metrics where lower is better, flip the operator
_LOWER_IS_BETTER = {"eval_loss", "loss", "perplexity", "brier", "ece", "nll", "mae", "mae_ratio"}


def metric_is_lower_better(name: str) -> bool:
    """True for loss-like metrics, including RLCD Brier / ECE / NLL."""
    n = (name or "").strip().lower()
    return n in _LOWER_IS_BETTER or "loss" in n or n == "perplexity"


def generate_manifest(
    mission_id: str,
    goal: str,
    task_type: str,
    target_metric: dict,
    *,
    path_verify: bool = False,
) -> RequirementManifest:
    """Build a RequirementManifest from mission metadata.

    When ``path_verify`` is True (smoke recipes), skip metric_threshold bars so a
    clean train + checkpoint + experiment_manifest completes the mission without
    unreachable cold-1B promote targets (Phase 152 / arXiv:2612.16742).
    """
    reqs: list[Requirement] = []
    req_idx = 1

    def _req_id() -> str:
        nonlocal req_idx
        rid = f"req_{req_idx:03d}"
        req_idx += 1
        return rid

    # ── Stability: sandbox must exit cleanly ──────────────────────────────────
    reqs.append(Requirement(
        id=_req_id(),
        description="Training script completes without runtime errors",
        category="stability",
        check_type="no_sandbox_error",
    ))

    # ── Artifact: checkpoint saved to disk ────────────────────────────────────
    pattern = _CHECKPOINT_PATTERNS.get(task_type, "checkpoints/*")
    reqs.append(Requirement(
        id=_req_id(),
        description=f"Model checkpoint saved to {pattern}",
        category="artifact",
        check_type="file_exists",
        path_pattern=pattern,
    ))

    if path_verify:
        reqs.append(Requirement(
            id=_req_id(),
            description="experiment_manifest.json written under checkpoints/",
            category="artifact",
            check_type="file_exists",
            path_pattern="checkpoints/experiment_manifest.json",
        ))
    else:
        # ── Performance: one requirement per target_metric entry ─────────────
        for metric_name, threshold in target_metric.items():
            operator = "<=" if metric_name in _LOWER_IS_BETTER else ">="
            op_word = "at most" if operator == "<=" else "at least"
            reqs.append(Requirement(
                id=_req_id(),
                description=f"{metric_name} {op_word} {threshold} on validation set",
                category="performance",
                check_type="metric_threshold",
                metric_name=metric_name,
                threshold=float(threshold),
                operator=operator,
            ))

    manifest = RequirementManifest(mission_id=mission_id, requirements=reqs)
    logger.info(
        "ManifestGenerator: generated %d requirements for mission=%s path_verify=%s",
        len(reqs), mission_id, path_verify,
    )
    return manifest
