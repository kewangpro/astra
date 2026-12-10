"""Multi-turn trajectory schema and SFT export helpers (AstraData).

Provides a canonical, serializable representation for multi-turn tool/search
trajectories shared by G-RFT synthesis (``astradata.grft``), offline SFT
(``astratune``), and multi-turn Agentic RL (``astrarl.train_grpo_traj``).
"""
from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence, Union


@dataclass(frozen=True)
class TrajectoryStep:
    """One assistant action + tool/environment observation turn."""

    turn: int
    action: str
    action_text: str
    observation: str
    facts: tuple[str, ...] = ()
    step_reward: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "turn": int(self.turn),
            "action": str(self.action),
            "action_text": str(self.action_text),
            "observation": str(self.observation),
            "facts": list(self.facts),
            "step_reward": float(self.step_reward),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TrajectoryStep":
        return cls(
            turn=int(data.get("turn", 0)),
            action=str(data.get("action", "")),
            action_text=str(data.get("action_text", data.get("action", ""))),
            observation=str(data.get("observation", "")),
            facts=tuple(str(f) for f in (data.get("facts") or ())),
            step_reward=float(data.get("step_reward", 0.0) or 0.0),
        )


def _trajectory_fingerprint(task_id: str, steps: Sequence[TrajectoryStep]) -> str:
    h = hashlib.sha256()
    h.update(str(task_id).encode("utf-8"))
    for s in steps:
        h.update(b"\x00")
        h.update(f"{s.turn}:{s.action}:{s.action_text}:{s.observation}".encode("utf-8"))
    return h.hexdigest()[:16]


@dataclass(frozen=True)
class Trajectory:
    """A complete or partial multi-turn interaction trace."""

    task_id: str
    prompt: str
    steps: tuple[TrajectoryStep, ...]
    outcome_reward: float
    success: bool
    trajectory_id: str = ""
    parent_trajectory_id: Optional[str] = None
    branch_turn: Optional[int] = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.trajectory_id:
            object.__setattr__(
                self,
                "trajectory_id",
                _trajectory_fingerprint(self.task_id, self.steps),
            )

    @property
    def action_signature(self) -> tuple[str, ...]:
        return tuple(s.action for s in self.steps)

    def to_dict(self) -> dict[str, Any]:
        return {
            "trajectory_id": self.trajectory_id,
            "task_id": self.task_id,
            "prompt": self.prompt,
            "steps": [s.to_dict() for s in self.steps],
            "outcome_reward": float(self.outcome_reward),
            "success": bool(self.success),
            "parent_trajectory_id": self.parent_trajectory_id,
            "branch_turn": self.branch_turn,
            "metadata": dict(self.metadata or {}),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Trajectory":
        steps = tuple(TrajectoryStep.from_dict(s) for s in (data.get("steps") or ()))
        return cls(
            trajectory_id=str(data.get("trajectory_id") or ""),
            task_id=str(data.get("task_id") or ""),
            prompt=str(data.get("prompt") or ""),
            steps=steps,
            outcome_reward=float(data.get("outcome_reward", 0.0) or 0.0),
            success=bool(data.get("success", False)),
            parent_trajectory_id=data.get("parent_trajectory_id"),
            branch_turn=data.get("branch_turn"),
            metadata=dict(data.get("metadata") or {}),
        )

    def to_sft_messages(
        self,
        *,
        system_prompt: Optional[str] = None,
    ) -> dict[str, Any]:
        """Convert to chat ``{"messages": [...]}`` format consumed by AstraTune SFT."""
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": self.prompt})
        for idx, step in enumerate(self.steps):
            messages.append({"role": "assistant", "content": step.action_text or step.action})
            # Append tool observation as next user turn unless this is the final step.
            if step.observation and idx < len(self.steps) - 1:
                messages.append({"role": "user", "content": f"Observation: {step.observation}"})
        return {
            "messages": messages,
            "task_id": self.task_id,
            "trajectory_id": self.trajectory_id,
            "outcome_reward": float(self.outcome_reward),
        }


def export_trajectories_jsonl(
    trajectories: Iterable[Trajectory],
    path: Union[str, Path],
) -> int:
    """Write trajectories to JSONL; returns number of rows written."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with open(out, "w", encoding="utf-8") as fh:
        for traj in trajectories:
            fh.write(json.dumps(traj.to_dict(), ensure_ascii=False) + "\n")
            count += 1
    return count


def load_trajectories_jsonl(path: Union[str, Path]) -> list[Trajectory]:
    """Load trajectories from a JSONL file."""
    src = Path(path)
    if not src.is_file():
        return []
    rows: list[Trajectory] = []
    for line in src.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rows.append(Trajectory.from_dict(json.loads(line)))
    return rows


def deduplicate_verified_trajectories(
    trajectories: Iterable[Trajectory],
) -> list[Trajectory]:
    """Keep verifier-passing trajectories deduplicated by ``(task_id, action_signature)``."""
    best_by_key: dict[tuple[str, tuple[str, ...]], Trajectory] = {}
    for traj in trajectories:
        if not traj.success:
            continue
        key = (traj.task_id, traj.action_signature)
        prev = best_by_key.get(key)
        if prev is None or float(traj.outcome_reward) > float(prev.outcome_reward):
            best_by_key[key] = traj
    return list(best_by_key.values())


def export_verified_sft_jsonl(
    trajectories: Iterable[Trajectory],
    out_dir: Union[str, Path],
    *,
    system_prompt: Optional[str] = None,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> dict[str, Any]:
    """Export deduplicated verified trajectories as ``train.jsonl`` / ``valid.jsonl``."""
    verified = deduplicate_verified_trajectories(trajectories)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    rng = random.Random(int(seed))
    shuffled = list(verified)
    rng.shuffle(shuffled)

    n_total = len(shuffled)
    if n_total <= 1:
        val_rows: list[Trajectory] = []
        train_rows = shuffled
    else:
        n_val = max(1, int(round(n_total * float(val_ratio))))
        if n_val >= n_total:
            n_val = 1
        val_rows = shuffled[:n_val]
        train_rows = shuffled[n_val:]

    train_path = out / "train.jsonl"
    valid_path = out / "valid.jsonl"

    with open(train_path, "w", encoding="utf-8") as fh:
        for traj in train_rows:
            fh.write(json.dumps(traj.to_sft_messages(system_prompt=system_prompt), ensure_ascii=False) + "\n")
    with open(valid_path, "w", encoding="utf-8") as fh:
        for traj in val_rows:
            fh.write(json.dumps(traj.to_sft_messages(system_prompt=system_prompt), ensure_ascii=False) + "\n")

    return {
        "train_path": str(train_path),
        "valid_path": str(valid_path),
        "n_total": n_total,
        "n_train": len(train_rows),
        "n_valid": len(val_rows),
    }
