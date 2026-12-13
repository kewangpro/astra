from __future__ import annotations

import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Optional
from sqlalchemy import String, JSON, DateTime, Text, Integer, Index
from sqlalchemy.orm import Mapped, mapped_column
from backend.database import Base


class MissionStatus(str, Enum):
    PENDING = "pending"
    PLANNING = "planning"
    RUNNING = "running"
    PAUSED = "paused"
    EVALUATING = "evaluating"
    COMPLETED = "completed"
    FAILED = "failed"
    # Target not reached AND PivotEngine.is_converged() is true (escalation
    # maxed, no new best for STALL_ITERS_WITHOUT_BEST). Terminal, like
    # COMPLETED/FAILED — the loop stops and keeps the best checkpoint.
    # Other stops (user cancel, gate reject, max retries, PATCH) are FAILED
    # with an error_log prefix; they must not mint this status.
    STALLED = "stalled"


# error_log prefixes. STALLED is reserved for is_converged(); everything else
# that stops a mission is FAILED with one of these reasons.
ERROR_CONVERGED_BELOW_TARGET = "converged_below_target:"
ERROR_CANCELLED_BY_USER = "cancelled_by_user:"
ERROR_STOPPED_BY_REQUEST = "stopped_by_request:"
ERROR_MAX_RETRIES = "max_retries:"
ERROR_EXECUTION_REJECTED = "execution_rejected:"
ERROR_UNHANDLED = "unhandled_error:"


def is_convergence_stall(error_log: Optional[str]) -> bool:
    return bool(error_log) and error_log.startswith(ERROR_CONVERGED_BELOW_TARGET)


class Mission(Base):
    __tablename__ = "missions"
    __table_args__ = (
        Index("ix_missions_status_created_at", "status", "created_at"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    goal: Mapped[str] = mapped_column(Text, nullable=False)
    task_type: Mapped[str] = mapped_column(String(50), nullable=False)
    target_metric: Mapped[dict] = mapped_column(JSON, default=dict)
    autonomy_mode: Mapped[str] = mapped_column(String(50), default="supervised")
    status: Mapped[str] = mapped_column(String(50), default=MissionStatus.PENDING, index=True)
    current_iteration: Mapped[int] = mapped_column(Integer, default=0)
    best_metric_value: Mapped[Optional[str]] = mapped_column(String(100))
    best_metric_iteration: Mapped[Optional[int]] = mapped_column(Integer)
    current_metric_value: Mapped[Optional[str]] = mapped_column(String(100))
    pivot_escalation_count: Mapped[Optional[int]] = mapped_column(Integer, default=0)
    best_policy_kwargs: Mapped[Optional[dict]] = mapped_column(JSON)
    pivot_pre_best: Mapped[Optional[str]] = mapped_column(String(100))
    current_plan: Mapped[Optional[dict]] = mapped_column(JSON)
    container_id: Mapped[Optional[str]] = mapped_column(String(255))
    subprocess_pid: Mapped[Optional[int]] = mapped_column(Integer)
    remote_pid: Mapped[Optional[int]] = mapped_column(Integer)  # SSHSandbox: pid on settings.sandbox_host
    last_checkpoint_path: Mapped[Optional[str]] = mapped_column(Text)
    error_log: Mapped[Optional[str]] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
    )
    completed_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True))

    @property
    def host(self) -> Optional[str]:
        """Which node this mission's sandbox is/was running on, for the Nodes panel
        and mission grid badge. Derived, not stored — reuses the subprocess_pid/
        remote_pid columns already written by SandboxManager.launch()/recover()."""
        if self.subprocess_pid:
            return "local"
        if self.remote_pid:
            from backend.config import settings
            return settings.sandbox_host or None
        if self.status in ("running", "planning", "evaluating", "pending"):
            from backend.sandbox.manager import _FINETUNE_REMOTE_TASK_TYPES
            from backend.config import settings
            if self.task_type in _FINETUNE_REMOTE_TASK_TYPES and settings.sandbox_host:
                return settings.sandbox_host
            return "local"
        return None

    @property
    def path_verify(self) -> bool:
        """Smoke path-verify: complete on artifacts, not promote metric bars (Phase 152)."""
        plan = self.current_plan if isinstance(self.current_plan, dict) else {}
        return bool(
            plan.get("path_verify")
            or (plan.get("hyperparameters") or {}).get("path_verify")
        )
