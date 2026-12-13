from __future__ import annotations

from datetime import datetime
from typing import Optional
from pydantic import BaseModel, Field, model_validator
from backend.models.mission import MissionStatus


class MissionCreate(BaseModel):
    goal: Optional[str] = None
    recipe: Optional[str] = None
    task_type: Optional[str] = None
    #: Importable UseCasePlugin module (product). Prefer this or naming the
    #: product / ``use_case: <module>`` in ``goal`` — not recipe HP hardcoding.
    use_case: Optional[str] = None
    target_metric: dict = Field(default_factory=dict)
    autonomy_mode: str = "supervised"
    auto_start: bool = False
    host: Optional[str] = "local"

    @model_validator(mode="after")
    def check_goal_or_recipe(self) -> "MissionCreate":
        if not self.goal and not self.recipe:
            raise ValueError("Either 'goal' or 'recipe' must be provided")
        return self


class MissionUpdate(BaseModel):
    status: Optional[MissionStatus] = None
    current_iteration: Optional[int] = None
    best_metric_value: Optional[str] = None
    best_metric_iteration: Optional[int] = None
    current_metric_value: Optional[str] = None
    current_plan: Optional[dict] = None
    last_checkpoint_path: Optional[str] = None
    error_log: Optional[str] = None
    completed_at: Optional[datetime] = None


class MissionRead(BaseModel):
    model_config = {"from_attributes": True}

    id: str
    goal: str
    task_type: str
    target_metric: dict
    autonomy_mode: str
    status: str
    current_iteration: int
    best_metric_value: Optional[str]
    best_metric_iteration: Optional[int]
    current_metric_value: Optional[str]
    pivot_escalation_count: Optional[int]
    best_policy_kwargs: Optional[dict]
    host: Optional[str] = None
    path_verify: bool = False
    last_checkpoint_path: Optional[str]
    error_log: Optional[str]
    created_at: datetime
    updated_at: datetime
    completed_at: Optional[datetime]
