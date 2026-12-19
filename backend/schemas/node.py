from __future__ import annotations

from typing import Optional
from pydantic import BaseModel, Field


class NodeMission(BaseModel):
    mission_id: str
    sandbox_id: Optional[str]


class ExternalJob(BaseModel):
    pid: str
    script: str
    model: Optional[str] = None
    adapter_out: Optional[str] = None
    elapsed: Optional[str] = None
    command: str = ""


class NodeStatus(BaseModel):
    host: str
    is_local: bool
    alive: bool
    real_available_gb: Optional[float]
    missions: list[NodeMission]
    external_jobs: list[ExternalJob] = Field(default_factory=list)
