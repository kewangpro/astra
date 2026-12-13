"""Phase 152: path_verify completion gate helpers."""
from __future__ import annotations

from backend.models.mission import Mission
from backend.schemas.mission import MissionRead
from backend.services.manifest_generator import generate_manifest
from backend.evaluator.manifest_evaluator import ManifestEvaluator


def test_mission_path_verify_exposed_on_read_model():
    from datetime import datetime, timezone

    now = datetime.now(timezone.utc)
    m = Mission(
        id="pv-ux",
        goal="smoke",
        task_type="rpt",
        target_metric={"reward_rate": 0.01},
        autonomy_mode="supervised",
        status="completed",
        current_iteration=0,
        current_plan={"path_verify": True, "hyperparameters": {"path_verify": True}},
        created_at=now,
        updated_at=now,
    )
    assert m.path_verify is True
    read = MissionRead.model_validate(m)
    assert read.path_verify is True

    m2 = Mission(
        id="promote",
        goal="promote",
        task_type="grpo",
        target_metric={"pass_rate": 0.85},
        autonomy_mode="supervised",
        status="completed",
        current_iteration=0,
        current_plan={"hyperparameters": {}},
        created_at=now,
        updated_at=now,
    )
    assert m2.path_verify is False
    assert MissionRead.model_validate(m2).path_verify is False


def test_path_verify_manifest_complete_without_metrics(tmp_path):
    mission_dir = tmp_path / "missions" / "m1"
    ckpt = mission_dir / "checkpoints" / "best"
    ckpt.mkdir(parents=True)
    (ckpt / "adapters.safetensors").write_bytes(b"x")
    (mission_dir / "checkpoints" / "experiment_manifest.json").write_text("{}")

    manifest = generate_manifest(
        "m1", "path verify", "grpo", {"pass_rate": 0.01}, path_verify=True,
    )
    ManifestEvaluator().evaluate(
        manifest, metrics={}, mission_dir=str(mission_dir), sandbox_ok=True,
    )
    assert manifest.is_complete()


def test_promote_manifest_incomplete_without_metric(tmp_path):
    mission_dir = tmp_path / "missions" / "m2"
    ckpt = mission_dir / "checkpoints" / "best"
    ckpt.mkdir(parents=True)
    (ckpt / "adapters.safetensors").write_bytes(b"x")

    manifest = generate_manifest(
        "m2", "promote", "grpo", {"pass_rate": 0.85}, path_verify=False,
    )
    ManifestEvaluator().evaluate(
        manifest, metrics={}, mission_dir=str(mission_dir), sandbox_ok=True,
    )
    assert not manifest.is_complete()
