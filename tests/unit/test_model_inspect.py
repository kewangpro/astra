"""Inspect-only registry checkpoints (LSTM / HSTU) are not prompt models."""
from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest
import torch
from fastapi import HTTPException

from backend.routers.registry import inspect_model, infer_model
from backend.schemas.model_registry import ModelInferRequest
from backend.services.model_inspect import checkpoint_inspect, local_mission_checkpoint


def test_local_mission_checkpoint_rejects_paths_outside_missions(tmp_path, monkeypatch):
    from backend.config import settings

    monkeypatch.setattr(settings, "data_path", str(tmp_path))
    outsider = tmp_path / "elsewhere" / "best.pt"
    outsider.parent.mkdir()
    outsider.write_bytes(b"x")
    assert local_mission_checkpoint(str(outsider)) is None


def test_checkpoint_inspect_reads_lstm_scalars(tmp_path, monkeypatch):
    from backend.config import settings

    monkeypatch.setattr(settings, "data_path", str(tmp_path))
    ckpt = tmp_path / "missions" / "m1" / "checkpoints" / "best.pt"
    ckpt.parent.mkdir(parents=True)
    torch.save(
        {
            "model": {"w": torch.tensor([1.0])},
            "mae": 0.0067,
            "mae_ratio": 0.68,
            "naive_mae": 0.0098,
            "dataset_id": "spy_daily",
            "dataset_rev": 1,
            "args": {"lookback": 32, "hidden_size": 64, "n_layers": 2, "epochs": 20},
        },
        ckpt,
    )
    got = checkpoint_inspect(str(ckpt), "lstm")
    assert got["metrics"]["mae"] == pytest.approx(0.0067)
    assert got["metrics"]["mae_ratio"] == pytest.approx(0.68)
    assert got["hyperparameters"]["lookback"] == 32
    assert got["dataset_id"] == "spy_daily"
    assert "model" not in got["metrics"]


@pytest.mark.asyncio
async def test_inspect_model_returns_lstm_copy_and_targets():
    record = MagicMock()
    record.id = "dde23a50-ea31-477e-a756-50449ead3c83"
    record.domain = "lstm"
    record.checkpoint_path = None
    record.weights_path = None
    record.best_metric_name = "mae"
    record.best_metric_value = 0.00672
    record.extra_metadata = {"mission_id": "707ce3f3-ec77-4326-8a8c-6e7555adc513"}

    mission = MagicMock()
    mission.target_metric = {"mae": 0.0075, "mae_ratio": 1.0}
    mission.current_plan = {
        "eval_suite": "spy_return_mae",
        "dataset_id": "spy_daily",
        "dataset_rev": 1,
    }

    db = AsyncMock()

    async def _get(model, key):
        if key == record.id:
            return record
        if key == "707ce3f3-ec77-4326-8a8c-6e7555adc513":
            return mission
        return None

    db.get = AsyncMock(side_effect=_get)
    payload = await inspect_model(record.id, db=db)
    assert payload.surface == "inspect"
    assert "SPY" in payload.title
    assert payload.metrics["mae"] == pytest.approx(0.00672)
    assert payload.target_metric["mae"] == pytest.approx(0.0075)
    assert payload.suite_id == "spy_return_mae"


@pytest.mark.asyncio
async def test_infer_rejects_inspect_only_lstm():
    record = MagicMock()
    record.id = "dde23a50"
    record.domain = "lstm"
    db = AsyncMock()
    db.get = AsyncMock(return_value=record)
    with pytest.raises(HTTPException) as ei:
        await infer_model(record.id, ModelInferRequest(prompt="hello"), db=db)
    assert ei.value.status_code == 400
    assert "inspect-only" in str(ei.value.detail)
