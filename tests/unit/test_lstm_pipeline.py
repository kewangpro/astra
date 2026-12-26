"""Unit tests for from-scratch LSTM SPY missions (task_type: lstm)."""
from __future__ import annotations

import asyncio
import os
from pathlib import Path

import pytest
import yaml

from unittest.mock import AsyncMock

from astraeval.suites.spy_return_mae import SpyReturnMaeSuite
from backend.agent.code_generator import (
    CodeGenerator,
    _ENV_RECIPE,
    _LSTM_LOCAL_WRAPPER,
    _resolve_hyperparams,
    recipe_metric_ceiling,
)
from backend.agent.code_safety_classifier import CodeSafetyClassifier
from backend.agent.lead_agent import _PLAN_SCHEMA
from backend.config import settings
from backend.loop.state_machine import LoopStateMachine, _MAE_RATIO_RE, _MAE_RE
from backend.routers.missions import _infer_task_type_from_goal
from backend.sandbox.manager import _FINETUNE_REMOTE_TASK_TYPES
from backend.services.manifest_generator import (
    _CHECKPOINT_PATTERNS,
    generate_manifest,
    metric_is_lower_better,
)
from backend.trainers import lstm_train as lstm_mod
from backend.trainers.lstm_train import LSTMForecaster, train as lstm_train


def _make_provider(response: str = "pass") -> AsyncMock:
    provider = AsyncMock()
    provider.generate = AsyncMock(return_value=response)
    return provider


def test_lstm_not_finetune_remote():
    assert "lstm" not in _FINETUNE_REMOTE_TASK_TYPES
    assert "lstm" in _CHECKPOINT_PATTERNS
    assert "lstm" in LoopStateMachine._NO_CRYSTALLIZE_TASK_TYPES


def test_lstm_in_plan_schema_enum():
    enum = _PLAN_SCHEMA["properties"]["plan"]["properties"]["task_type"]["enum"]
    assert "lstm" in enum


def test_lstm_task_type_inferred_from_goal():
    assert _infer_task_type_from_goal("Train an LSTM to forecast SPY returns") == "lstm"
    assert _infer_task_type_from_goal("predict stock prices with a recurrent model") == "lstm"


def test_lstm_spy_return_v1_recipe_structure():
    recipe_path = os.path.join(settings.recipes_path, "lstm_spy_return_v1.yaml")
    assert os.path.isfile(recipe_path)
    with open(recipe_path) as f:
        data = yaml.safe_load(f)
    assert data["name"] == "lstm_spy_return_v1"
    assert data["task_type"] == "lstm"
    assert data["dataset_id"] == "spy_daily"
    assert int(data["dataset_rev"]) == 1
    assert data["eval_suite"] == "spy_return_mae"
    assert data["target_metric"]["mae"] == pytest.approx(0.0075)
    assert data["target_metric"]["mae_ratio"] == pytest.approx(1.0)
    assert isinstance(data["metric_ceiling"], dict)
    hp = data["hyperparameters"]
    assert hp["lookback"] == 32
    assert hp["hidden_size"] == 64
    assert hp["epochs"] == 20


def test_env_recipe_maps_lstm():
    assert _ENV_RECIPE["lstm"] == "lstm_spy_return_v1.yaml"
    ceiling = recipe_metric_ceiling("lstm")
    assert ceiling.get("mae") == pytest.approx(0.012)
    assert ceiling.get("mae_ratio") == pytest.approx(1.20)


def test_resolve_hyperparams_lstm_is_recipe_authoritative():
    hp = _resolve_hyperparams("lstm", {"epochs": 999, "hidden_size": 1})
    assert hp["epochs"] == 20
    assert hp["hidden_size"] == 64


def test_lstm_wrapper_invokes_inrepo_module():
    code = _LSTM_LOCAL_WRAPPER.format(
        checkpoint_dir="/tmp/ckpt",
        python_bin="/tmp/.venv/bin/python",
        data_dir="/tmp/data/astradata/spy_daily/1",
        dataset_id="spy_daily",
        dataset_rev="1",
        epochs=20,
        batch_size=64,
        learning_rate=0.001,
        hidden_size=64,
        n_layers=2,
        lookback=32,
        dropout=0.1,
        weight_decay=0.0001,
        seed=42,
    )
    assert "backend.trainers.lstm_train" in code
    assert "--dataset-id" in code
    assert "--lookback" in code
    assert "os.execv(" in code


def test_generate_training_script_lstm_uses_canned_wrapper(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "data_path", str(tmp_path))
    gen = CodeGenerator(_make_provider("SHOULD_NOT_BE_USED"))
    plan = {
        "task_type": "lstm",
        "recipe": "lstm_spy_return_v1",
        "algorithm": "LSTM",
        "target_metric": {"mae": 0.0075, "mae_ratio": 1.0},
        "hyperparameters": {},
        "dataset_id": "spy_daily",
        "dataset_rev": 1,
    }
    path = asyncio.get_event_loop().run_until_complete(
        gen.generate_training_script("lstm-mission-1", plan)
    )
    content = open(path).read()
    assert "backend.trainers.lstm_train" in content
    assert "spy_daily" in content
    gen._provider.generate.assert_not_called()


def test_lstm_mae_regex_ignores_naive_line():
    sample = (
        "epoch 1/20 loss=0.9 MAE: 0.0105 Naive MAE: 0.0155 MAE ratio: 0.6774\n"
        "MAE: 0.006716\nNaive MAE: 0.009818\nMAE ratio: 0.6840\n"
    )
    maes = [float(m.group(1)) for m in _MAE_RE.finditer(sample)]
    ratios = [float(m.group(1)) for m in _MAE_RATIO_RE.finditer(sample)]
    assert 0.0105 in maes
    assert 0.006716 in maes
    assert 0.0155 not in maes
    assert 0.009818 not in maes
    assert 0.6840 in ratios


def test_lstm_mae_from_log_takes_minimum(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "data_path", str(tmp_path))
    mission_id = "lstm-log-1"
    log_dir = tmp_path / "missions" / mission_id
    log_dir.mkdir(parents=True)
    (log_dir / "sandbox.log").write_text(
        "epoch 1 MAE: 0.020 Naive MAE: 0.030 MAE ratio: 0.90\n"
        "MAE: 0.007\nMAE ratio: 0.70\n",
        encoding="utf-8",
    )
    sm = LoopStateMachine.__new__(LoopStateMachine)
    sm._sandbox = None
    assert sm._lstm_mae_from_log(mission_id) == pytest.approx(0.007)
    assert sm._lstm_mae_ratio_from_log(mission_id) == pytest.approx(0.70)


def test_lstm_code_safety_auto_approves_module_execv():
    code = _LSTM_LOCAL_WRAPPER.format(
        checkpoint_dir="/tmp/ckpt",
        python_bin="/tmp/.venv/bin/python",
        data_dir="/tmp/data/astradata/spy_daily/1",
        dataset_id="spy_daily",
        dataset_rev="1",
        epochs=20,
        batch_size=64,
        learning_rate=0.001,
        hidden_size=64,
        n_layers=2,
        lookback=32,
        dropout=0.1,
        weight_decay=0.0001,
        seed=42,
    )
    verdict = CodeSafetyClassifier._static_check(code)
    assert verdict.safe is True
    assert verdict.classifier == "static"


def test_lstm_manifest_uses_pt_pattern_and_lower_is_better():
    assert metric_is_lower_better("mae")
    assert metric_is_lower_better("mae_ratio")
    manifest = generate_manifest(
        "m1", "Train LSTM", "lstm", {"mae": 0.0075, "mae_ratio": 1.0}
    )
    arts = [r for r in manifest.requirements if r.category == "artifact"]
    assert arts
    assert "*.pt" in arts[0].path_pattern
    mae_req = next(r for r in manifest.requirements if r.metric_name == "mae")
    ratio_req = next(r for r in manifest.requirements if r.metric_name == "mae_ratio")
    assert mae_req.operator == "<="
    assert ratio_req.operator == "<="


def test_lstm_model_forward_shapes():
    model = LSTMForecaster(hidden_size=16, n_layers=1, dropout=0.0)
    x = __import__("torch").randn(4, 8, 1)
    pred = model(x)
    assert pred.shape == (4,)


def test_lstm_synthetic_train_smoke(tmp_path):
    out = tmp_path / "ckpt"
    args = lstm_mod.build_argparser().parse_args([
        "--out", str(out),
        "--synthetic",
        "--epochs", "1",
        "--batch-size", "32",
        "--hidden-size", "16",
        "--n-layers", "1",
        "--lookback", "8",
        "--synthetic-rows", "120",
    ])
    lstm_train(args)
    assert (out / "best.pt").is_file()
    assert (out / "last.pt").is_file()
    suite = SpyReturnMaeSuite(suite_rev=1)
    result = suite.run(out / "best.pt")
    assert result.primary_metric == "mae"
    assert result.primary > 0
    assert "mae_ratio" in result.diagnostics
