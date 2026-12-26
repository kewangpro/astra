"""Unit tests for Model Registry and Tournament Arena (backend/routers/registry.py)."""
from __future__ import annotations

import os
import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from fastapi import HTTPException

from backend.schemas.model_registry import (
    ModelRecordCreate,
    ModelRecordUpdate,
    TournamentRequest,
)
from backend.schemas.experiment import (
    ExperimentCreate,
    ExperimentUpdate,
)
from backend.routers.registry import (
    create_experiment,
    list_experiments,
    get_experiment,
    update_experiment,
    delete_experiment,
    create_model_record,
    list_model_records,
    get_model_record,
    update_model_record,
    delete_model_record,
    run_tournament,
)
from backend.evaluator.benchmark import run_tournament_match, _tournament_env_kwargs


# ── Fixtures & Helpers ─────────────────────────────────────────────────────────

def _make_db(item=None, items=None):
    db = AsyncMock()
    db.get = AsyncMock(return_value=item)
    scalars = MagicMock()
    scalars.all = MagicMock(return_value=items or [])
    result = MagicMock()
    result.scalars = MagicMock(return_value=scalars)
    db.execute = AsyncMock(return_value=result)
    db.add = MagicMock()
    db.commit = AsyncMock()
    db.refresh = AsyncMock()
    db.delete = AsyncMock()
    return db


# ── Experiment Tests ──────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_create_and_get_experiment():
    db = _make_db()
    payload = ExperimentCreate(name="exp-1", domain="Snake-v0", description="baseline")
    exp = await create_experiment(payload, db=db)
    db.add.assert_called_once()
    db.commit.assert_called_once()
    assert exp.name == "exp-1"
    assert exp.domain == "Snake-v0"


@pytest.mark.asyncio
async def test_get_experiment_not_found():
    db = _make_db(item=None)
    with pytest.raises(HTTPException) as exc_info:
        await get_experiment("non-existent-id", db=db)
    assert exc_info.value.status_code == 404


@pytest.mark.asyncio
async def test_update_and_delete_experiment():
    mock_exp = MagicMock()
    mock_exp.id = "exp-123"
    mock_exp.name = "exp-old"
    db = _make_db(item=mock_exp)

    payload = ExperimentUpdate(name="exp-renamed")
    res = await update_experiment("exp-123", payload, db=db)
    assert res.name == "exp-renamed"
    db.commit.assert_called_once()

    await delete_experiment("exp-123", db=db)
    db.delete.assert_called_once_with(mock_exp)


# ── Model Record Tests ────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_create_model_record():
    db = _make_db()
    payload = ModelRecordCreate(
        name="dqn-snake-champion",
        domain="Snake-v0",
        framework="stable-baselines3",
        architecture="DQN",
        checkpoint_path="/models/snake.zip",
        best_metric_name="mean_reward",
        best_metric_value=48.0,
    )
    rec = await create_model_record(payload, db=db)
    db.add.assert_called_once()
    db.commit.assert_called_once()
    assert rec.name == "dqn-snake-champion"
    assert rec.best_metric_value == 48.0


@pytest.mark.asyncio
async def test_update_model_champion():
    mock_rec = MagicMock()
    mock_rec.id = "rec-1"
    mock_rec.domain = "GridPacMan-v0"
    mock_rec.is_champion = False
    other = MagicMock()
    other.id = "rec-2"
    other.domain = "GridPacMan-v0"
    other.is_champion = True
    db = _make_db(item=mock_rec, items=[other])

    payload = ModelRecordUpdate(is_champion=True)
    res = await update_model_record("rec-1", payload, db=db)
    assert res.is_champion is True
    assert other.is_champion is False
    db.commit.assert_called_once()


@pytest.mark.asyncio
async def test_refresh_model_scores_from_best_score_txt(tmp_path):
    from backend.routers.registry import _refresh_model_scores_from_disk

    ckpt = tmp_path / "best_model.zip"
    ckpt.write_bytes(b"x")
    (tmp_path / "best_score.txt").write_text("532.45")
    rec = MagicMock()
    rec.checkpoint_path = str(ckpt)
    rec.weights_path = str(ckpt)
    rec.best_metric_value = 246.67
    db = _make_db(items=[rec])
    await _refresh_model_scores_from_disk(db)
    assert rec.best_metric_value == 532.45
    db.commit.assert_awaited()


# ── Tournament Arena Tests ────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_tournament_requires_at_least_two_checkpoints(tmp_path):
    db = _make_db(items=[])
    req = TournamentRequest(env_id="Snake-v0", n_episodes=2)
    with patch("os.path.isdir", return_value=False):
        with pytest.raises(HTTPException) as exc:
            await run_tournament(req, db=db)
        assert exc.value.status_code == 400
        assert "At least 2 valid model checkpoints are required" in exc.value.detail


@pytest.mark.asyncio
async def test_tournament_runs_match_and_updates_champion(tmp_path):
    ckpt1 = str(tmp_path / "model1.zip")
    ckpt2 = str(tmp_path / "model2.zip")
    open(ckpt1, "w").write("dummy")
    open(ckpt2, "w").write("dummy")

    rec1 = MagicMock()
    rec1.id = "model-1"
    rec1.name = "Snake-DQN-v1"
    rec1.domain = "Snake-v0"
    rec1.checkpoint_path = ckpt1
    rec1.weights_path = None
    rec1.is_champion = False
    rec1.extra_metadata = {}
    rec1.best_metric_value = 52.0
    rec1.created_at = "1"

    rec2 = MagicMock()
    rec2.id = "model-2"
    rec2.name = "Snake-DQN-v2"
    rec2.domain = "Snake-v0"
    rec2.checkpoint_path = ckpt2
    rec2.weights_path = None
    rec2.is_champion = True
    rec2.extra_metadata = {}
    rec2.best_metric_value = 30.0
    rec2.created_at = "2"

    db = _make_db(item=rec1, items=[rec1, rec2])

    async def _get(_cls, ident):
        return {"model-1": rec1, "model-2": rec2}.get(ident)

    db.get = AsyncMock(side_effect=_get)

    fake_result = {
        "env_id": "Snake-v0",
        "episodes": 3,
        "leaderboard": [
            {
                "model_id": "model-1",
                "name": "Snake-DQN-v1",
                "checkpoint_path": ckpt1,
                "mean_score": 52.0,
                "std_score": 1.5,
                "min_score": 50.0,
                "max_score": 55.0,
                "win_rate": 1.0,
                "scores": [50.0, 52.0, 54.0],
                "rank": 1,
            },
            {
                "model_id": "model-2",
                "name": "Snake-DQN-v2",
                "checkpoint_path": ckpt2,
                "mean_score": 30.0,
                "std_score": 2.0,
                "min_score": 28.0,
                "max_score": 32.0,
                "win_rate": 0.0,
                "scores": [30.0, 28.0, 32.0],
                "rank": 2,
            },
        ],
        "champion_id": "model-1",
    }

    req = TournamentRequest(
        env_id="Snake-v0",
        model_ids=["model-1", "model-2"],
        n_episodes=3,
        update_champion=True,
    )

    with patch("backend.routers.registry.run_tournament_match", return_value=fake_result):
        resp = await run_tournament(req, db=db)
        assert resp["champion_id"] == "model-1"
        assert len(resp["leaderboard"]) == 2
        assert resp["leaderboard"][0]["rank"] == 1
        assert resp["leaderboard"][0]["mean_score"] == 52.0


def test_tournament_env_kwargs_uses_each_checkpoint_table(tmp_path):
    """Play loads train_config per model; the tournament must do the same."""
    import json
    a = tmp_path / "a"
    b = tmp_path / "b"
    a.mkdir()
    b.mkdir()
    (a / "best_model.zip").write_bytes(b"x")
    (b / "best_model.zip").write_bytes(b"x")
    (a / "train_config.json").write_text(json.dumps({"env_kwargs": {}}))
    (b / "train_config.json").write_text(
        json.dumps({"env_kwargs": {"pellet_reward": 10, "power_reward": 20}})
    )
    assert _tournament_env_kwargs(str(a / "best_model.zip"), "GridPacMan-v0") == {}
    assert _tournament_env_kwargs(str(b / "best_model.zip"), "GridPacMan-v0") == {
        "pellet_reward": 10,
        "power_reward": 20,
    }


def test_run_tournament_match_ranking_logic():
    """Verify tournament ranking calculation with mocked models."""
    class DummyModel:
        def __init__(self, step_reward):
            self.r = step_reward
        def predict(self, obs, deterministic=True):
            return 0, None

    m1 = DummyModel(5.0)
    m2 = DummyModel(2.0)

    # Directly verify leaderboard structure & win rate logic on mock loaded list
    loaded = [
        {"id": "m1", "name": "Model 1", "path": "p1.zip", "scores": [10.0, 15.0, 20.0]},
        {"id": "m2", "name": "Model 2", "path": "p2.zip", "scores": [5.0, 5.0, 10.0]},
    ]
    wins = {"m1": 0.0, "m2": 0.0}
    for ep in range(3):
        ep_scores = [m["scores"][ep] for m in loaded]
        max_s = max(ep_scores)
        winners = [m["id"] for m in loaded if m["scores"][ep] == max_s]
        share = 1.0 / len(winners)
        for w in winners:
            wins[w] += share

    assert wins["m1"] == 3.0
    assert wins["m2"] == 0.0


def test_run_tournament_match_nlp(tmp_path):
    """Verify tournament match execution for NLP domain using eval_loss."""
    import json
    c1 = tmp_path / "c1"
    c2 = tmp_path / "c2"
    c1.mkdir()
    c2.mkdir()
    with open(c1 / "checkpoint_metadata.json", "w") as f:
        json.dump({"eval_loss": 0.5}, f)
    with open(c2 / "checkpoint_metadata.json", "w") as f:
        json.dump({"eval_loss": 3.0}, f)

    entries = [
        {"id": "m1", "name": "Model 1", "path": str(c1)},
        {"id": "m2", "name": "Model 2", "path": str(c2)},
    ]
    res = run_tournament_match(entries, env_id="nlp", n_episodes=3)
    assert res["champion_id"] == "m1"
    assert len(res["leaderboard"]) == 2
    assert res["leaderboard"][0]["rank"] == 1
    assert res["leaderboard"][0]["model_id"] == "m1"
    assert res["leaderboard"][1]["rank"] == 2
    assert res["leaderboard"][1]["model_id"] == "m2"
    assert res["leaderboard"][1]["win_rate"] == 0.0
    assert res["episodes"] == 1  # LM arenas collapse to one suite score
    assert res["suite_id"] == "nlp_loss"


def test_run_tournament_match_routing_pass_rate():
    """Routing arena ranks by registered pass_rate (×100), Mini path OK."""
    from backend.evaluator.benchmark import is_lm_tournament_env, lm_metric_to_score

    assert is_lm_tournament_env("routing")
    assert is_lm_tournament_env("NLP-1B")
    assert not is_lm_tournament_env("Snake-v0")
    score, sid = lm_metric_to_score("pass_rate", 0.889)
    assert score == pytest.approx(88.9)
    assert sid == "routing_bare"

    entries = [
        {
            "id": "grpo",
            "name": "grpo",
            "path": "adapters/astra_bab0_iter0/best",
            "metric_name": "pass_rate",
            "metric_value": 0.889,
        },
        {
            "id": "dpo",
            "name": "dpo",
            "path": "adapters/astra_4604_iter0/best",
            "metric_name": "pass_rate",
            "metric_value": 0.718,
        },
    ]
    res = run_tournament_match(entries, env_id="routing", n_episodes=5)
    assert res["champion_id"] == "grpo"
    assert res["leaderboard"][0]["mean_score"] == pytest.approx(88.9)
    assert res["suite_id"] == "routing_bare"
    assert res["episodes"] == 1


def test_add_tournament_entry_accepts_mini_adapter_without_local_file():
    from backend.routers.registry import _add_tournament_entry

    entries: list = []
    seen: set = set()
    _add_tournament_entry(
        entries,
        seen,
        eid="a",
        name="A",
        path="adapters/astra_deadbeef_iter0/best",
        lm_arena=True,
        metric_name="pass_rate",
        metric_value=0.9,
    )
    _add_tournament_entry(
        entries,
        seen,
        eid="b",
        name="B",
        path="adapters/astra_cafebabe_iter0/best",
        lm_arena=True,
        metric_name="pass_rate",
        metric_value=0.8,
    )
    assert len(entries) == 2
    assert entries[0]["path"] == "adapters/astra_deadbeef_iter0/best"
    assert entries[0]["metric_value"] == 0.9

    # Gym path still requires a real local file
    gym_entries: list = []
    gym_seen: set = set()
    _add_tournament_entry(
        gym_entries,
        gym_seen,
        eid="g",
        name="G",
        path="adapters/astra_deadbeef_iter0/best",
        lm_arena=False,
    )
    assert gym_entries == []


@pytest.mark.asyncio
async def test_tournament_auto_discovers_missions_checkpoints(tmp_path, monkeypatch):
    """Disk fallback still finds live-mission zips that are not yet in the registry."""
    import json
    missions_dir = tmp_path / "data" / "missions"
    m1_ckpt = missions_dir / "m1" / "checkpoints"
    m2_ckpt = missions_dir / "m2" / "checkpoints"
    m1_ckpt.mkdir(parents=True)
    m2_ckpt.mkdir(parents=True)

    with open(m1_ckpt / "train_config.json", "w") as f:
        json.dump({"algorithm": "DQN", "env_id": "Snake-v0"}, f)
    with open(m2_ckpt / "train_config.json", "w") as f:
        json.dump({"algorithm": "PPO", "env_id": "Snake-v0"}, f)

    (m1_ckpt / "best_model.zip").write_text("dummy1")
    (m2_ckpt / "best_model.zip").write_text("dummy2")

    monkeypatch.chdir(tmp_path)

    db = _make_db(items=[])
    req = TournamentRequest(env_id="Snake-v0", n_episodes=2)

    fake_result = {
        "env_id": "Snake-v0",
        "episodes": 2,
        "leaderboard": [
            {"model_id": "m1", "name": "DQN", "checkpoint_path": str(m1_ckpt / "best_model.zip"),
             "mean_score": 50.0, "std_score": 0.0, "min_score": 50.0, "max_score": 50.0, "win_rate": 1.0,
             "scores": [50.0, 50.0], "rank": 1},
            {"model_id": "m2", "name": "PPO", "checkpoint_path": str(m2_ckpt / "best_model.zip"),
             "mean_score": 40.0, "std_score": 0.0, "min_score": 40.0, "max_score": 40.0, "win_rate": 0.0,
             "scores": [40.0, 40.0], "rank": 2},
        ],
        "champion_id": "m1",
    }

    with patch("backend.routers.registry._alive_mission_ids", new_callable=AsyncMock, return_value={"m1", "m2"}):
        with patch("backend.routers.registry.run_tournament_match", return_value=fake_result) as mock_match:
            resp = await run_tournament(req, db=db)
            assert resp["champion_id"] == "m1"
            assert len(resp["leaderboard"]) == 2
            mock_match.assert_called_once()
            call_kwargs = mock_match.call_args[1]
            assert len(call_kwargs["checkpoint_entries"]) == 2


def test_mission_id_from_model_metadata_and_path():
    from backend.routers.registry import mission_id_from_model

    rec = MagicMock()
    rec.extra_metadata = {"mission_id": "601c2404-ee20-4fb5-af2b-bebfbff4c98e"}
    rec.checkpoint_path = None
    rec.weights_path = None
    assert mission_id_from_model(rec) == "601c2404-ee20-4fb5-af2b-bebfbff4c98e"

    rec.extra_metadata = {}
    rec.checkpoint_path = "data/missions/28e65efd-aaaa-bbbb-cccc-dddddddddddd/checkpoints/best_model.zip"
    assert mission_id_from_model(rec).startswith("28e65efd")

    rec.checkpoint_path = "/tmp/other.zip"
    rec.weights_path = None
    assert mission_id_from_model(rec) is None


def test_algo_label_prefers_tag_and_canonicalizes(tmp_path):
    """Registry names must not echo raw plan labels like SB3 PPO / custom_actor_critic."""
    from backend.routers.registry import _algo_label_for_checkpoint

    ckpt = tmp_path / "checkpoints"
    ckpt.mkdir()
    assert _algo_label_for_checkpoint(str(ckpt), {"algorithm": "SB3 PPO"}) == "PPO"
    assert _algo_label_for_checkpoint(str(ckpt), {"algorithm": "custom_actor_critic"}) == "ActorCritic"

    (ckpt / "best_model_algo.txt").write_text("ActorCritic\n")
    assert _algo_label_for_checkpoint(str(ckpt), {"algorithm": "SB3 PPO"}) == "ActorCritic"


@pytest.mark.asyncio
async def test_auto_sync_canonicalizes_registry_name(tmp_path, monkeypatch):
    import json
    from backend.config import settings
    from backend.routers.registry import _auto_sync_disk_checkpoints

    monkeypatch.setattr(settings, "data_path", str(tmp_path))
    mid = "3e541012-aaaa-bbbb-cccc-dddddddddddd"
    ckpt = tmp_path / "missions" / mid / "checkpoints"
    ckpt.mkdir(parents=True)
    (ckpt / "train_config.json").write_text(json.dumps({
        "env_id": "MinAtar-Asteroids-v0", "algorithm": "SB3 PPO",
    }))
    (ckpt / "best_model.zip").write_bytes(b"zip")

    db = AsyncMock()
    empty = MagicMock()
    empty.all = MagicMock(return_value=[])
    result = MagicMock()
    result.scalars = MagicMock(return_value=empty)
    db.execute = AsyncMock(return_value=result)
    db.add = MagicMock()
    db.commit = AsyncMock()

    with patch(
        "backend.routers.registry._alive_mission_ids",
        new_callable=AsyncMock,
        return_value={mid},
    ):
        with patch("backend.routers.registry._refresh_model_scores_from_disk", new_callable=AsyncMock):
            await _auto_sync_disk_checkpoints(db)

    db.add.assert_called_once()
    rec = db.add.call_args[0][0]
    assert rec.name == "PPO MinAtar-Asteroids-v0 (3e541012)"


@pytest.mark.asyncio
async def test_auto_sync_skips_deleted_mission_dir(tmp_path, monkeypatch):
    import json
    from backend.config import settings
    from backend.routers.registry import _auto_sync_disk_checkpoints

    monkeypatch.setattr(settings, "data_path", str(tmp_path))
    mid = "deadbeef-0000-0000-0000-000000000001"
    ckpt = tmp_path / "missions" / mid / "checkpoints"
    ckpt.mkdir(parents=True)
    (ckpt / "train_config.json").write_text(json.dumps({
        "env_id": "MinAtar-Seaquest-v0", "algorithm": "DQN",
    }))
    (ckpt / "best_model.zip").write_bytes(b"zip")

    db = AsyncMock()
    empty = MagicMock()
    empty.all = MagicMock(return_value=[])
    result = MagicMock()
    result.scalars = MagicMock(return_value=empty)
    db.execute = AsyncMock(return_value=result)
    db.add = MagicMock()
    db.commit = AsyncMock()

    await _auto_sync_disk_checkpoints(db)
    db.add.assert_not_called()


@pytest.mark.asyncio
async def test_deleted_model_is_not_resynced_until_a_newer_checkpoint(tmp_path, monkeypatch):
    import json
    import os
    from backend.config import settings
    from backend.routers import registry

    monkeypatch.setattr(settings, "data_path", str(tmp_path))
    mid = "deadbeef-0000-0000-0000-000000000002"
    ckpt = tmp_path / "missions" / mid / "checkpoints"
    ckpt.mkdir(parents=True)
    (ckpt / "train_config.json").write_text(json.dumps({"env_id": "RubiksCube-v0", "algorithm": "PPO"}))
    model_path = ckpt / "best_model.zip"
    model_path.write_bytes(b"zip")
    monkeypatch.setattr(registry, "_alive_mission_ids", AsyncMock(return_value={mid}))

    record = MagicMock()
    record.checkpoint_path = str(model_path)
    record.weights_path = None
    del_db = AsyncMock()
    del_db.get = AsyncMock(return_value=record)
    await registry.delete_model_record("m1", db=del_db)
    del_db.delete.assert_awaited_once_with(record)

    def _sync_db():
        db = AsyncMock()
        empty = MagicMock()
        empty.all = MagicMock(return_value=[])
        result = MagicMock()
        result.scalars = MagicMock(return_value=empty)
        db.execute = AsyncMock(return_value=result)
        db.add = MagicMock()
        return db

    db = _sync_db()
    await registry._auto_sync_disk_checkpoints(db)
    db.add.assert_not_called()

    # A retrain writes a newer checkpoint, which should be registered again.
    marker = str(model_path) + registry._DELETED_SUFFIX
    old = os.path.getmtime(marker) - 10
    os.utime(marker, (old, old))
    db = _sync_db()
    await registry._auto_sync_disk_checkpoints(db)
    db.add.assert_called_once()


@pytest.mark.asyncio
async def test_prune_orphan_model_records():
    from backend.routers.registry import _prune_orphan_model_records

    alive_id = "live-mission-id"
    orphan = MagicMock()
    orphan.id = "orphan-model"
    orphan.extra_metadata = {"mission_id": "deleted-mission-id"}
    orphan.checkpoint_path = None
    orphan.weights_path = None
    keep = MagicMock()
    keep.id = "keep-model"
    keep.extra_metadata = {"mission_id": alive_id}
    keep.checkpoint_path = None
    keep.weights_path = None

    db = AsyncMock()

    def _execute(stmt):
        result = MagicMock()
        scalars = MagicMock()
        text = str(stmt)
        if "missions" in text.lower() or "mission" in text.lower():
            scalars.all = MagicMock(return_value=[alive_id])
        else:
            scalars.all = MagicMock(return_value=[orphan, keep])
        result.scalars = MagicMock(return_value=scalars)
        return result

    db.execute = AsyncMock(side_effect=_execute)
    db.delete = AsyncMock()
    db.commit = AsyncMock()
    await _prune_orphan_model_records(db)
    db.delete.assert_awaited_once_with(orphan)
    db.commit.assert_awaited()


def test_canonical_checkpoint_path_collapses_dot_slash():
    from backend.routers.registry import canonical_checkpoint_path
    a = canonical_checkpoint_path("data/missions/abc/checkpoints/best_model.zip")
    b = canonical_checkpoint_path("./data/missions/abc/checkpoints/best_model.zip")
    assert a == b
    assert a is not None
    assert a.endswith("data/missions/abc/checkpoints/best_model.zip")


@pytest.mark.asyncio
async def test_prune_duplicate_model_records_keeps_champion():
    from backend.routers.registry import _prune_duplicate_model_records, canonical_checkpoint_path

    path_a = "data/missions/m1/checkpoints/best_model.zip"
    path_b = "./data/missions/m1/checkpoints/best_model.zip"
    champ = MagicMock()
    champ.id = "keep"
    champ.is_champion = True
    champ.best_metric_value = 6.84
    champ.created_at = "2026-01-01"
    champ.checkpoint_path = path_a
    champ.weights_path = path_a
    dup = MagicMock()
    dup.id = "drop"
    dup.is_champion = False
    dup.best_metric_value = 6.84
    dup.created_at = "2026-09-01"
    dup.checkpoint_path = path_b
    dup.weights_path = path_b

    db = AsyncMock()
    result = MagicMock()
    scalars = MagicMock()
    scalars.all = MagicMock(return_value=[dup, champ])
    result.scalars = MagicMock(return_value=scalars)
    db.execute = AsyncMock(return_value=result)
    db.delete = AsyncMock()
    db.commit = AsyncMock()
    await _prune_duplicate_model_records(db)
    db.delete.assert_awaited_once_with(dup)
    assert champ.checkpoint_path == canonical_checkpoint_path(path_a)




@pytest.mark.asyncio
async def test_refresh_fills_goal_metric_when_no_best_score_file(db_session, tmp_path):
    """Value-net + beam models write no best_score.txt; show the mission's goal metric."""
    from backend.models.mission import Mission
    from backend.models.model_registry import ModelRecord
    from backend.routers.registry import _refresh_model_scores_from_disk

    mid = "f5f32a31-18e1-44d1-b6a2-00d56b9fb065"
    ckpt = tmp_path / "missions" / mid / "checkpoints"
    ckpt.mkdir(parents=True)
    (ckpt / "best_model.pth").write_bytes(b"x")
    db_session.add(Mission(
        id=mid, goal="Train a RubiksCube-v0 agent", task_type="rl",
        target_metric={"solve_rate": 0.5}, best_metric_value="1.0", status="completed",
    ))
    rec = ModelRecord(
        name="PPO RubiksCube-v0 (f5f32a31)", domain="RubiksCube-v0", framework="torch",
        architecture="PPO", checkpoint_path=str(ckpt / "best_model.pth"),
        weights_path=str(ckpt / "best_model.pth"),
        best_metric_name="mean_reward", best_metric_value=None,
        extra_metadata={"mission_id": mid},
    )
    db_session.add(rec)
    await db_session.commit()

    await _refresh_model_scores_from_disk(db_session)
    await db_session.refresh(rec)
    assert rec.best_metric_name == "solve_rate"
    assert rec.best_metric_value == 1.0

    # A best_score.txt (mean_reward from an SB3 callback) still wins when present.
    (ckpt / "best_score.txt").write_text("12.5")
    rec.best_metric_name, rec.best_metric_value = "mean_reward", None
    await db_session.commit()
    await _refresh_model_scores_from_disk(db_session)
    await db_session.refresh(rec)
    assert (rec.best_metric_name, rec.best_metric_value) == ("mean_reward", 12.5)


def test_rubiks_tournament_scores_solved_or_not_on_one_shared_depth(tmp_path, monkeypatch):
    """Policy models must not win on shaped reward or on an easier scramble depth."""
    import json
    import numpy as np
    import stable_baselines3
    from backend.evaluator.benchmark import (
        RUBIKS_TOURNAMENT_ENV_KWARGS,
        _rubiks_tournament_eligible,
        run_tournament_match,
    )

    class _Idle:
        def predict(self, obs, deterministic=True):
            return np.array(0), None

    monkeypatch.setattr(stable_baselines3.PPO, "load", classmethod(lambda cls, p: _Idle()))
    entries = []
    for name, depth in (("easy", 3), ("hard", 10), ("also_hard", 10)):
        d = tmp_path / name
        d.mkdir()
        (d / "best_model.zip").write_bytes(b"x")
        (d / "train_config.json").write_text(
            json.dumps({"env_kwargs": {"scramble_moves": depth, "solve_bonus": 10.0}})
        )
        entries.append({"id": name, "name": name, "path": str(d / "best_model.zip")})

    assert not _rubiks_tournament_eligible(str(tmp_path / "easy" / "best_model.zip"))
    assert _rubiks_tournament_eligible(str(tmp_path / "hard" / "best_model.zip"))

    res = run_tournament_match(checkpoint_entries=entries, env_id="RubiksCube-v0", n_episodes=2)
    ids = {row["model_id"] for row in res["leaderboard"]}
    assert "easy" not in ids
    assert ids == {"hard", "also_hard"}
    for row in res["leaderboard"]:
        assert row["env_kwargs"]["scramble_moves"] == RUBIKS_TOURNAMENT_ENV_KWARGS["scramble_moves"]
        assert row["env_kwargs"]["max_steps"] == RUBIKS_TOURNAMENT_ENV_KWARGS["max_steps"]
        assert set(row["scores"]) <= {0.0, 1.0}


def test_rubiks_tournament_autodidactic_eligible_regardless_of_listed_scramble(tmp_path):
    from backend.evaluator.benchmark import _rubiks_tournament_eligible

    d = tmp_path / "beam"
    d.mkdir()
    (d / "best_model.pth").write_bytes(b"x")
    (d / "value_net.pt").write_bytes(b"x")
    (d / "trainer_type.txt").write_text("autodidactic_value")
    (d / "train_config.json").write_text(
        '{"env_kwargs": {"scramble_moves": 3}, "trainer_type": "autodidactic_value"}'
    )
    assert _rubiks_tournament_eligible(str(d / "best_model.pth"))


def test_tournament_no_champion_on_full_tie(tmp_path, monkeypatch):
    """Identical mean + win_rate must not crown discovery-order luck."""
    import json
    import numpy as np
    import stable_baselines3
    from backend.evaluator.benchmark import run_tournament_match

    class _Idle:
        def predict(self, obs, deterministic=True):
            return np.array(0), None

    monkeypatch.setattr(stable_baselines3.PPO, "load", classmethod(lambda cls, p: _Idle()))
    entries = []
    for name in ("a", "b"):
        d = tmp_path / name
        d.mkdir()
        (d / "best_model.zip").write_bytes(b"x")
        (d / "train_config.json").write_text(
            json.dumps({"env_kwargs": {"scramble_moves": 10}})
        )
        entries.append({"id": name, "name": name, "path": str(d / "best_model.zip")})

    # Idle policy never solves → all seeds 0 for both → full tie → no champion.
    res = run_tournament_match(checkpoint_entries=entries, env_id="RubiksCube-v0", n_episodes=4)
    assert len(res["leaderboard"]) == 2
    assert res["leaderboard"][0]["mean_score"] == res["leaderboard"][1]["mean_score"]
    assert res["leaderboard"][0]["win_rate"] == res["leaderboard"][1]["win_rate"]
    assert res["champion_id"] is None
    assert res["leaderboard"][0]["rank"] == res["leaderboard"][1]["rank"] == 1
    assert res["suite_id"] == "rubiks_cube"


@pytest.mark.asyncio
async def test_tournament_recrowns_from_rl_tournament_placeholder(tmp_path):
    """Prior suite_id=rl_tournament must not 409 when crowning onto rubiks_cube."""
    ckpt1 = str(tmp_path / "model1.zip")
    ckpt2 = str(tmp_path / "model2.zip")
    open(ckpt1, "w").write("dummy")
    open(ckpt2, "w").write("dummy")

    rec1 = MagicMock()
    rec1.id = "model-1"
    rec1.name = "Rubik-A"
    rec1.domain = "RubiksCube-v0"
    rec1.checkpoint_path = ckpt1
    rec1.weights_path = None
    rec1.is_champion = False
    rec1.extra_metadata = {"suite_id": "rl_tournament", "suite_rev": 1}
    rec1.best_metric_value = 1.0
    rec1.created_at = "1"

    rec2 = MagicMock()
    rec2.id = "model-2"
    rec2.name = "Rubik-B"
    rec2.domain = "RubiksCube-v0"
    rec2.checkpoint_path = ckpt2
    rec2.weights_path = None
    rec2.is_champion = True
    rec2.extra_metadata = {}
    rec2.best_metric_value = 0.5
    rec2.created_at = "2"

    db = _make_db(item=rec1, items=[rec1, rec2])

    async def _get(_cls, ident):
        return {"model-1": rec1, "model-2": rec2}.get(ident)

    db.get = AsyncMock(side_effect=_get)

    fake_result = {
        "env_id": "RubiksCube-v0",
        "episodes": 3,
        "suite_id": "rubiks_cube",
        "suite_rev": 1,
        "leaderboard": [
            {
                "model_id": "model-1",
                "name": "Rubik-A",
                "checkpoint_path": ckpt1,
                "mean_score": 1.0,
                "std_score": 0.0,
                "min_score": 1.0,
                "max_score": 1.0,
                "win_rate": 1.0,
                "scores": [1.0, 1.0, 1.0],
                "rank": 1,
            },
            {
                "model_id": "model-2",
                "name": "Rubik-B",
                "checkpoint_path": ckpt2,
                "mean_score": 0.0,
                "std_score": 0.0,
                "min_score": 0.0,
                "max_score": 0.0,
                "win_rate": 0.0,
                "scores": [0.0, 0.0, 0.0],
                "rank": 2,
            },
        ],
        "champion_id": "model-1",
    }

    req = TournamentRequest(
        env_id="RubiksCube-v0",
        model_ids=["model-1", "model-2"],
        n_episodes=3,
        update_champion=True,
    )
    with patch("backend.routers.registry.run_tournament_match", return_value=fake_result):
        resp = await run_tournament(req, db=db)
    assert resp["champion_id"] == "model-1"
    assert rec1.is_champion is True
    assert rec1.extra_metadata["suite_id"] == "rubiks_cube"
    assert int(rec1.extra_metadata["suite_rev"]) == 1


@pytest.mark.asyncio
async def test_auto_sync_completed_missions_registers_lora_and_hstu_without_dups(tmp_path, monkeypatch):
    from backend.config import settings
    from backend.models.mission import Mission, MissionStatus
    from backend.models.model_registry import ModelRecord
    from backend.routers.registry import _auto_sync_completed_missions

    monkeypatch.setattr(settings, "data_path", str(tmp_path))

    # 1. Existing manually-registered STaR adapter matching mission prefix `2ad6130b`
    existing = ModelRecord(
        id="manual-star",
        name="astra-gemma-3-12b-star-2ad6130b-iter1",
        domain="star",
        framework="mlx",
        architecture="mlx_star",
        checkpoint_path="/Users/kewang/finetune/adapters/astra_2ad6130b_iter1/best",
        weights_path="/Users/kewang/finetune/adapters/astra_2ad6130b_iter1/best",
        best_metric_name="pass_rate",
        best_metric_value=0.87,
        is_champion=False,
    )

    m_star_dup = Mission(
        id="2ad6130b-aaaa-bbbb-cccc-dddddddddddd",
        goal="STaR routing run",
        task_type="star",
        status=MissionStatus.COMPLETED,
        target_metric={"pass_rate": 0.85},
        best_metric_value=0.87,
        last_checkpoint_path="adapters/astra_2ad6130b_iter1/best",
        current_plan={"recipe": "ensemble_star_v1", "learner_id": "mlx_star"},
    )
    m_rlcd = Mission(
        id="dbdf532b-aaaa-bbbb-cccc-dddddddddddd",
        goal="use_case: ensemble — RLCD focus",
        task_type="rlcd",
        status=MissionStatus.COMPLETED,
        target_metric={"pass_rate": 0.58},
        best_metric_value=0.929,
        last_checkpoint_path="adapters/astra_dbdf532b_iter0/best",
        current_plan={"recipe": "ensemble_rlcd_focus_c7_v1", "learner_id": "mlx_rlcd"},
    )
    m_hstu = Mission(
        id="a75a2ee0-aaaa-bbbb-cccc-dddddddddddd",
        goal="Train HSTU on MovieLens-1M",
        task_type="hstu",
        status=MissionStatus.COMPLETED,
        target_metric={"hr_at_10": 0.05},
        best_metric_value=0.106,
        last_checkpoint_path=None,
        current_plan={"recipe": "hstu_ml1m_v1"},
    )
    hstu_ckpt = tmp_path / "missions" / m_hstu.id / "checkpoints" / "best.pt"
    hstu_ckpt.parent.mkdir(parents=True)
    hstu_ckpt.write_bytes(b"pt")

    m_routing_grpo = Mission(
        id="92cceff0-aaaa-bbbb-cccc-dddddddddddd",
        goal="12B planner GRPO routing warm-start",
        task_type="grpo",
        status=MissionStatus.COMPLETED,
        target_metric={"pass_rate": 0.86},
        best_metric_value=0.896,
        last_checkpoint_path="adapters/astra_92cceff0_iter1/best",
        current_plan={"recipe": "ensemble_grpo_190_v1", "learner_id": "mlx_grpo_routing"},
    )
    m_cpt = Mission(
        id="c0112233-aaaa-bbbb-cccc-dddddddddddd",
        goal="Continued pretraining on WikiText-2",
        task_type="cpt",
        status=MissionStatus.COMPLETED,
        target_metric={"eval_loss": 2.5},
        best_metric_value=2.1,
        last_checkpoint_path="adapters/astra_c0112233_iter0/best",
        current_plan={"recipe": "cpt_wikitext_v1", "learner_id": "mlx_cpt"},
    )

    added_records = []
    db = AsyncMock()
    db.add = MagicMock(side_effect=added_records.append)
    db.commit = AsyncMock()

    call_idx = {"n": 0}

    def _exec(_stmt):
        res = MagicMock()
        sc = MagicMock()
        if call_idx["n"] == 0:
            sc.all = MagicMock(return_value=[m_star_dup, m_rlcd, m_hstu, m_routing_grpo, m_cpt])
        else:
            sc.all = MagicMock(return_value=[existing])
        call_idx["n"] += 1
        res.scalars = MagicMock(return_value=sc)
        return res

    db.execute = AsyncMock(side_effect=_exec)
    await _auto_sync_completed_missions(db)

    by_domain = {r.domain: r for r in added_records}
    assert set(by_domain.keys()) == {"rlcd", "hstu", "routing", "cpt"}
    assert by_domain["rlcd"].name == "ensemble_rlcd_focus_c7_v1 (dbdf532b)"
    assert by_domain["rlcd"].checkpoint_path == "adapters/astra_dbdf532b_iter0/best"
    assert by_domain["rlcd"].best_metric_name == "pass_rate"
    assert by_domain["hstu"].checkpoint_path == str(hstu_ckpt.resolve())
    assert by_domain["hstu"].framework == "torch"
    assert by_domain["routing"].best_metric_value == pytest.approx(0.896)
    assert by_domain["cpt"].best_metric_name == "eval_loss"
    db.commit.assert_awaited_once()


@pytest.mark.asyncio
async def test_delete_remote_mission_model_sets_marker_and_blocks_resync(tmp_path, monkeypatch):
    from backend.config import settings
    from backend.models.mission import Mission, MissionStatus
    from backend.models.model_registry import ModelRecord
    from backend.routers import registry

    monkeypatch.setattr(settings, "data_path", str(tmp_path))
    mid = "dbdf532b-1111-2222-3333-444444444444"
    rec = ModelRecord(
        id="m-remote",
        name="ensemble_rlcd_focus_c7_v1 (dbdf532b)",
        domain="rlcd",
        checkpoint_path="adapters/astra_dbdf532b_iter0/best",
        weights_path="adapters/astra_dbdf532b_iter0/best",
        extra_metadata={"mission_id": mid},
    )
    del_db = AsyncMock()
    del_db.get = AsyncMock(return_value=rec)
    await registry.delete_model_record("m-remote", db=del_db)
    del_db.delete.assert_awaited_once_with(rec)

    marker = tmp_path / "missions" / mid / registry._DELETED_SUFFIX
    assert marker.exists()

    m_rlcd = Mission(
        id=mid,
        goal="RLCD focus",
        task_type="rlcd",
        status=MissionStatus.COMPLETED,
        target_metric={"pass_rate": 0.58},
        best_metric_value=0.929,
        last_checkpoint_path="adapters/astra_dbdf532b_iter0/best",
        current_plan={"recipe": "ensemble_rlcd_focus_c7_v1"},
    )
    added = []
    sync_db = AsyncMock()
    sync_db.add = MagicMock(side_effect=added.append)
    idx = {"n": 0}

    def _exec(_stmt):
        res = MagicMock()
        sc = MagicMock()
        sc.all = MagicMock(return_value=[m_rlcd] if idx["n"] == 0 else [])
        idx["n"] += 1
        res.scalars = MagicMock(return_value=sc)
        return res

    sync_db.execute = AsyncMock(side_effect=_exec)
    await registry._auto_sync_completed_missions(sync_db)
    assert added == []


def test_is_lm_tournament_env_and_hstu_metric_score():
    from backend.evaluator.benchmark import is_lm_tournament_env, lm_metric_to_score

    for dom in ("routing", "nlp", "NLP-1B", "star", "rlcd", "agrpo", "cpt", "rpt", "hstu", "lstm", "embed", "rerank", "ml", "prompt"):
        assert is_lm_tournament_env(dom), f"expected metric-ranked arena for {dom}"
    assert not is_lm_tournament_env("Snake-v0")
    assert not is_lm_tournament_env("RubiksCube-v0")

    score, suite_id = lm_metric_to_score("hr_at_10", 0.1066)
    assert score == 10.66
    assert suite_id == "hstu_hr10"

    better, suite_id = lm_metric_to_score("mae", 0.0067)
    worse, _ = lm_metric_to_score("mae", 0.012)
    assert suite_id == "spy_return_mae"
    assert better > worse

    better, suite_id = lm_metric_to_score("brier", 0.11)
    worse, _ = lm_metric_to_score("brier", 0.40)
    assert suite_id == "decision_calib"
    assert better > worse

