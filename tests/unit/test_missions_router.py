"""Unit tests for missions router helpers (backend/routers/missions.py)."""
from __future__ import annotations

import pytest
from fastapi import HTTPException
from unittest.mock import AsyncMock, MagicMock

from backend.routers.missions import _parse_target_metric


# ── RL reward patterns ────────────────────────────────────────────────────────

def test_parse_reward_of_integer():
    result = _parse_target_metric("Train a CartPole-v1 PPO agent to achieve mean_reward of 475")
    assert result == {"mean_reward": 475.0}


def test_parse_reward_of_float():
    result = _parse_target_metric("achieve reward of 475.5")
    assert result == {"mean_reward": 475.5}


def test_parse_reward_case_insensitive():
    result = _parse_target_metric("Achieve REWARD OF 200")
    assert result == {"mean_reward": 200.0}


# ── ML accuracy patterns ──────────────────────────────────────────────────────

def test_parse_accuracy_percentage():
    result = _parse_target_metric("Train an iris classifier with 95% accuracy")
    assert result == {"accuracy": 0.95}


def test_parse_accuracy_of_fraction():
    result = _parse_target_metric("Train model to achieve accuracy of 0.92")
    assert result == {"accuracy": 0.92}


def test_parse_accuracy_of_integer_converts_to_fraction():
    result = _parse_target_metric("achieve accuracy of 92")
    assert result == {"accuracy": 0.92}


def test_parse_accuracy_case_insensitive():
    result = _parse_target_metric("90% ACCURACY")
    assert result == {"accuracy": 0.90}


# ── Loss patterns ─────────────────────────────────────────────────────────────

def test_parse_eval_loss():
    result = _parse_target_metric("fine-tune until eval_loss <= 0.5")
    assert result == {"eval_loss": 0.5}


def test_parse_loss_of():
    result = _parse_target_metric("reduce loss of 0.3")
    assert result == {"eval_loss": 0.3}


# ── No match ──────────────────────────────────────────────────────────────────

def test_parse_unrecognized_goal():
    result = _parse_target_metric("Train a model to do something cool")
    assert result == {}


def test_parse_empty_string():
    result = _parse_target_metric("")
    assert result == {}


def test_parse_no_numeric_target():
    result = _parse_target_metric("achieve high accuracy")
    assert result == {}


# ── Generic "achieve {metric} of {value}" catch-all ──────────────────────────

def test_parse_lines_cleared():
    result = _parse_target_metric(
        "Train a Tetris-v0 PPO agent to achieve lines_cleared of 20"
    )
    assert result == {"lines_cleared": 20.0}


def test_parse_generic_metric_name():
    result = _parse_target_metric("achieve f1_score of 0.85")
    assert result == {"f1_score": 0.85}


def test_parse_generic_case_insensitive():
    result = _parse_target_metric("Achieve Mean_Reward of 100")
    assert result == {"mean_reward": 100.0}


def test_parse_generic_integer_value():
    result = _parse_target_metric("achieve episodes of 500")
    assert result == {"episodes": 500.0}


def test_parse_generic_does_not_match_without_achieve():
    # Pattern requires "achieve" keyword to avoid greedy false matches
    result = _parse_target_metric("lines_cleared of 20 is the goal")
    assert result == {}


def test_parse_multi_word_metric_food_eaten():
    result = _parse_target_metric(
        "Train a Snake-v0 PPO agent to achieve food eaten of 30"
    )
    assert result == {"food_eaten": 30.0}


def test_parse_multi_word_metric_spaces_to_underscores():
    result = _parse_target_metric("achieve avg episode length of 200")
    assert result == {"avg_episode_length": 200.0}


def test_parse_multi_word_metric_case_insensitive():
    result = _parse_target_metric("Achieve Food Eaten of 15")
    assert result == {"food_eaten": 15.0}


def test_parse_number_first_food_eaten_in_game():
    result = _parse_target_metric(
        "Train a Snake-v0 PPO agent to achieve 20 food eaten in one game"
    )
    assert result == {"food_eaten": 20.0}


def test_parse_number_first_lines_cleared():
    result = _parse_target_metric(
        "Train a Tetris PPO agent to achieve 30 lines cleared per episode"
    )
    assert result == {"lines_cleared": 30.0}


def test_parse_number_first_no_trailing_clause():
    result = _parse_target_metric("achieve 50 food eaten")
    assert result == {"food_eaten": 50.0}


def test_parse_number_first_does_not_clobber_metric_of_value():
    # "achieve food eaten of 30" should still use the existing pattern (metric-first)
    result = _parse_target_metric("achieve food eaten of 30")
    assert result == {"food_eaten": 30.0}


# ── pass_rate and reach patterns ──────────────────────────────────────────────

def test_parse_rejection_sampling_reach_pass_rate():
    result = _parse_target_metric("Rejection-sampling fine-tuning to reach 90% pass rate")
    assert result == {"pass_rate": 0.9}


def test_parse_pass_rate_percentage():
    assert _parse_target_metric("achieve 92% pass_rate") == {"pass_rate": 0.92}
    assert _parse_target_metric("reach 95% pass rate") == {"pass_rate": 0.95}


def test_parse_pass_rate_of():
    assert _parse_target_metric("pass rate of 0.88") == {"pass_rate": 0.88}
    assert _parse_target_metric("pass_rate of 85%") == {"pass_rate": 0.85}


# ── Task type inference ───────────────────────────────────────────────────────

def test_infer_task_type_from_goal():
    from backend.routers.missions import _infer_task_type_from_goal
    assert _infer_task_type_from_goal("Rejection-sampling fine-tuning to reach 90% pass rate") == "rft"
    assert _infer_task_type_from_goal("Train a scikit-learn classifier on iris to 95% accuracy") == "ml"
    assert _infer_task_type_from_goal("Fine-tune the routing model with DPO") == "dpo"
    assert _infer_task_type_from_goal("Distill conductor_gemma to 82% pass rate") == "distill"
    assert _infer_task_type_from_goal("On-policy distillation for routing to 90% pass rate") == "opd"
    assert _infer_task_type_from_goal("OPD student rollouts with teacher reverse KL") == "opd"
    assert _infer_task_type_from_goal("RLCD calibrated decision model for routing") == "rlcd"
    assert _infer_task_type_from_goal("Train a decision foundation LoRA for Noul Choice Score") == "rlcd"
    assert _infer_task_type_from_goal("Prompt optimization for conductor prompt") == "prompt"
    assert _infer_task_type_from_goal("Train a Snake-v0 PPO agent to achieve 100 food eaten") == "rl"
    assert _infer_task_type_from_goal("Train HSTU on MovieLens-1M to reach HR@10 0.30") == "hstu"
    assert _infer_task_type_from_goal("generative recommenders HSTU fine-tuning") == "hstu"
    assert _infer_task_type_from_goal("Train an LSTM on SPY daily returns") == "lstm"


def test_infer_task_type_does_not_misroute_grpo_or_rpt_as_distill():
    """Incidents 93960a4c & 2580c81c: provenance/model mentions of 'distill' must not hijack GRPO/RPT."""
    from backend.routers.missions import _infer_task_type_from_goal

    # Exact incident goals
    assert (
        _infer_task_type_from_goal(
            "use_case: ensemble — Fast GRPO after distill 4f719778; beat 73/77 MR to achieve 0.961 pass_rate"
        )
        == "grpo"
    )
    assert (
        _infer_task_type_from_goal(
            "use_case: ensemble — Fast 1B GRPO golden-only warm-start distill 8ff3d13d_iter2; beat 73/77 MR to achieve 0.961 pass_rate"
        )
        == "grpo"
    )
    # Even when the provenance clause appears first in the sentence
    assert _infer_task_type_from_goal("After distill 4f719778, run Fast GRPO to 96% pass_rate") == "grpo"
    assert _infer_task_type_from_goal("Warm-start from distill 8ff3d13d and run DPO") == "dpo"
    # Hyphenated model name containing Distill must not trigger distill
    assert _infer_task_type_from_goal("Run RPT on DeepSeek-R1-Distill-Qwen-1.5B-4bit") == "rpt"
    assert _infer_task_type_from_goal("Train GRPO on DeepSeek-R1-Distill-Qwen-7B") == "grpo"
    # Genuine distill goals with provenance still route to distill
    assert _infer_task_type_from_goal("Distill from SFT checkpoint to achieve 0.90 pass_rate") == "distill"


@pytest.mark.asyncio
async def test_create_mission_keeps_recipe_task_type_over_goal_keywords(tmp_path):
    """Dispatched recipe task_type is authoritative even when goal mentions another method."""
    from unittest.mock import AsyncMock, MagicMock, patch
    from backend.routers.missions import create_mission
    from backend.schemas.mission import MissionCreate

    db = MagicMock()
    db.get = AsyncMock(return_value=None)
    db.execute = AsyncMock(return_value=MagicMock(scalars=lambda: MagicMock(first=lambda: None)))
    db.add = MagicMock()
    db.commit = AsyncMock()
    db.refresh = AsyncMock()

    recipe_yaml = tmp_path / "demo_grpo_v1.yaml"
    recipe_yaml.write_text(
        "name: demo_grpo_v1\n"
        "task_type: grpo\n"
        "domain: routing\n"
        "target_metric:\n  pass_rate: 0.9\n"
        "metric_ceiling:\n  pass_rate: 1.0\n",
        encoding="utf-8",
    )

    payload = MissionCreate(
        recipe="demo_grpo_v1",
        goal="use_case: ensemble — Fast 1B GRPO warm-start distill 8ff3d13d_iter2",
        auto_start=False,
    )
    with patch("backend.services.recipe_paths.find_recipe_file", return_value=recipe_yaml):
        mission = await create_mission(payload, db=db)

    assert mission.task_type == "grpo"
    assert mission.current_plan["recipe"] == "demo_grpo_v1"
    assert mission.current_plan["task_type"] == "grpo"



# ── incoherent task_type / target_metric ─────────────────────────────────────

def test_rl_with_pass_rate_target_is_rejected():
    """task_type became Optional[str]="rl" on 2026-09-08, so an omitted field and
    an explicit "rl" both arrive as "rl". _infer_task_type_from_goal catches
    goals that NAME their method, but an unnamed one falls through to the default
    — and an RL mission is scored by rollout in a Gym env, so it can never
    produce a routing pass_rate. Before task_type was optional this was a 422 on
    the missing field; keep it loud rather than dispatching down a path that
    cannot report the goal's own number (mission 6d999c84 did exactly that:
    a rejection-sampling goal, dispatched as rl, "completed" in 9 minutes with
    no metric)."""
    from backend.routers.missions import _reject_incoherent_task_type
    with pytest.raises(HTTPException) as exc:
        _reject_incoherent_task_type("rl", {"pass_rate": 0.9})
    assert exc.value.status_code == 422
    assert "cannot produce" in exc.value.detail
    # The message must say how to fix it, not just what is wrong.
    assert "task_type explicitly" in exc.value.detail


def test_rl_with_an_rl_metric_is_accepted():
    from backend.routers.missions import _reject_incoherent_task_type
    for metric in ({"mean_reward": 200.0}, {"food_eaten": 100.0}, {"lines_cleared": 300.0}):
        _reject_incoherent_task_type("rl", metric)      # must not raise


def test_finetune_types_may_target_pass_rate():
    """The guard is rl-only — pass_rate is exactly what these types produce."""
    from backend.routers.missions import _reject_incoherent_task_type
    for tt in ("rft", "distill", "opd", "dpo", "grpo", "prompt"):
        _reject_incoherent_task_type(tt, {"pass_rate": 0.9})   # must not raise


def test_guard_is_inert_without_a_target():
    from backend.routers.missions import _reject_incoherent_task_type
    _reject_incoherent_task_type("rl", {})


# ── Canonical goal generation ──────────────────────────────────────────────────

def test_format_canonical_goal_rl_with_recipe():
    from backend.services.mission_service import format_canonical_goal
    recipe_content = {
        "env_id": "MinAtar-Seaquest-v0",
        "algorithm": "DQN",
        "target_metric": {"score": 15.0},
    }
    goal = format_canonical_goal(
        goal=None,
        recipe_content=recipe_content,
        task_type="rl",
        target_metric={"score": 25.0},
    )
    assert goal == "Train a MinAtar-Seaquest-v0 DQN agent to achieve 25.0 score"


def test_format_canonical_goal_respects_explicit_goal_with_target():
    from backend.services.mission_service import format_canonical_goal
    goal = format_canonical_goal(
        goal="Train a Tetris-v0 A2C agent to achieve 300 lines_cleared",
        recipe_content=None,
        task_type="rl",
        target_metric={"lines_cleared": 300.0},
    )
    assert goal == "Train a Tetris-v0 A2C agent to achieve 300 lines_cleared"


def test_format_canonical_goal_appends_target_if_missing():
    from backend.services.mission_service import format_canonical_goal
    goal = format_canonical_goal(
        goal="Train a Tetris-v0 agent",
        recipe_content=None,
        task_type="rl",
        target_metric={"lines_cleared": 200.0},
    )
    assert goal == "Train a Tetris-v0 agent to achieve 200.0 lines_cleared"


def test_format_canonical_goal_path_verify_omits_promote_clause():
    from backend.services.mission_service import format_canonical_goal

    goal = format_canonical_goal(
        goal=None,
        recipe_content={
            "description": "RPT smoke path-verify",
            "path_verify": True,
        },
        task_type="rpt",
        target_metric={"reward_rate": 0.01},
    )
    assert "to achieve" not in goal
    assert "Path verify" in goal
    assert "experiment_manifest" in goal


def test_infer_use_case_from_goal_markers():
    from backend.services.mission_service import infer_use_case_from_goal, resolve_mission_use_case

    assert infer_use_case_from_goal("DPO on Ensemble routing use_case: ensemble") == "ensemble"
    assert infer_use_case_from_goal("Train with --use-case my_product for routing") == "my_product"
    assert infer_use_case_from_goal("Improve Ensemble routing pass rate") is None
    assert resolve_mission_use_case("explicit_mod", "use_case: ignored") == "explicit_mod"
    assert resolve_mission_use_case(None, "goal with use_case: from_goal") == "from_goal"


@pytest.mark.asyncio
async def test_prepare_mission_params_binds_use_case_from_create():
    from backend.schemas.mission import MissionCreate
    from backend.services.mission_service import prepare_mission_params

    db = AsyncMock()
    db.get = AsyncMock(return_value=None)
    scalars = MagicMock()
    scalars.first = MagicMock(return_value=None)
    result = MagicMock()
    result.scalars = MagicMock(return_value=scalars)
    db.execute = AsyncMock(return_value=result)

    payload = MissionCreate(
        recipe="ensemble_dpo_astratune_smoke",
        use_case="ensemble",
        auto_start=False,
    )
    out = await prepare_mission_params(payload, db)
    assert out["current_plan"]["hyperparameters"]["use_case"] == "ensemble"


@pytest.mark.asyncio
async def test_prepare_mission_params_seeds_finetune_recipe_hps_and_learner(tmp_path, monkeypatch):
    """Non-staged grpo recipes must stamp YAML HPs + learner_id at create time."""
    from backend.schemas.mission import MissionCreate
    from backend.services import mission_service as ms

    recipe = {
        "name": "ensemble_qu_grpo_v1",
        "task_type": "grpo",
        "learner_id": "mlx_grpo_generic",
        "gym_id": "generic_jsonl",
        "hyperparameters": {
            "learning_rate": 1e-6,
            "num_layers": -1,
            "no_warmstart": True,
            "dataset_path": "data/query_understanding",
        },
        "target_metric": {"pass_rate": 0.0},
    }

    async def _fake_resolve(name, db):
        return recipe, "NLP", "grpo"

    monkeypatch.setattr(ms, "resolve_recipe", _fake_resolve)
    payload = MissionCreate(
        recipe="ensemble_qu_grpo_v1",
        use_case="ensemble",
        auto_start=False,
    )
    out = await ms.prepare_mission_params(payload, AsyncMock())
    plan = out["current_plan"]
    assert plan["learner_id"] == "mlx_grpo_generic"
    assert plan["gym_id"] == "generic_jsonl"
    assert plan["hyperparameters"]["learning_rate"] == 1e-6
    assert plan["hyperparameters"]["num_layers"] == -1
    assert plan["hyperparameters"]["no_warmstart"] is True
    assert plan["hyperparameters"]["use_case"] == "ensemble"
    assert "p0_lora_rank" not in plan["hyperparameters"]


@pytest.mark.asyncio
async def test_prepare_mission_params_binds_use_case_from_goal_marker():
    from backend.schemas.mission import MissionCreate
    from backend.services.mission_service import prepare_mission_params

    db = AsyncMock()
    payload = MissionCreate(
        goal="Run DPO smoke use_case: ensemble to achieve 0.93 pass_rate",
        task_type="dpo",
        target_metric={"pass_rate": 0.93},
    )
    out = await prepare_mission_params(payload, db)
    assert out["current_plan"]["hyperparameters"]["use_case"] == "ensemble"


# ── PATCH status coercion ─────────────────────────────────────────────────────

def test_coerce_stalled_without_convergence_becomes_failed():
    from backend.models.mission import ERROR_STOPPED_BY_REQUEST
    from backend.routers.missions import coerce_patch_status

    status, elog = coerce_patch_status("stalled", None, None)
    assert status == "failed"
    assert elog.startswith(ERROR_STOPPED_BY_REQUEST)


def test_coerce_stalled_keeps_convergence_error_log():
    from backend.models.mission import ERROR_CONVERGED_BELOW_TARGET
    from backend.routers.missions import coerce_patch_status

    existing = f"{ERROR_CONVERGED_BELOW_TARGET} best=21.5"
    status, elog = coerce_patch_status("stalled", None, existing)
    assert status == "stalled"
    assert elog is None  # leave existing error_log on the row


def test_coerce_failed_unchanged():
    from backend.routers.missions import coerce_patch_status

    status, elog = coerce_patch_status("failed", "cancelled_by_user: stop requested", None)
    assert status == "failed"
    assert elog == "cancelled_by_user: stop requested"

