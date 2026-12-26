"""Unit tests for CodeGenerator (backend/agent/code_generator.py)."""
from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path

import pytest
from unittest.mock import AsyncMock, patch

from backend.agent.code_generator import CodeGenerator, canonicalize_algorithm


# ── helpers ───────────────────────────────────────────────────────────────────

def _make_provider(response: str = "import gymnasium as gym\npass") -> AsyncMock:
    provider = AsyncMock()
    provider.generate = AsyncMock(return_value=response)
    return provider


def _make_rl_plan(**overrides) -> dict:
    base = {
        "task_type": "rl",
        "algorithm": "PPO",
        "env_id": "CartPole-v1",
        "target_metric": {"mean_reward": 475},
        "hyperparameters": {"learning_rate": 0.001, "n_steps": 2048},
    }
    base.update(overrides)
    return base


def _make_ml_plan(**overrides) -> dict:
    base = {
        "task_type": "ml",
        "target_metric": {"accuracy": 0.92},
        "hyperparameters": {"model_params": {}},
    }
    base.update(overrides)
    return base


# ── _strip_fences (static helper) ────────────────────────────────────────────

def test_strip_fences_removes_python_block():
    code = "```python\nimport gymnasium\n```"
    result = CodeGenerator._strip_fences(code)
    assert "```" not in result
    assert "import gymnasium" in result


def test_strip_fences_passthrough_clean():
    code = "import gymnasium as gym\nenv = gym.make('CartPole-v1')\n"
    assert CodeGenerator._strip_fences(code).strip() == code.strip()


def test_strip_fences_removes_stop_tokens():
    code = "pass\n<|endoftext|>"
    result = CodeGenerator._strip_fences(code)
    assert "<|endoftext|>" not in result


# ── _build_user_prompt ────────────────────────────────────────────────────────

def test_build_user_prompt_rl_contains_env_id(tmp_path, monkeypatch):
    monkeypatch.setattr("backend.config.settings.data_path", str(tmp_path))
    monkeypatch.setattr("backend.config.settings.api_port", 8200)
    monkeypatch.setattr("backend.config.settings.sandbox_host", None)

    gen = CodeGenerator(_make_provider())
    plan = _make_rl_plan()
    prompt = gen._build_user_prompt("rl", "test-id", plan, str(tmp_path / "ckpt"))

    assert 'astragym.make("gymnasium:CartPole-v1")' in prompt
    assert "astrarl.make" in prompt
    assert "PPO" in prompt
    assert "475" in prompt                # target_reward


def test_build_user_prompt_rl_contains_telemetry_guard(tmp_path, monkeypatch):
    monkeypatch.setattr("backend.config.settings.data_path", str(tmp_path))
    monkeypatch.setattr("backend.config.settings.api_port", 8200)
    monkeypatch.setattr("backend.config.settings.sandbox_host", None)

    gen = CodeGenerator(_make_provider())
    plan = _make_rl_plan()
    prompt = gen._build_user_prompt("rl", "test-id", plan, str(tmp_path / "ckpt"))

    assert "n_calls % 2048 == 0" in prompt


def test_build_user_prompt_rl_reads_env_id_from_plan(tmp_path, monkeypatch):
    monkeypatch.setattr("backend.config.settings.data_path", str(tmp_path))
    monkeypatch.setattr("backend.config.settings.api_port", 8200)
    monkeypatch.setattr("backend.config.settings.sandbox_host", None)

    gen = CodeGenerator(_make_provider())
    plan = _make_rl_plan(env_id="LunarLander-v2")
    prompt = gen._build_user_prompt("rl", "test-id", plan, str(tmp_path / "ckpt"))

    assert "LunarLander-v2" in prompt


def test_build_user_prompt_ml(tmp_path, monkeypatch):
    monkeypatch.setattr("backend.config.settings.data_path", str(tmp_path))
    monkeypatch.setattr("backend.config.settings.api_port", 8200)
    monkeypatch.setattr("backend.config.settings.sandbox_host", None)

    gen = CodeGenerator(_make_provider())
    plan = _make_ml_plan()
    prompt = gen._build_user_prompt("ml", "test-id", plan, str(tmp_path / "ckpt"))

    assert "RandomForestClassifier" in prompt
    assert "sklearn" in prompt


# ── _query_lessons ────────────────────────────────────────────────────────────

def test_query_lessons_returns_empty_on_exception():
    with patch("backend.services.vector_memory.query_lessons", side_effect=RuntimeError("db down")):
        result = CodeGenerator._query_lessons({"task_type": "rl", "algorithm": "PPO"})
    assert result == []


def test_query_lessons_filters_missing_text():
    mock_results = [{"text": "avoid actor_lr"}, {"text": None}, {"text": "use gymnasium"}]
    with patch("backend.services.vector_memory.query_lessons", return_value=mock_results):
        result = CodeGenerator._query_lessons({"task_type": "rl", "algorithm": "PPO"})
    assert result == ["avoid actor_lr", "use gymnasium"]


def test_query_lessons_returns_empty_list_on_import_error():
    with patch("backend.services.vector_memory.query_lessons", side_effect=ImportError("no chroma")):
        result = CodeGenerator._query_lessons({"task_type": "rl"})
    assert result == []


# ── generate_training_script (integration-light) ─────────────────────────────

def test_generate_training_script_writes_file(tmp_path, monkeypatch):
    monkeypatch.setattr("backend.config.settings.data_path", str(tmp_path))
    monkeypatch.setattr("backend.config.settings.api_port", 8200)
    monkeypatch.setattr("backend.config.settings.sandbox_host", None)

    code = "import gymnasium as gym\nenv = gym.make('CartPole-v1')\n"
    gen = CodeGenerator(_make_provider(code))

    with patch.object(CodeGenerator, "_query_lessons", return_value=[]):
        path = asyncio.get_event_loop().run_until_complete(
            gen.generate_training_script("mission-123", _make_rl_plan())
        )

    assert path.endswith("train.py")
    assert "gymnasium" in open(path).read()


# ── _patch_rl_imports ─────────────────────────────────────────────────────────

def test_patch_rl_imports_adds_ppo():
    code = "import numpy as np\nmodel = PPO('MlpPolicy', env)"
    result = CodeGenerator._patch_rl_imports(code)
    assert "from stable_baselines3 import PPO" in result


def test_patch_rl_imports_adds_basecallback():
    code = "import numpy as np\nclass Cb(BaseCallback): pass"
    result = CodeGenerator._patch_rl_imports(code)
    assert "from stable_baselines3.common.callbacks import BaseCallback" in result


def test_patch_rl_imports_strips_bad_callback_kwargs():
    code = (
        "from stable_baselines3.common.callbacks import BaseCallback\n"
        "class CustomCallback(BaseCallback): pass\n"
        "callback = CustomCallback(checkpoint_freq=2048, save_path='./ckpt')"
    )
    result = CodeGenerator._patch_rl_imports(code)
    assert "checkpoint_freq" not in result
    assert "CustomCallback()" in result


def test_patch_rl_imports_noop_when_clean():
    code = (
        "from stable_baselines3 import PPO\n"
        "from stable_baselines3.common.callbacks import BaseCallback\n"
        "callback = CustomCallback()"
    )
    result = CodeGenerator._patch_rl_imports(code)
    assert result.count("from stable_baselines3 import PPO") == 1


def test_patch_rl_imports_adds_checkpoint_callback():
    code = "import numpy as np\ncb = CheckpointCallback(save_freq=1000)"
    result = CodeGenerator._patch_rl_imports(code)
    assert "from stable_baselines3.common.callbacks import CheckpointCallback" in result


def test_patch_rl_imports_replaces_sb3_alias():
    code = "import stable_baselines3 as sb3\nmodel = sb3.PPO('MlpPolicy', env)"
    result = CodeGenerator._patch_rl_imports(code)
    assert "import stable_baselines3 as sb3" not in result
    assert "from stable_baselines3 import PPO" in result
    assert "sb3.PPO" not in result


def test_ensure_rl_gym_make_inserts_missing_env():
    code = "from stable_baselines3 import PPO\nmodel = PPO('MlpPolicy', env)\n"
    result = CodeGenerator._ensure_rl_gym_make(code, "GridPacMan-v0")
    assert 'astragym.make("gymnasium:GridPacMan-v0")' in result
    assert "env = _astra_gym.raw_env" in result
    assert result.index("astragym.make") < result.index("model = PPO")


def test_ensure_rl_gym_make_rewrites_wrong_env():
    code = (
        'from stable_baselines3 import PPO\n'
        'env = gym.make("Minatar-SpaceInvaders-v0")  # Replace with the appropriate environment\n'
        "model = PPO('MlpPolicy', env)\n"
    )
    result = CodeGenerator._ensure_rl_gym_make(code, "GridPacMan-v0")
    assert 'astragym.make("gymnasium:GridPacMan-v0")' in result
    assert "env = _astra_gym.raw_env" in result
    assert "SpaceInvaders" not in result


def test_ensure_rl_gym_make_rewrites_astragym_wrong_id():
    code = (
        'import astragym\n'
        '_astra_gym = astragym.make("gymnasium:Snake-v0")\n'
        'env = _astra_gym.raw_env\n'
        "model = PPO('MlpPolicy', env)\n"
    )
    result = CodeGenerator._ensure_rl_gym_make(code, "GridPacMan-v0")
    assert 'astragym.make("gymnasium:GridPacMan-v0")' in result
    assert "Snake-v0" not in result


def test_ensure_rl_gym_make_strips_leftover_gym_make():
    code = (
        'import astragym\n'
        '_astra_gym = astragym.make("gymnasium:MinAtar-Breakout-v0")\n'
        'env = _astra_gym.raw_env\n'
        'env = gym.make("MinAtar-Breakout-v0", max_steps=1500)\n'
        "model = DQN('MlpPolicy', env)\n"
    )
    result = CodeGenerator._ensure_rl_gym_make(code, "MinAtar-Breakout-v0")
    assert "env = gym.make" not in result
    assert result.count("astragym.make") == 1


def test_patch_rl_imports_strips_unused_gymnasium():
    code = (
        "import gymnasium as gym\n"
        "import astragym\n"
        '_astra_gym = astragym.make("gymnasium:Snake-v0")\n'
        "env = _astra_gym.raw_env\n"
    )
    result = CodeGenerator._patch_rl_imports(code)
    assert "import gymnasium as gym" not in result
    assert "import astragym" in result


def test_build_user_prompt_rl_includes_policy_kwargs(tmp_path, monkeypatch):
    monkeypatch.setattr("backend.config.settings.data_path", str(tmp_path))
    monkeypatch.setattr("backend.config.settings.api_port", 8200)
    monkeypatch.setattr("backend.config.settings.sandbox_host", None)

    gen = CodeGenerator(_make_provider())
    plan = _make_rl_plan(hyperparameters={
        "learning_rate": 0.001,
        "n_steps": 2048,
        "policy_kwargs": {"net_arch": [256, 256]},
    })
    prompt = gen._build_user_prompt("rl", "test-id", plan, str(tmp_path / "ckpt"))

    assert "[256, 256]" in prompt
    assert "policy_kwargs" in prompt


def test_build_user_prompt_rl_policy_kwargs_none_when_absent(tmp_path, monkeypatch):
    monkeypatch.setattr("backend.config.settings.data_path", str(tmp_path))
    monkeypatch.setattr("backend.config.settings.api_port", 8200)
    monkeypatch.setattr("backend.config.settings.sandbox_host", None)

    gen = CodeGenerator(_make_provider())
    plan = _make_rl_plan()
    prompt = gen._build_user_prompt("rl", "test-id", plan, str(tmp_path / "ckpt"))

    assert "Policy kwargs (network architecture): None" in prompt


def test_build_user_prompt_rl_includes_best_model_save(tmp_path, monkeypatch):
    monkeypatch.setattr("backend.config.settings.data_path", str(tmp_path))
    monkeypatch.setattr("backend.config.settings.api_port", 8200)
    monkeypatch.setattr("backend.config.settings.sandbox_host", None)

    gen = CodeGenerator(_make_provider())
    plan = _make_rl_plan()
    prompt = gen._build_user_prompt("rl", "test-id", plan, str(tmp_path / "ckpt"))

    assert "best_model" in prompt
    assert "_best_reward" in prompt


def test_build_user_prompt_rl_includes_last_model_save(tmp_path, monkeypatch):
    monkeypatch.setattr("backend.config.settings.data_path", str(tmp_path))
    monkeypatch.setattr("backend.config.settings.api_port", 8200)
    monkeypatch.setattr("backend.config.settings.sandbox_host", None)

    gen = CodeGenerator(_make_provider())
    plan = _make_rl_plan()
    prompt = gen._build_user_prompt("rl", "test-id", plan, str(tmp_path / "ckpt"))

    assert "last_model" in prompt


def test_build_user_prompt_rl_hardcodes_hyperparameters(tmp_path, monkeypatch):
    monkeypatch.setattr("backend.config.settings.data_path", str(tmp_path))
    monkeypatch.setattr("backend.config.settings.api_port", 8200)
    monkeypatch.setattr("backend.config.settings.sandbox_host", None)

    gen = CodeGenerator(_make_provider())
    plan = _make_rl_plan(hyperparameters={"learning_rate": 0.0005, "n_steps": 1024, "batch_size": 128})
    prompt = gen._build_user_prompt("rl", "test-id", plan, str(tmp_path / "ckpt"))

    # Exact pivot values must appear verbatim in the code block
    assert "_hp = " in prompt
    assert "0.0005" in prompt
    assert "_VALID_PPO_KEYS" in prompt
    assert "_filtered" in prompt
    assert "_policy_kwargs" in prompt


def test_build_user_prompt_rl_policy_kwargs_none_renders_as_python_none(tmp_path, monkeypatch):
    monkeypatch.setattr("backend.config.settings.data_path", str(tmp_path))
    monkeypatch.setattr("backend.config.settings.api_port", 8200)
    monkeypatch.setattr("backend.config.settings.sandbox_host", None)

    gen = CodeGenerator(_make_provider())
    plan = _make_rl_plan()
    prompt = gen._build_user_prompt("rl", "test-id", plan, str(tmp_path / "ckpt"))

    assert "_policy_kwargs = None" in prompt


def test_build_user_prompt_rl_includes_lr_schedule_helper(tmp_path, monkeypatch):
    """The _linear_schedule helper and its opt-in guard are always emitted,
    even when the recipe/plan does not set lr_schedule."""
    monkeypatch.setattr("backend.config.settings.data_path", str(tmp_path))
    monkeypatch.setattr("backend.config.settings.api_port", 8200)
    monkeypatch.setattr("backend.config.settings.sandbox_host", None)

    gen = CodeGenerator(_make_provider())
    plan = _make_rl_plan()
    prompt = gen._build_user_prompt("rl", "test-id", plan, str(tmp_path / "ckpt"))

    assert "_linear_schedule" in prompt
    assert '_hp.get("lr_schedule") == "linear"' in prompt


def test_build_user_prompt_rl_hyperparameters_without_lr_schedule_stay_constant(tmp_path, monkeypatch):
    """When the plan/recipe omits lr_schedule, _hp has no such key and the
    generated script's guard leaves learning_rate as a constant scalar."""
    monkeypatch.setattr("backend.config.settings.data_path", str(tmp_path))
    monkeypatch.setattr("backend.config.settings.api_port", 8200)
    monkeypatch.setattr("backend.config.settings.sandbox_host", None)

    gen = CodeGenerator(_make_provider())
    plan = _make_rl_plan(hyperparameters={"learning_rate": 0.0003, "n_steps": 2048})
    prompt = gen._build_user_prompt("rl", "test-id", plan, str(tmp_path / "ckpt"))

    hp_block = prompt.split("_hp = ")[1].split("_filtered")[0]
    assert "lr_schedule" not in hp_block


def test_build_user_prompt_rl_hyperparameters_with_lr_schedule_linear(tmp_path, monkeypatch):
    """When the plan/recipe sets lr_schedule: linear, it is hardcoded into _hp
    so the opt-in guard activates at runtime."""
    monkeypatch.setattr("backend.config.settings.data_path", str(tmp_path))
    monkeypatch.setattr("backend.config.settings.api_port", 8200)
    monkeypatch.setattr("backend.config.settings.sandbox_host", None)

    gen = CodeGenerator(_make_provider())
    plan = _make_rl_plan(hyperparameters={"learning_rate": 0.0003, "lr_schedule": "linear"})
    prompt = gen._build_user_prompt("rl", "test-id", plan, str(tmp_path / "ckpt"))

    hp_block = prompt.split("_hp = ")[1].split("_filtered")[0]
    assert "lr_schedule" in hp_block
    assert "linear" in hp_block


def test_resolve_hyperparams_snake_recipe_sets_lr_schedule_linear():
    """snake_ppo_v1.yaml opts into the linear LR schedule by default."""
    from backend.agent.code_generator import _resolve_hyperparams
    result = _resolve_hyperparams("Snake-v0", {"learning_rate": 0.0003})
    assert result.get("lr_schedule") == "linear"


def test_resolve_hyperparams_finetune_plan_use_case_wins():
    """Mission-create / plan use_case is the product binding (not recipe HP)."""
    from backend.agent.code_generator import _resolve_hyperparams, _resolve_use_case

    result = _resolve_hyperparams(
        "ensemble_dpo_astratune_smoke", {"use_case": "ensemble"}
    )
    assert result["use_case"] == "ensemble"
    assert _resolve_use_case(result) == "ensemble"
    bare = _resolve_hyperparams("ensemble_dpo_astratune_smoke", {})
    assert not bare.get("use_case")


def test_default_recipe_for_task_is_product_neutral():
    """Generic task_type keys must not bake Ensemble; use_case + suffix instead."""
    from backend.agent.code_generator import _ENV_RECIPE, default_recipe_for_task

    for key in ("dpo", "grpo", "sft", "distill", "opd", "rft", "rlcd", "star", "prompt", "embed", "rerank"):
        assert key not in _ENV_RECIPE
    assert default_recipe_for_task("dpo", None) is None
    assert default_recipe_for_task("dpo", "ensemble") == "ensemble_dpo_v1"
    assert default_recipe_for_task("grpo", "ensemble") == "ensemble_grpo_v1"
    assert default_recipe_for_task("post-training", "ensemble") == "ensemble_post_training_v1"
    assert default_recipe_for_task("distill", "ensemble") is None  # multi-variant
    assert default_recipe_for_task("mlx_lora", None) == "mlx_lora_v1"
    assert default_recipe_for_task("hstu", "ensemble") == "hstu_ml1m_v1"
    assert default_recipe_for_task("lstm", "ensemble") == "lstm_spy_return_v1"
    # use_case in plan_hp resolves bare task_type
    from backend.agent.code_generator import _resolve_hyperparams
    hp = _resolve_hyperparams("dpo", {"use_case": "ensemble"})
    assert hp.get("beta") == 0.1


def test_build_user_prompt_rl_includes_warm_start_block(tmp_path, monkeypatch):
    monkeypatch.setattr("backend.config.settings.data_path", str(tmp_path))
    monkeypatch.setattr("backend.config.settings.api_port", 8200)
    monkeypatch.setattr("backend.config.settings.sandbox_host", None)

    gen = CodeGenerator(_make_provider())
    plan = _make_rl_plan()
    prompt = gen._build_user_prompt("rl", "test-id", plan, str(tmp_path / "ckpt"))

    assert "best_model.zip" in prompt
    assert "load_state_dict" in prompt
    assert "_best_ckpt" in prompt
    # architecture mismatch must be caught, not crash the script
    assert "except" in prompt
    # architecture mismatch must skip the whole load — copying 2/12 matching
    # tensors (601c2404 [400,300]→[128]) leaves a random net that still looks
    # "warm-started". Require identical tensor names and shapes.
    assert "Warm-start skipped: policy tensor shapes differ" in prompt
    assert "best_model_algo.txt" in prompt
    assert "_ckpt_algo" in prompt
    assert "the rest kept their random init" not in prompt


def test_build_user_prompt_ml_hardcodes_checkpoint_path(tmp_path, monkeypatch):
    monkeypatch.setattr("backend.config.settings.data_path", str(tmp_path))
    monkeypatch.setattr("backend.config.settings.api_port", 8200)
    monkeypatch.setattr("backend.config.settings.sandbox_host", None)

    gen = CodeGenerator(_make_provider())
    plan = _make_ml_plan()
    ckpt = str(tmp_path / "ckpt")
    prompt = gen._build_user_prompt("ml", "test-id", plan, ckpt)

    assert f"{ckpt}/model.joblib" in prompt
    assert "joblib.dump" in prompt


def test_generate_training_script_injects_snake_preamble(tmp_path, monkeypatch):
    monkeypatch.setattr("backend.config.settings.data_path", str(tmp_path))
    monkeypatch.setattr("backend.config.settings.api_port", 8200)
    monkeypatch.setattr("backend.config.settings.sandbox_host", None)

    # LLM returns script without registration preamble
    code = "import gymnasium as gym\nenv = gym.make('Snake-v0')\n"
    gen = CodeGenerator(_make_provider(code))
    plan = _make_rl_plan(env_id="Snake-v0")

    with patch.object(CodeGenerator, "_query_lessons", return_value=[]):
        path = asyncio.get_event_loop().run_until_complete(
            gen.generate_training_script("mission-snake", plan)
        )

    content = open(path).read()
    assert "register" in content
    assert "snake_env" in content


def test_generate_training_script_no_snake_preamble_for_non_snake(tmp_path, monkeypatch):
    monkeypatch.setattr("backend.config.settings.data_path", str(tmp_path))
    monkeypatch.setattr("backend.config.settings.api_port", 8200)
    monkeypatch.setattr("backend.config.settings.sandbox_host", None)

    code = "import gymnasium as gym\nenv = gym.make('CartPole-v1')\n"
    gen = CodeGenerator(_make_provider(code))
    plan = _make_rl_plan(env_id="CartPole-v1")

    with patch.object(CodeGenerator, "_query_lessons", return_value=[]):
        path = asyncio.get_event_loop().run_until_complete(
            gen.generate_training_script("mission-cartpole", plan)
        )

    content = open(path).read()
    assert "snake_env" not in content


def test_build_user_prompt_rl_env_kwargs_injected(tmp_path, monkeypatch):
    monkeypatch.setattr("backend.config.settings.data_path", str(tmp_path))
    monkeypatch.setattr("backend.config.settings.api_port", 8200)
    monkeypatch.setattr("backend.config.settings.sandbox_host", None)

    gen = CodeGenerator(_make_provider())
    plan = _make_rl_plan(env_kwargs={"food_reward": 20.0, "distance_weight": 0.0})
    prompt = gen._build_user_prompt("rl", "test-id", plan, str(tmp_path / "ckpt"))

    assert "food_reward=20.0" in prompt
    assert "distance_weight=0.0" in prompt


def test_build_user_prompt_rl_no_env_kwargs_clean(tmp_path, monkeypatch):
    monkeypatch.setattr("backend.config.settings.data_path", str(tmp_path))
    monkeypatch.setattr("backend.config.settings.api_port", 8200)
    monkeypatch.setattr("backend.config.settings.sandbox_host", None)

    gen = CodeGenerator(_make_provider())
    plan = _make_rl_plan()
    prompt = gen._build_user_prompt("rl", "test-id", plan, str(tmp_path / "ckpt"))

    assert 'astragym.make("gymnasium:CartPole-v1")' in prompt


def test_fix_checkpoint_paths_replaces_relative_paths():
    ckpt = "/abs/path/to/checkpoints"
    code = (
        "model.save('./data/missions/2b395824-e128-453d-9d58-e1ba241a3522/checkpoints/best_model')\n"
        "open('data/missions/2b395824-e128-453d-9d58-e1ba241a3522/checkpoints/best_score.txt')\n"
    )
    result = CodeGenerator._fix_checkpoint_paths(code, ckpt)
    assert "./data/missions/" not in result
    assert ckpt in result
    assert result.count(ckpt) == 2


def test_fix_checkpoint_paths_leaves_absolute_paths_alone():
    ckpt = "/abs/path/to/checkpoints"
    code = f"model.save('{ckpt}/best_model')\n"
    result = CodeGenerator._fix_checkpoint_paths(code, ckpt)
    assert result == code


def test_fix_checkpoint_paths_does_not_double_absolute_data_missions_path():
    """The RL prompt embeds the absolute checkpoint dir. That path already ends
    in data/missions/<uuid>/checkpoints, so the relative-path rewriter must not
    match its tail and prefix the repo root again."""
    mission = "6c1cab6b-25af-4d1d-9cbb-fd9435345053"
    ckpt = f"/Users/kewang/PyProjects/astra/data/missions/{mission}/checkpoints"
    code = (
        f'model.save("{ckpt}/best_model")\n'
        "open('./data/missions/2b395824-e128-453d-9d58-e1ba241a3522/checkpoints/best_score.txt')\n"
    )
    result = CodeGenerator._fix_checkpoint_paths(code, ckpt)
    assert result.count(ckpt) == 2
    assert "/astra/Users/" not in result
    assert "./data/missions/" not in result


def test_fix_execv_unpacking_rewrites_star_unpack():
    """Real incident: os.execv(*argv) star-unpacks a ~40-element argv list into
    that many positional arguments, but os.execv() only accepts 2 (path, args) —
    raises TypeError instantly, before dpo_train.py/grpo_train.py ever runs.
    The wrapper process dies near-instantly; SandboxManager treats it as "done"
    and the evaluator falls back to re-scoring the previous iteration's stale
    checkpoint, silently wasting the iteration. Confirmed live across 4+
    iterations before being caught."""
    code = (
        "argv = [python_bin, script_path, \"--model\", \"x\"]\n"
        "os.execv(*argv)\n"
    )
    result = CodeGenerator._fix_execv_unpacking(code)
    assert "os.execv(*argv)" not in result
    assert "os.execv(argv[0], argv)" in result


def test_fix_execv_unpacking_leaves_correct_form_alone():
    code = "os.execv(argv[0], argv)\n"
    result = CodeGenerator._fix_execv_unpacking(code)
    assert result == code


def test_fix_execv_unpacking_leaves_unrelated_code_alone():
    code = "subprocess.run(['echo', 'hi'])\nos.execv(python_bin, full_argv)\n"
    result = CodeGenerator._fix_execv_unpacking(code)
    assert result == code


def test_pin_finetune_exec_python_replaces_sys_executable():
    """bdd6e532: os.execv(sys.executable) ran rft_train.py under python3, which
    has no mlx. argv already names the finetune interpreter."""
    code = (
        'argv = ["/Users/kewang/finetune-env/bin/python", "/Users/kewang/finetune/rft_train.py"]\n'
        "os.execv(sys.executable, argv)\n"
    )
    result = CodeGenerator._pin_finetune_exec_python(code)
    assert 'os.execv("/Users/kewang/finetune-env/bin/python", argv)' in result
    assert "sys.executable" not in result.split("os.execv", 1)[1]


def test_pin_finetune_exec_python_leaves_absolute_exec_alone():
    code = (
        'argv = ["/Users/kewang/finetune-env/bin/python", "/Users/kewang/finetune/rft_train.py"]\n'
        'os.execv("/Users/kewang/finetune-env/bin/python", argv)\n'
    )
    assert CodeGenerator._pin_finetune_exec_python(code) == code


def test_pin_finetune_exec_python_leaves_rl_scripts_alone():
    code = "import gym\nos.execv(sys.executable, argv)\n"
    assert CodeGenerator._pin_finetune_exec_python(code) == code


def test_generate_training_script_writes_train_config(tmp_path, monkeypatch):
    monkeypatch.setattr("backend.config.settings.data_path", str(tmp_path))
    monkeypatch.setattr("backend.config.settings.api_port", 8200)
    monkeypatch.setattr("backend.config.settings.sandbox_host", None)

    code = "import gymnasium as gym\nenv = gym.make('CartPole-v1')\npass"
    gen = CodeGenerator(_make_provider(code))
    plan = _make_rl_plan(algorithm="DQN", env_kwargs={"food_reward": 20.0, "distance_weight": 0.0})

    with patch.object(CodeGenerator, "_query_lessons", return_value=[]):
        asyncio.get_event_loop().run_until_complete(
            gen.generate_training_script("mission-cfg", plan)
        )

    cfg_path = tmp_path / "missions" / "mission-cfg" / "checkpoints" / "train_config.json"
    assert cfg_path.exists()
    cfg = json.loads(cfg_path.read_text())
    assert cfg["algorithm"] == "DQN"
    assert cfg["env_kwargs"]["food_reward"] == 20.0
    assert cfg["env_kwargs"]["distance_weight"] == 0.0


def test_generate_training_script_writes_train_config_no_env_kwargs(tmp_path, monkeypatch):
    monkeypatch.setattr("backend.config.settings.data_path", str(tmp_path))
    monkeypatch.setattr("backend.config.settings.api_port", 8200)
    monkeypatch.setattr("backend.config.settings.sandbox_host", None)

    code = "import gymnasium as gym\nenv = gym.make('CartPole-v1')\npass"
    gen = CodeGenerator(_make_provider(code))
    plan = _make_rl_plan()

    with patch.object(CodeGenerator, "_query_lessons", return_value=[]):
        asyncio.get_event_loop().run_until_complete(
            gen.generate_training_script("mission-cfgdefault", plan)
        )

    cfg_path = tmp_path / "missions" / "mission-cfgdefault" / "checkpoints" / "train_config.json"
    assert cfg_path.exists()
    cfg = json.loads(cfg_path.read_text())
    assert cfg["algorithm"] == "PPO"
    assert cfg["env_kwargs"] == {}


def test_generate_training_script_train_config_uses_final_curriculum_scramble(tmp_path, monkeypatch):
    """Play / GymSuite must see final curriculum scramble_moves, not the smoke depth."""
    monkeypatch.setattr("backend.config.settings.data_path", str(tmp_path))
    monkeypatch.setattr("backend.config.settings.api_port", 8200)
    monkeypatch.setattr("backend.config.settings.sandbox_host", None)

    code = (
        "import astragym\n"
        "from stable_baselines3 import PPO\n"
        "model = PPO('MlpPolicy', env)\n"
        "model.learn(total_timesteps=1000, callback=callback)\n"
    )
    gen = CodeGenerator(_make_provider(code))
    plan = _make_rl_plan(
        algorithm="PPO",
        env_id="RubiksCube-v0",
        recipe="rubiks_ppo_v1",
        target_metric={"solve_rate": 0.3},
        env_kwargs={"scramble_moves": 1, "max_steps": 50},
    )
    with patch.object(CodeGenerator, "_query_lessons", return_value=[]):
        asyncio.get_event_loop().run_until_complete(
            gen.generate_training_script("mission-rubik-cfg", plan)
        )
    cfg_path = tmp_path / "missions" / "mission-rubik-cfg" / "checkpoints" / "train_config.json"
    cfg = json.loads(cfg_path.read_text())
    assert cfg["env_kwargs"]["scramble_moves"] == 5


def test_generate_training_script_injects_lessons(tmp_path, monkeypatch):
    monkeypatch.setattr("backend.config.settings.data_path", str(tmp_path))
    monkeypatch.setattr("backend.config.settings.api_port", 8200)
    monkeypatch.setattr("backend.config.settings.sandbox_host", None)

    captured = {}

    async def mock_generate(messages, config):
        captured["system"] = messages[0].content
        return "pass"

    provider = AsyncMock()
    provider.generate = mock_generate
    gen = CodeGenerator(provider)

    lessons = ["avoid actor_lr kwarg", "use gymnasium not gym"]
    with patch.object(CodeGenerator, "_query_lessons", return_value=lessons):
        asyncio.get_event_loop().run_until_complete(
            gen.generate_training_script("mission-456", _make_rl_plan())
        )

    assert "avoid actor_lr kwarg" in captured["system"]
    assert "use gymnasium not gym" in captured["system"]


def test_build_user_prompt_rl_includes_iteration(tmp_path, monkeypatch):
    """Telemetry POST in the template must include the current_iteration value."""
    monkeypatch.setattr("backend.config.settings.data_path", str(tmp_path))
    monkeypatch.setattr("backend.config.settings.api_port", 8200)
    monkeypatch.setattr("backend.config.settings.sandbox_host", None)

    gen = CodeGenerator(_make_provider())
    plan = _make_rl_plan()
    prompt = gen._build_user_prompt("rl", "test-id", plan, str(tmp_path / "ckpt"), current_iteration=3)

    assert '"iteration": 3' in prompt


def test_build_user_prompt_rl_iteration_defaults_to_zero(tmp_path, monkeypatch):
    """When current_iteration is omitted the template renders iteration 0."""
    monkeypatch.setattr("backend.config.settings.data_path", str(tmp_path))
    monkeypatch.setattr("backend.config.settings.api_port", 8200)
    monkeypatch.setattr("backend.config.settings.sandbox_host", None)

    gen = CodeGenerator(_make_provider())
    plan = _make_rl_plan()
    prompt = gen._build_user_prompt("rl", "test-id", plan, str(tmp_path / "ckpt"))

    assert '"iteration": 0' in prompt


def test_build_user_prompt_rl_callback_init_loads_best_score(tmp_path, monkeypatch):
    """__init__ must load _best_reward from best_score.txt, not initialize to -inf."""
    monkeypatch.setattr("backend.config.settings.data_path", str(tmp_path))
    monkeypatch.setattr("backend.config.settings.api_port", 8200)
    monkeypatch.setattr("backend.config.settings.sandbox_host", None)

    gen = CodeGenerator(_make_provider())
    plan = _make_rl_plan()
    prompt = gen._build_user_prompt("rl", "test-id", plan, str(tmp_path / "ckpt"))

    # __init__ must read from best_score.txt so warm-start score is preserved
    assert "best_score.txt" in prompt
    # hasattr lazy-init pattern must NOT be present (it's defeated by any __init__ that sets _best_reward)
    assert "not hasattr" not in prompt
    # callback only posts mean_reward — goal metric is measured by post-iteration eval
    assert '"name": "mean_reward"' in prompt


def test_build_user_prompt_rl_callback_only_posts_mean_reward(tmp_path, monkeypatch):
    """Callback must NOT post goal-metric telemetry — that's handled by post-iteration eval."""
    monkeypatch.setattr("backend.config.settings.data_path", str(tmp_path))
    monkeypatch.setattr("backend.config.settings.api_port", 8200)
    monkeypatch.setattr("backend.config.settings.sandbox_host", None)

    gen = CodeGenerator(_make_provider())
    plan = _make_rl_plan(env_id="Tetris-v0")
    plan["target_metric"] = {"lines_cleared": 20}
    prompt = gen._build_user_prompt("rl", "test-id", plan, str(tmp_path / "ckpt"))

    # Callback posts mean_reward only — no per-episode goal metric buffer
    assert '"name": "mean_reward"' in prompt
    assert "_ep_metric_buf" not in prompt


def test_build_user_prompt_injects_tetris_setup(tmp_path, monkeypatch):
    """Tetris-v0 env must have registration preamble in the prompt."""
    monkeypatch.setattr("backend.config.settings.data_path", str(tmp_path))
    monkeypatch.setattr("backend.config.settings.api_port", 8200)
    monkeypatch.setattr("backend.config.settings.sandbox_host", None)

    gen = CodeGenerator(_make_provider())
    plan = _make_rl_plan(env_id="Tetris-v0")
    prompt = gen._build_user_prompt("rl", "test-id", plan, str(tmp_path / "ckpt"))

    assert "tetris_env" in prompt
    assert "_register_tetris" in prompt


def test_build_user_prompt_tetris_no_snake_setup(tmp_path, monkeypatch):
    """Tetris-v0 prompt must NOT include the Snake setup preamble."""
    monkeypatch.setattr("backend.config.settings.data_path", str(tmp_path))
    monkeypatch.setattr("backend.config.settings.api_port", 8200)
    monkeypatch.setattr("backend.config.settings.sandbox_host", None)

    gen = CodeGenerator(_make_provider())
    plan = _make_rl_plan(env_id="Tetris-v0")
    prompt = gen._build_user_prompt("rl", "test-id", plan, str(tmp_path / "ckpt"))

    assert "snake_env" not in prompt


def test_generate_training_script_injects_tetris_preamble(tmp_path, monkeypatch):
    """Post-generation fallback must inject Tetris registration if missing from LLM output."""
    monkeypatch.setattr("backend.config.settings.data_path", str(tmp_path))
    monkeypatch.setattr("backend.config.settings.api_port", 8200)
    monkeypatch.setattr("backend.config.settings.sandbox_host", None)

    # LLM returns script without registration preamble
    code = "import gymnasium as gym\nenv = gym.make('Tetris-v0')\n"
    gen = CodeGenerator(_make_provider(code))
    plan = _make_rl_plan(env_id="Tetris-v0")

    with patch.object(CodeGenerator, "_query_lessons", return_value=[]):
        path = asyncio.get_event_loop().run_until_complete(
            gen.generate_training_script("mission-tetris", plan)
        )

    content = open(path).read()
    assert "tetris_env" in content
    assert "_register_tetris" in content


# ── target_reward early-stop threshold ───────────────────────────────────────

def test_target_reward_uses_value_when_target_is_mean_reward(tmp_path, monkeypatch):
    """When target metric IS mean_reward, its value is used as the early-stop threshold."""
    monkeypatch.setattr("backend.config.settings.data_path", str(tmp_path))
    monkeypatch.setattr("backend.config.settings.api_port", 8200)
    monkeypatch.setattr("backend.config.settings.sandbox_host", None)

    gen = CodeGenerator(_make_provider())
    plan = _make_rl_plan(target_metric={"mean_reward": 475})
    prompt = gen._build_user_prompt("rl", "test-id", plan, str(tmp_path / "ckpt"))
    assert "475" in prompt


def test_target_reward_uses_9999_when_target_is_custom_metric(tmp_path, monkeypatch):
    """When target metric is NOT mean_reward (e.g. food_eaten=20), early-stop uses 9999
    so training never bails out early on mean_reward — the full timestep budget runs."""
    monkeypatch.setattr("backend.config.settings.data_path", str(tmp_path))
    monkeypatch.setattr("backend.config.settings.api_port", 8200)
    monkeypatch.setattr("backend.config.settings.sandbox_host", None)

    gen = CodeGenerator(_make_provider())
    plan = _make_rl_plan(target_metric={"food_eaten": 20})
    prompt = gen._build_user_prompt("rl", "test-id", plan, str(tmp_path / "ckpt"))
    assert "mean_reward >= 9999" in prompt
    # The food_eaten target value (20) must NOT be used as the threshold
    assert "mean_reward >= 20:" not in prompt


# ── Actor-Critic prompt path ──────────────────────────────────────────────────

def _make_actor_critic_plan(**overrides) -> dict:
    base = {
        "task_type": "rl",
        "trainer_type": "actor_critic",
        "algorithm": "ActorCritic",
        "env_id": "Tetris-v0",
        "target_metric": {"lines_cleared": 20},
        "hyperparameters": {"learning_rate": 0.0001, "episodes": 5000},
    }
    base.update(overrides)
    return base


def test_build_user_prompt_actor_critic_route(tmp_path, monkeypatch):
    """trainer_type=actor_critic routes to _ACTOR_CRITIC_CONTRACT, not SB3 template."""
    monkeypatch.setattr("backend.config.settings.data_path", str(tmp_path))
    monkeypatch.setattr("backend.config.settings.api_port", 8200)
    monkeypatch.setattr("backend.config.settings.sandbox_host", None)

    gen = CodeGenerator(_make_provider())
    plan = _make_actor_critic_plan()
    prompt = gen._build_user_prompt("rl", "test-id", plan, str(tmp_path / "ckpt"))

    assert "get_next_states" in prompt
    assert "actor_critic" in prompt
    assert "ActorCriticNet" in prompt


def test_build_user_prompt_actor_critic_contains_env_id(tmp_path, monkeypatch):
    monkeypatch.setattr("backend.config.settings.data_path", str(tmp_path))
    monkeypatch.setattr("backend.config.settings.api_port", 8200)
    monkeypatch.setattr("backend.config.settings.sandbox_host", None)

    gen = CodeGenerator(_make_provider())
    plan = _make_actor_critic_plan()
    prompt = gen._build_user_prompt("rl", "test-id", plan, str(tmp_path / "ckpt"))

    assert "Tetris-v0" in prompt


def test_build_user_prompt_actor_critic_contains_telemetry(tmp_path, monkeypatch):
    monkeypatch.setattr("backend.config.settings.data_path", str(tmp_path))
    monkeypatch.setattr("backend.config.settings.api_port", 8200)
    monkeypatch.setattr("backend.config.settings.sandbox_host", None)

    gen = CodeGenerator(_make_provider())
    plan = _make_actor_critic_plan()
    prompt = gen._build_user_prompt("rl", "test-id", plan, str(tmp_path / "ckpt"))

    assert "POST" in prompt
    assert "best_model" in prompt


def test_build_user_prompt_actor_critic_contains_hyperparameters(tmp_path, monkeypatch):
    monkeypatch.setattr("backend.config.settings.data_path", str(tmp_path))
    monkeypatch.setattr("backend.config.settings.api_port", 8200)
    monkeypatch.setattr("backend.config.settings.sandbox_host", None)

    gen = CodeGenerator(_make_provider())
    plan = _make_actor_critic_plan(hyperparameters={"learning_rate": 0.00025, "episodes": 8000})
    prompt = gen._build_user_prompt("rl", "test-id", plan, str(tmp_path / "ckpt"))

    assert "0.00025" in prompt
    assert "8000" in prompt


def test_build_user_prompt_actor_critic_contains_iteration(tmp_path, monkeypatch):
    monkeypatch.setattr("backend.config.settings.data_path", str(tmp_path))
    monkeypatch.setattr("backend.config.settings.api_port", 8200)
    monkeypatch.setattr("backend.config.settings.sandbox_host", None)

    gen = CodeGenerator(_make_provider())
    plan = _make_actor_critic_plan()
    prompt = gen._build_user_prompt("rl", "test-id", plan, str(tmp_path / "ckpt"), current_iteration=4)

    assert "4" in prompt


def test_build_user_prompt_no_trainer_type_uses_sb3(tmp_path, monkeypatch):
    """Plans without trainer_type still route to SB3 template."""
    monkeypatch.setattr("backend.config.settings.data_path", str(tmp_path))
    monkeypatch.setattr("backend.config.settings.api_port", 8200)
    monkeypatch.setattr("backend.config.settings.sandbox_host", None)

    gen = CodeGenerator(_make_provider())
    plan = _make_rl_plan(env_id="CartPole-v1")
    prompt = gen._build_user_prompt("rl", "test-id", plan, str(tmp_path / "ckpt"))

    assert "PPO" in prompt
    assert "get_next_states" not in prompt


# ── hardcode → recipe wiring ──────────────────────────────────────────────────

def test_build_user_prompt_rl_telemetry_interval_from_hyperparameters(tmp_path, monkeypatch):
    """telemetry_interval in hyperparameters overrides the default 2048."""
    monkeypatch.setattr("backend.config.settings.data_path", str(tmp_path))
    monkeypatch.setattr("backend.config.settings.api_port", 8200)
    monkeypatch.setattr("backend.config.settings.sandbox_host", None)

    gen = CodeGenerator(_make_provider())
    plan = _make_rl_plan(hyperparameters={"learning_rate": 0.001, "telemetry_interval": 4096})
    prompt = gen._build_user_prompt("rl", "test-id", plan, str(tmp_path / "ckpt"))

    assert "n_calls % 4096 == 0" in prompt


def test_build_user_prompt_rl_total_timesteps_from_hyperparameters(tmp_path, monkeypatch):
    """total_timesteps in hyperparameters is substituted into model.learn() call."""
    monkeypatch.setattr("backend.config.settings.data_path", str(tmp_path))
    monkeypatch.setattr("backend.config.settings.api_port", 8200)
    monkeypatch.setattr("backend.config.settings.sandbox_host", None)

    gen = CodeGenerator(_make_provider())
    plan = _make_rl_plan(hyperparameters={"learning_rate": 0.001, "total_timesteps": 500000})
    prompt = gen._build_user_prompt("rl", "test-id", plan, str(tmp_path / "ckpt"))

    assert "total_timesteps=500000" in prompt


def test_build_user_prompt_actor_critic_ac_telemetry_interval_from_hyperparameters(tmp_path, monkeypatch):
    """ac_telemetry_interval in hyperparameters replaces the hardcoded 50-episode window."""
    monkeypatch.setattr("backend.config.settings.data_path", str(tmp_path))
    monkeypatch.setattr("backend.config.settings.api_port", 8200)
    monkeypatch.setattr("backend.config.settings.sandbox_host", None)

    gen = CodeGenerator(_make_provider())
    plan = _make_actor_critic_plan(hyperparameters={"learning_rate": 0.0001, "episodes": 5000,
                                                     "ac_telemetry_interval": 100})
    prompt = gen._build_user_prompt("rl", "test-id", plan, str(tmp_path / "ckpt"))

    assert "% 100 == 0" in prompt
    assert "ep_rewards[-100:]" in prompt


def test_build_user_prompt_actor_critic_uses_timestep_loop(tmp_path, monkeypatch):
    """AC template loops on total_steps < total_timesteps, not on episode count."""
    monkeypatch.setattr("backend.config.settings.data_path", str(tmp_path))
    monkeypatch.setattr("backend.config.settings.api_port", 8200)
    monkeypatch.setattr("backend.config.settings.sandbox_host", None)

    gen = CodeGenerator(_make_provider())
    plan = _make_actor_critic_plan(hyperparameters={"learning_rate": 0.0001, "total_timesteps": 500000})
    prompt = gen._build_user_prompt("rl", "test-id", plan, str(tmp_path / "ckpt"))

    assert "total_steps < 500000" in prompt
    assert "total_steps +=" in prompt
    assert "for episode in range" not in prompt


def test_build_user_prompt_actor_critic_ac_telemetry_interval_default(tmp_path, monkeypatch):
    """ac_telemetry_interval defaults to 50 when not in hyperparameters."""
    monkeypatch.setattr("backend.config.settings.data_path", str(tmp_path))
    monkeypatch.setattr("backend.config.settings.api_port", 8200)
    monkeypatch.setattr("backend.config.settings.sandbox_host", None)

    gen = CodeGenerator(_make_provider())
    plan = _make_actor_critic_plan()
    prompt = gen._build_user_prompt("rl", "test-id", plan, str(tmp_path / "ckpt"))

    assert "% 50 == 0" in prompt
    assert "ep_rewards[-50:]" in prompt


def test_build_user_prompt_actor_critic_includes_gym_make(tmp_path, monkeypatch):
    """AC template skeleton must include astragym.make(...) before the training loop."""
    monkeypatch.setattr("backend.config.settings.data_path", str(tmp_path))
    monkeypatch.setattr("backend.config.settings.api_port", 8200)
    monkeypatch.setattr("backend.config.settings.sandbox_host", None)

    gen = CodeGenerator(_make_provider())
    plan = _make_actor_critic_plan()
    prompt = gen._build_user_prompt("rl", "test-id", plan, str(tmp_path / "ckpt"))

    assert 'astragym.make("gymnasium:Tetris-v0")' in prompt
    assert "env = _astra_gym.raw_env" in prompt
    assert "from envs.actor_critic_net import ActorCriticNet" in prompt


def test_build_user_prompt_tetris_uses_ac_template_without_trainer_type(tmp_path, monkeypatch):
    """Tetris-v0 routes to AC template even when plan omits trainer_type (recipe fallback)."""
    monkeypatch.setattr("backend.config.settings.data_path", str(tmp_path))
    monkeypatch.setattr("backend.config.settings.api_port", 8200)
    monkeypatch.setattr("backend.config.settings.sandbox_host", None)

    gen = CodeGenerator(_make_provider())
    plan = {
        "task_type": "rl",
        # trainer_type intentionally omitted — simulates LLM planner output
        "algorithm": "PPO",
        "env_id": "Tetris-v0",
        "target_metric": {"lines_cleared": 100},
        "hyperparameters": {"learning_rate": 0.0003},
    }
    prompt = gen._build_user_prompt("rl", "test-id", plan, str(tmp_path / "ckpt"))

    assert "get_next_states" in prompt
    assert "ActorCriticNet" in prompt
    assert "total_steps" in prompt


# ── Lookahead-DQN/PPO/A2C prompt path ───────────────────────────────────────────
# Real incident: vanilla SB3 DQN/PPO/A2C structurally cannot compete on
# Tetris-v0 (confirmed live: 130+ DQN pivots, dozens of PPO/A2C pivots, all
# plateaued at lines_cleared≈0-1, vs. Actor-Critic hitting 394 in 3
# iterations). LoopStateMachine now routes an explicit DQN/PPO/A2C request on
# Tetris-v0 to the matching lookahead_dqn/lookahead_ppo/lookahead_a2c
# trainer_type instead of vanilla SB3 — these tests cover code_generator's
# routing to the corresponding contract template.

def _make_lookahead_plan(trainer_type: str, **overrides) -> dict:
    base = {
        "task_type": "rl",
        "trainer_type": trainer_type,
        "algorithm": trainer_type.split("_")[1].upper(),
        "env_id": "Tetris-v0",
        "target_metric": {"lines_cleared": 200},
        "hyperparameters": {"learning_rate": 0.0005},
    }
    base.update(overrides)
    return base


def _prompt_for(tmp_path, monkeypatch, plan) -> str:
    monkeypatch.setattr("backend.config.settings.data_path", str(tmp_path))
    monkeypatch.setattr("backend.config.settings.api_port", 8200)
    monkeypatch.setattr("backend.config.settings.sandbox_host", None)
    gen = CodeGenerator(_make_provider())
    return gen._build_user_prompt("rl", "test-id", plan, str(tmp_path / "ckpt"))


def test_lookahead_dqn_routes_to_dqn_contract(tmp_path, monkeypatch):
    prompt = _prompt_for(tmp_path, monkeypatch, _make_lookahead_plan("lookahead_dqn"))
    assert "get_next_states" in prompt
    assert "ActorCriticNet" in prompt
    assert "target_model" in prompt          # DQN-defining: target network
    assert '"lookahead_dqn"' in prompt


def test_lookahead_dqn_target_network_synced_periodically(tmp_path, monkeypatch):
    prompt = _prompt_for(tmp_path, monkeypatch, _make_lookahead_plan("lookahead_dqn"))
    assert "target_model.load_state_dict(model.state_dict())" in prompt


def test_lookahead_ppo_routes_to_ppo_contract(tmp_path, monkeypatch):
    prompt = _prompt_for(tmp_path, monkeypatch, _make_lookahead_plan("lookahead_ppo"))
    assert "get_next_states" in prompt
    assert "ActorCriticNet" in prompt
    assert "GAE" in prompt or "gae" in prompt.lower()   # PPO-defining: advantage estimation
    assert '"lookahead_ppo"' in prompt


def test_lookahead_ppo_has_multi_epoch_clipped_updates(tmp_path, monkeypatch):
    prompt = _prompt_for(tmp_path, monkeypatch, _make_lookahead_plan("lookahead_ppo"))
    assert "for _epoch in range(" in prompt
    assert "clip" in prompt.lower()
    assert "torch.randperm" in prompt   # minibatch shuffling — multi-epoch reuse of one batch


def test_lookahead_a2c_routes_to_a2c_contract(tmp_path, monkeypatch):
    prompt = _prompt_for(tmp_path, monkeypatch, _make_lookahead_plan("lookahead_a2c"))
    assert "get_next_states" in prompt
    assert "ActorCriticNet" in prompt
    assert '"lookahead_a2c"' in prompt


def test_lookahead_a2c_has_no_replay_buffer_or_multi_epoch(tmp_path, monkeypatch):
    """A2C-defining: single synchronous update per short rollout, no replay
    buffer (unlike DQN) and no multi-epoch reuse (unlike PPO)."""
    prompt = _prompt_for(tmp_path, monkeypatch, _make_lookahead_plan("lookahead_a2c"))
    assert "collections.deque" not in prompt
    assert "n_epochs" not in prompt
    assert "target_model" not in prompt


def test_lookahead_dqn_no_gae_or_multi_epoch(tmp_path, monkeypatch):
    """DQN-defining: off-policy replay + target network, no on-policy GAE/epochs."""
    prompt = _prompt_for(tmp_path, monkeypatch, _make_lookahead_plan("lookahead_dqn"))
    assert "collections.deque" in prompt
    assert "n_epochs" not in prompt
    assert "advantages" not in prompt


def test_lookahead_none_of_the_three_have_stochastic_policy_head():
    """All three deliberately share ActorCriticNet's pure value-function shape
    — no separate policy network/log-prob machinery in any contract."""
    from backend.agent.code_generator import (
        _LOOKAHEAD_DQN_CONTRACT, _LOOKAHEAD_PPO_CONTRACT, _LOOKAHEAD_A2C_CONTRACT,
    )
    for contract in (_LOOKAHEAD_DQN_CONTRACT, _LOOKAHEAD_PPO_CONTRACT, _LOOKAHEAD_A2C_CONTRACT):
        assert "log_prob" not in contract
        assert "Categorical" not in contract
        assert "ActorCriticNet()" in contract


# ── obs/next_obs sliced to ActorCriticNet's 4-dim input ─────────────────────────
# Real incident: live-verified. ActorCriticNet has a hardcoded 4-dim input, but
# after the Tetris-v0 observation-space fix (piece identity added for DQN/PPO/A2C)
# env.step()/reset() now return 18-dim observations. Every trainer that stores
# raw obs/next_obs in its replay buffer/rollout and later feeds them into
# ActorCriticNet for a TD target crashed live with RuntimeError: mat1 and mat2
# shapes cannot be multiplied (64x18 and 4x64) — confirmed on mission 06e4af4e's
# first Lookahead-DQN run. This affects ALL FOUR lookahead-family contracts
# (the original actor_critic one too), since all four share ActorCriticNet.
# Fixed by slicing to [:4] at the buffer/rollout append site, since the
# observation-space fix deliberately kept the original 4 board-quality features
# as a prefix of the new 18-dim vector.

def test_actor_critic_slices_obs_to_4_dims(tmp_path, monkeypatch):
    prompt = _prompt_for(tmp_path, monkeypatch, _make_actor_critic_plan())
    assert "obs[:4]" in prompt
    assert "next_obs[:4]" in prompt


def test_lookahead_dqn_slices_obs_to_4_dims(tmp_path, monkeypatch):
    prompt = _prompt_for(tmp_path, monkeypatch, _make_lookahead_plan("lookahead_dqn"))
    assert "obs[:4]" in prompt
    assert "next_obs[:4]" in prompt


def test_lookahead_ppo_slices_obs_to_4_dims(tmp_path, monkeypatch):
    prompt = _prompt_for(tmp_path, monkeypatch, _make_lookahead_plan("lookahead_ppo"))
    assert "obs[:4]" in prompt
    assert "next_obs[:4]" in prompt


def test_lookahead_a2c_slices_obs_to_4_dims(tmp_path, monkeypatch):
    prompt = _prompt_for(tmp_path, monkeypatch, _make_lookahead_plan("lookahead_a2c"))
    assert "obs[:4]" in prompt
    assert "next_obs[:4]" in prompt


def test_lookahead_dqn_runtime_shapes_never_mismatch():
    """End-to-end runtime simulation against the real TetrisEnv (post
    observation-space fix, 18-dim) and real ActorCriticNet — the exact
    reproduction of the live crash, run 200 real steps to confirm no shape
    mismatch reaches model()/target_model()."""
    import random
    import collections
    import torch
    import torch.nn as nn
    from envs.tetris_env import register
    import gymnasium as gym
    from envs.actor_critic_net import ActorCriticNet

    register()
    env = gym.make("Tetris-v0")
    model = ActorCriticNet()
    target_model = ActorCriticNet()
    target_model.load_state_dict(model.state_dict())
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0005)

    BUFFER = collections.deque(maxlen=1000)
    obs, _ = env.reset()
    assert obs.shape == (18,)  # confirms this test exercises the post-fix observation shape

    for _ in range(200):
        next_states = env.unwrapped.get_next_states()
        if not next_states:
            action = 0
        elif random.random() < 0.3:
            action = random.choice(list(next_states.keys()))
        else:
            with torch.no_grad():
                action = max(
                    next_states,
                    key=lambda a: model(torch.tensor(next_states[a], dtype=torch.float32).unsqueeze(0)).item(),
                )
        next_obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        BUFFER.append((obs[:4], action, reward, next_obs[:4], float(done)))
        obs = next_obs
        if done:
            obs, _ = env.reset()

        if len(BUFFER) >= 32:
            batch = random.sample(BUFFER, 32)
            s, _, r, ns, d = zip(*batch)
            s = torch.tensor(s, dtype=torch.float32)
            ns = torch.tensor(ns, dtype=torch.float32)
            r = torch.tensor(r, dtype=torch.float32).unsqueeze(1)
            d = torch.tensor(d, dtype=torch.float32).unsqueeze(1)
            with torch.no_grad():
                td_target = r + 0.99 * target_model(ns) * (1 - d)
            loss = nn.MSELoss()(model(s), td_target)
            optimizer.zero_grad(); loss.backward(); optimizer.step()

    env.close()


# ── duplicate telemetry POST guard (PPO/A2C only) ───────────────────────────────
# Real incident: live-observed duplicate mean_reward telemetry entries (same
# step, same value, back to back) for a PPO mission. Root cause: PPO/A2C's
# outer training loop runs once per ROLLOUT, not once per episode — an
# episode can span multiple rollouts once the agent survives a while, so
# `episode` may not change between outer-loop passes. The telemetry condition
# only checked `episode % ac_telemetry_interval == 0`, which stays true
# across every subsequent pass until a NEW episode finally completes,
# re-posting the identical payload each time. DQN/actor_critic can't hit
# this — their outer loop runs once per COMPLETED episode by construction,
# so episode always increments exactly once per pass there.

def test_lookahead_ppo_has_duplicate_post_guard(tmp_path, monkeypatch):
    prompt = _prompt_for(tmp_path, monkeypatch, _make_lookahead_plan("lookahead_ppo"))
    assert "_last_posted_episode" in prompt
    assert "episode != _last_posted_episode" in prompt


def test_lookahead_a2c_has_duplicate_post_guard(tmp_path, monkeypatch):
    prompt = _prompt_for(tmp_path, monkeypatch, _make_lookahead_plan("lookahead_a2c"))
    assert "_last_posted_episode" in prompt
    assert "episode != _last_posted_episode" in prompt


def test_lookahead_dqn_has_no_duplicate_post_guard(tmp_path, monkeypatch):
    """DQN's outer loop runs once per completed episode by construction —
    episode always increments each pass, so this guard isn't needed there."""
    prompt = _prompt_for(tmp_path, monkeypatch, _make_lookahead_plan("lookahead_dqn"))
    assert "_last_posted_episode" not in prompt


def test_actor_critic_has_no_duplicate_post_guard(tmp_path, monkeypatch):
    prompt = _prompt_for(tmp_path, monkeypatch, _make_actor_critic_plan())
    assert "_last_posted_episode" not in prompt


def test_duplicate_post_guard_prevents_repeat_posts_when_episode_frozen():
    """Direct reproduction of the live incident: episode count stays frozen
    across multiple outer-loop passes (no episode boundary crossed), and the
    guard must still post exactly once per unique episode count."""
    ac_telemetry_interval = 50
    episode = 50
    ep_rewards = [1.0] * 60
    _last_posted_episode = -1
    posts = []

    for outer_pass in range(5):
        if outer_pass == 2:
            episode = 100  # only advances once, on pass 2 — mimics an episode finally completing
        if (
            len(ep_rewards) >= ac_telemetry_interval
            and episode % ac_telemetry_interval == 0
            and episode > 0
            and episode != _last_posted_episode
        ):
            _last_posted_episode = episode
            posts.append(episode)

    assert posts == [50, 100]  # exactly one post per unique episode count, no duplicates


# ── epsilon persistence across iterations ───────────────────────────────────────
# Real incident: every fresh iteration's script reset epsilon to 1.0, and
# epsilon_decay (0.9995/episode) is far too slow relative to episodes-per-
# iteration to meaningfully decay within one run — e.g. by episode 300,
# epsilon is still ~0.86 (86% of actions still uniformly random). Since the
# model IS warm-started across iterations but epsilon was NOT, training-time
# mean_reward stayed flat and unremarkable (dominated by near-random
# exploration noise) across iterations even as the model's true learned
# quality — visible only in the fully-greedy, zero-exploration eval rollout
# — improved dramatically (mission 1ed39807: mean_reward ~31 the whole way
# through, but eval lines_cleared jumped from 3 to 313). Fixed by persisting
# epsilon to a checkpoint-dir file, loaded on startup and written back on
# every decay step, so it actually continues decaying across iterations
# instead of resetting.

def test_actor_critic_persists_epsilon(tmp_path, monkeypatch):
    prompt = _prompt_for(tmp_path, monkeypatch, _make_actor_critic_plan())
    assert "_eps_path" in prompt
    assert 'os.path.exists(_eps_path) else 1.0' in prompt
    assert 'open(_eps_path, "w").write(str(epsilon))' in prompt


def test_lookahead_dqn_persists_epsilon(tmp_path, monkeypatch):
    prompt = _prompt_for(tmp_path, monkeypatch, _make_lookahead_plan("lookahead_dqn"))
    assert "_eps_path" in prompt
    assert 'os.path.exists(_eps_path) else 1.0' in prompt
    assert 'open(_eps_path, "w").write(str(epsilon))' in prompt


def test_lookahead_ppo_persists_epsilon(tmp_path, monkeypatch):
    prompt = _prompt_for(tmp_path, monkeypatch, _make_lookahead_plan("lookahead_ppo"))
    assert "_eps_path" in prompt
    assert 'os.path.exists(_eps_path) else 1.0' in prompt
    assert 'open(_eps_path, "w").write(str(epsilon))' in prompt


def test_lookahead_a2c_persists_epsilon(tmp_path, monkeypatch):
    prompt = _prompt_for(tmp_path, monkeypatch, _make_lookahead_plan("lookahead_a2c"))
    assert "_eps_path" in prompt
    assert 'os.path.exists(_eps_path) else 1.0' in prompt
    assert 'open(_eps_path, "w").write(str(epsilon))' in prompt


def test_epsilon_persistence_carries_forward_across_simulated_iterations(tmp_path):
    """Direct reproduction of the fix's core behavior: a fresh 'script'
    resuming from a saved epsilon.txt continues decay instead of resetting."""
    import os as _os
    eps_path = str(tmp_path / "epsilon.txt")

    epsilon = float(open(eps_path).read().strip()) if _os.path.exists(eps_path) else 1.0
    assert epsilon == 1.0  # iteration 0: no file yet, starts fresh
    for _ in range(300):
        epsilon = max(0.01, epsilon * 0.9995)
    open(eps_path, "w").write(str(epsilon))
    iteration_0_end = epsilon

    # Simulate a brand new script execution (iteration 1) reading the same path
    epsilon = float(open(eps_path).read().strip()) if _os.path.exists(eps_path) else 1.0
    assert epsilon == iteration_0_end  # continues, does not reset to 1.0
    assert epsilon < 1.0


# ── recipe-driven env_kwargs and hyperparams tests ────────────────────────────

def test_resolve_env_kwargs_snake_reads_from_recipe():
    """Snake-v0 gets obs_type and max_steps from snake_ppo_v1.yaml when plan omits them."""
    from backend.agent.code_generator import _resolve_env_kwargs
    result = _resolve_env_kwargs("Snake-v0", None)
    assert result["obs_type"] == "features"
    assert result["max_steps"] == 2000


def test_resolve_env_kwargs_plan_overrides_recipe():
    """Explicit plan env_kwargs override recipe defaults."""
    from backend.agent.code_generator import _resolve_env_kwargs
    result = _resolve_env_kwargs("Snake-v0", {"obs_type": "grid", "max_steps": 500})
    assert result["obs_type"] == "grid"
    assert result["max_steps"] == 500


def test_resolve_env_kwargs_non_snake_unchanged():
    """Envs with no recipe are returned as-is."""
    from backend.agent.code_generator import _resolve_env_kwargs
    result = _resolve_env_kwargs("CartPole-v1", {"foo": "bar"})
    assert result == {"foo": "bar"}
    assert "obs_type" not in result


def test_resolve_hyperparams_snake_uses_recipe_total_timesteps():
    """Snake-v0 gets total_timesteps=3_000_000 from snake_ppo_v1.yaml when plan omits it."""
    from backend.agent.code_generator import _resolve_hyperparams
    result = _resolve_hyperparams("Snake-v0", {"learning_rate": 0.0003})
    assert result["total_timesteps"] == 3_000_000


def test_resolve_hyperparams_plan_overrides_recipe():
    """Explicit plan total_timesteps overrides recipe value."""
    from backend.agent.code_generator import _resolve_hyperparams
    result = _resolve_hyperparams("Snake-v0", {"total_timesteps": 500_000})
    assert result["total_timesteps"] == 500_000


def test_resolve_hyperparams_dqn_strips_ppo_keys_but_keeps_pivots():
    """PPO leftover keys drop; a real DQN pivot (lr / exploration) must stick."""
    from backend.agent.code_generator import _resolve_hyperparams
    result = _resolve_hyperparams(
        "MinAtar-Seaquest-v0",
        {
            "learning_rate": 0.0005,
            "n_steps": 1024,
            "n_epochs": 10,
            "batch_size": 64,
            "exploration_fraction": 0.4,
        },
        algorithm="DQN",
    )
    assert result["learning_rate"] == 0.0005
    assert result["exploration_fraction"] == 0.4
    assert result["buffer_size"] == 100000
    assert "n_steps" not in result


def test_resolve_hyperparams_named_ppo_seaquest_skips_dqn_recipe():
    from backend.agent.code_generator import _resolve_hyperparams
    result = _resolve_hyperparams(
        "MinAtar-Seaquest-v0",
        {"learning_rate": 0.0003, "n_steps": 2048},
        algorithm="PPO",
    )
    assert result["learning_rate"] == 0.0003
    assert result["n_steps"] == 2048
    assert "buffer_size" not in result


def test_resolve_hyperparams_ppo_seaquest_fills_defaults_when_plan_is_dqn_shaped():
    from backend.agent.code_generator import _resolve_hyperparams
    result = _resolve_hyperparams(
        "MinAtar-Seaquest-v0",
        {
            "learning_rate": 0.001,
            "buffer_size": 100000,
            "exploration_fraction": 0.4,
            "total_timesteps": 300000,
        },
        algorithm="PPO",
    )
    assert result["learning_rate"] == 0.001
    assert result["n_steps"] == 2048
    assert "buffer_size" not in result
    assert "exploration_fraction" not in result


def test_build_user_prompt_snake_uses_recipe_env_kwargs(tmp_path, monkeypatch):
    """Snake-v0 prompt includes obs_type='features' and max_steps=2000 from recipe."""
    monkeypatch.setattr("backend.config.settings.data_path", str(tmp_path))
    monkeypatch.setattr("backend.config.settings.api_port", 8200)
    monkeypatch.setattr("backend.config.settings.sandbox_host", None)

    gen = CodeGenerator(_make_provider())
    plan = {
        "task_type": "rl",
        "algorithm": "PPO",
        "env_id": "Snake-v0",
        "hyperparameters": {"learning_rate": 0.0003},
        "target_metric": {"food_eaten": 20},
    }
    prompt = gen._build_user_prompt("rl", "test-id", plan, str(tmp_path / "ckpt"))
    assert "obs_type='features'" in prompt
    assert "max_steps=2000" in prompt
    assert "total_timesteps=3000000" in prompt


# ── mlx_lora template ─────────────────────────────────────────────────────────

def test_build_user_prompt_mlx_lora_contains_base_model(tmp_path, monkeypatch):
    monkeypatch.setattr("backend.config.settings.data_path", str(tmp_path))
    monkeypatch.setattr("backend.config.settings.api_port", 8200)
    monkeypatch.setattr("backend.config.settings.sandbox_host", None)

    gen = CodeGenerator(_make_provider())
    plan = {
        "task_type": "mlx_lora",
        "algorithm": "lora",
        "dataset": {
            "train": "data/datasets/train.jsonl",
            "valid": "data/datasets/valid.jsonl",
        },
        "hyperparameters": {"base_model": "mlx-community/gemma-3-12b-it-4bit"},
        "target_metric": {"eval_loss": 1.0},
    }
    prompt = gen._build_user_prompt("mlx_lora", "test-id", plan, str(tmp_path / "ckpt"))
    assert "mlx-community/gemma-3-12b-it-4bit" in prompt
    assert "mlx_lm" in prompt


def test_build_user_prompt_mlx_lora_contains_dataset_paths(tmp_path, monkeypatch):
    monkeypatch.setattr("backend.config.settings.data_path", str(tmp_path))
    monkeypatch.setattr("backend.config.settings.api_port", 8200)
    monkeypatch.setattr("backend.config.settings.sandbox_host", None)

    gen = CodeGenerator(_make_provider())
    plan = {
        "task_type": "mlx_lora",
        "algorithm": "lora",
        "dataset": {
            "train": "/my/data/train.jsonl",
            "valid": "/my/data/valid.jsonl",
        },
        "hyperparameters": {"base_model": "mlx-community/gemma-3-12b-it-4bit"},
        "target_metric": {"eval_loss": 1.0},
    }
    prompt = gen._build_user_prompt("mlx_lora", "test-id", plan, str(tmp_path / "ckpt"))
    assert "/my/data/train.jsonl" in prompt
    assert "/my/data/valid.jsonl" in prompt


def test_build_user_prompt_mlx_lora_uses_recipe_defaults(tmp_path, monkeypatch):
    """mlx_lora prompt fills missing HP from mlx_lora_v1.yaml recipe."""
    monkeypatch.setattr("backend.config.settings.data_path", str(tmp_path))
    monkeypatch.setattr("backend.config.settings.api_port", 8200)
    monkeypatch.setattr("backend.config.settings.sandbox_host", None)

    gen = CodeGenerator(_make_provider())
    plan = {
        "task_type": "mlx_lora",
        "algorithm": "lora",
        "dataset": {"train": "train.jsonl", "valid": "valid.jsonl"},
        "hyperparameters": {},  # let recipe fill everything
        "target_metric": {"eval_loss": 1.0},
    }
    prompt = gen._build_user_prompt("mlx_lora", "test-id", plan, str(tmp_path / "ckpt"))
    assert "gemma-3-12b-it-4bit" in prompt
    assert "600" in prompt  # iters from recipe


def test_resolve_hyperparams_mlx_lora_uses_recipe_iters():
    """mlx_lora task gets iters=600 from mlx_lora_v1.yaml when plan omits it."""
    from backend.agent.code_generator import _resolve_hyperparams
    result = _resolve_hyperparams("mlx_lora", {})
    assert result["iters"] == 600


# ── dpo template ──────────────────────────────────────────────────────────────

def test_build_user_prompt_dpo_wraps_existing_script_not_reimplemented(tmp_path, monkeypatch):
    """DPO prompt must be facade-shaped (astratune.make), not hand-built argv."""
    monkeypatch.setattr("backend.config.settings.data_path", str(tmp_path))
    monkeypatch.setattr("backend.config.settings.api_port", 8200)
    monkeypatch.setattr("backend.config.settings.sandbox_host", None)

    gen = CodeGenerator(_make_provider())
    plan = {
        "task_type": "dpo",
        "recipe": "ensemble_dpo_v1",
        "hyperparameters": {},
        "target_metric": {"pass_rate": 0.9},
    }
    prompt = gen._build_user_prompt("dpo", "test-id", plan, str(tmp_path / "ckpt"))
    assert "astratune.make" in prompt
    assert "mlx_dpo" in prompt
    assert "use_execv=True" in prompt
    assert "do NOT reimplement" in prompt


def test_build_user_prompt_dpo_uses_recipe_defaults(tmp_path, monkeypatch):
    """dpo prompt fills missing HP from ensemble_dpo_v1.yaml recipe."""
    monkeypatch.setattr("backend.config.settings.data_path", str(tmp_path))
    monkeypatch.setattr("backend.config.settings.api_port", 8200)
    monkeypatch.setattr("backend.config.settings.sandbox_host", None)

    gen = CodeGenerator(_make_provider())
    plan = {
        "task_type": "dpo",
        "recipe": "ensemble_dpo_v1",
        "hyperparameters": {},   # let recipe fill everything
        "target_metric": {"pass_rate": 0.9},
    }
    prompt = gen._build_user_prompt("dpo", "test-id", plan, str(tmp_path / "ckpt"))
    assert "gemma-3-12b-it-4bit" in prompt
    assert "/Users/kewang/finetune" in prompt
    assert "finetune-env/bin/python" in prompt


def test_build_user_prompt_dpo_routing_only_flag_default_true(tmp_path, monkeypatch):
    monkeypatch.setattr("backend.config.settings.data_path", str(tmp_path))
    monkeypatch.setattr("backend.config.settings.api_port", 8200)
    monkeypatch.setattr("backend.config.settings.sandbox_host", None)

    gen = CodeGenerator(_make_provider())
    plan = {"task_type": "dpo", "recipe": "ensemble_dpo_v1", "hyperparameters": {}, "target_metric": {"pass_rate": 0.9}}
    prompt = gen._build_user_prompt("dpo", "test-id", plan, str(tmp_path / "ckpt"))
    assert "routing_only=True" in prompt


def test_build_user_prompt_dpo_no_telemetry_network_calls(tmp_path, monkeypatch):
    """Astra tails the remote log itself — facade prompt bans network calls."""
    monkeypatch.setattr("backend.config.settings.data_path", str(tmp_path))
    monkeypatch.setattr("backend.config.settings.api_port", 8200)
    monkeypatch.setattr("backend.config.settings.sandbox_host", None)

    gen = CodeGenerator(_make_provider())
    plan = {"task_type": "dpo", "recipe": "ensemble_dpo_v1", "hyperparameters": {}, "target_metric": {"pass_rate": 0.9}}
    prompt = gen._build_user_prompt("dpo", "test-id", plan, str(tmp_path / "ckpt"))
    assert "No network calls" in prompt or "no requests" in prompt.lower()
    assert "Telemetry URL" not in prompt
    assert "astratune.make" in prompt


def test_build_user_prompt_dpo_uses_execv_not_subprocess(tmp_path, monkeypatch):
    """Facade must use_execv (zero-orphan) — no subprocess.run fork in the wrapper."""
    monkeypatch.setattr("backend.config.settings.data_path", str(tmp_path))
    monkeypatch.setattr("backend.config.settings.api_port", 8200)
    monkeypatch.setattr("backend.config.settings.sandbox_host", None)

    gen = CodeGenerator(_make_provider())
    plan = {"task_type": "dpo", "recipe": "ensemble_dpo_v1", "hyperparameters": {}, "target_metric": {"pass_rate": 0.9}}
    prompt = gen._build_user_prompt("dpo", "test-id", plan, str(tmp_path / "ckpt"))
    assert "use_execv=True" in prompt
    assert "astratune.make" in prompt
    assert "subprocess.run(" not in prompt


def test_build_user_prompt_dpo_sets_cwd_to_finetune_dir(tmp_path, monkeypatch):
    """--prompt-template and dpo_train.py's own hardcoded eval-cases path are
    both relative to the process cwd, not the script's own location — must
    os.chdir(finetune_dir) before exec or those loads silently fail."""
    monkeypatch.setattr("backend.config.settings.data_path", str(tmp_path))
    monkeypatch.setattr("backend.config.settings.api_port", 8200)
    monkeypatch.setattr("backend.config.settings.sandbox_host", None)

    gen = CodeGenerator(_make_provider())
    plan = {"task_type": "dpo", "recipe": "ensemble_dpo_v1", "hyperparameters": {}, "target_metric": {"pass_rate": 0.9}}
    prompt = gen._build_user_prompt("dpo", "test-id", plan, str(tmp_path / "ckpt"))
    assert 'os.chdir("/Users/kewang/finetune")' in prompt


def test_resolve_hyperparams_dpo_uses_recipe_beta():
    """dpo task gets beta=0.1 from ensemble_dpo_v1.yaml when plan omits it."""
    from backend.agent.code_generator import _resolve_hyperparams
    result = _resolve_hyperparams("ensemble_dpo_v1", {})
    assert result["beta"] == 0.1


def test_resolve_hyperparams_dpo_ignores_plan_override():
    """The recipe must be authoritative for dpo — unlike every other task
    type, a plan-provided hyperparameter must NOT override it. Confirmed via
    a real incident: a pivot proposed learning_rate=0.001 (a plausible RL-style
    value) which silently overrode the recipe's (then-)5e-7, collapsing a DPO
    run's pass_rate from a 62% baseline to 0% within 50 steps. PIVOT_SYSTEM
    doesn't document dpo/grpo hyperparameter ranges at all, so this must be a
    hard code-level guarantee, not just a prompt-level convention. (Recipe's
    learning_rate has since moved 5e-7 → 2e-6 → 3e-7 as the loss and diagnostics
    changed — this test asserts against whatever the recipe says, not a
    hardcoded value, so it can't go stale the way the literal above did.)"""
    from backend.agent.code_generator import _resolve_hyperparams
    recipe_lr = _resolve_hyperparams("ensemble_dpo_v1", {})["learning_rate"]
    result = _resolve_hyperparams("ensemble_dpo_v1", {"learning_rate": 0.001, "num_layers": 5})
    assert result["learning_rate"] == recipe_lr
    assert result["num_layers"] == 8


def test_resolve_hyperparams_grpo_ignores_plan_override():
    from backend.agent.code_generator import _resolve_hyperparams
    result = _resolve_hyperparams("ensemble_grpo_v1", {"learning_rate": 0.001})
    assert result["learning_rate"] != 0.001


def test_resolve_hyperparams_dpo_allows_sampling_diversity_within_bounds():
    """Real incident: with the recipe fully authoritative, a stuck DPO mission's pivots
    became complete no-ops for 47+ consecutive iterations — nothing ever actually changed
    between relaunches. temp/k_collect are safe to vary (affect what gets collected, not
    model/training stability) and must now pass through, unlike every other key."""
    from backend.agent.code_generator import _resolve_hyperparams
    recipe_lr = _resolve_hyperparams("ensemble_dpo_v1", {})["learning_rate"]
    result = _resolve_hyperparams("ensemble_dpo_v1", {"temp": 0.9, "k_collect": 12})
    assert result["temp"] == 0.9
    assert result["k_collect"] == 12
    # everything else stays recipe-locked
    assert result["learning_rate"] == recipe_lr


def test_resolve_hyperparams_dpo_clamps_sampling_diversity_out_of_range():
    from backend.agent.code_generator import _resolve_hyperparams
    result = _resolve_hyperparams("ensemble_dpo_v1", {"temp": 5.0, "k_collect": 1})
    assert result["temp"] == 1.5
    assert result["k_collect"] == 4


def test_resolve_hyperparams_grpo_allows_num_generations_within_bounds():
    from backend.agent.code_generator import _resolve_hyperparams
    result = _resolve_hyperparams("ensemble_grpo_v1", {"num_generations": 4})
    assert result["num_generations"] == 4


def test_resolve_hyperparams_grpo_clamps_num_generations_above_regression_ceiling():
    """GRPO K pivot ceiling is 8 (raised from the old K=4 grpo_v10_min guard).
    Values above 8 still clamp; 8 itself is in-bounds."""
    from backend.agent.code_generator import _resolve_hyperparams
    result = _resolve_hyperparams("ensemble_grpo_v1", {"num_generations": 8})
    assert result["num_generations"] == 8
    over = _resolve_hyperparams("ensemble_grpo_v1", {"num_generations": 99})
    assert over["num_generations"] == 8


def test_resolve_hyperparams_dpo_warm_start_adapter_overrides_recipe():
    """Real gap: without an explicit warm_start_adapter channel, every dpo/grpo
    iteration re-trained from the recipe's static warm-start adapter forever —
    146 iterations across 26 days on mission 7fd88324 never built on each
    other's own progress. warm_start_adapter must override the recipe's
    static `adapter` value when the mission has a prior-best checkpoint."""
    from backend.agent.code_generator import _resolve_hyperparams
    result = _resolve_hyperparams("ensemble_dpo_v1", {}, warm_start_adapter="adapters/astra_7fd88324")
    assert result["adapter"] == "adapters/astra_7fd88324"


def test_resolve_hyperparams_dpo_no_warm_start_adapter_falls_back_to_recipe():
    from backend.agent.code_generator import _resolve_hyperparams
    result = _resolve_hyperparams("ensemble_dpo_v1", {})
    assert result["adapter"] == "adapters/grpo_v9_min/best"


def test_resolve_hyperparams_dpo_warm_start_adapter_not_settable_via_plan_hp():
    """warm_start_adapter must come only through the dedicated kwarg (sourced from
    Mission.last_checkpoint_path, system-controlled) — plan_hp is LLM/pivot-controlled
    and must not be able to redirect the warm-start adapter through the same
    generic-key channel the learning_rate incident above was about."""
    from backend.agent.code_generator import _resolve_hyperparams
    result = _resolve_hyperparams("ensemble_dpo_v1", {"adapter": "adapters/attacker_controlled"})
    assert result["adapter"] == "adapters/grpo_v9_min/best"


def test_finetune_checkpoint_dir_relative_points_at_best_subdir_not_bare_dir():
    """Real incident: the relative form (for --adapter, warm-start chaining)
    used to be identical to the absolute form's own path (for --save-dir) minus
    the finetune_dir prefix — i.e. pointing at the bare iteration directory,
    which dpo_train.py's --adapter resolves to <dir>/adapters.safetensors, the
    raw final-epoch output. That's NOT the checkpoint that earned the mission
    its reported best score: dpo_train.py separately tracks and saves
    <save-dir>/best/adapters.safetensors whenever eval improves during that
    run, and training within a run has repeatedly been observed to degrade
    from its own starting point by the final epoch. Confirmed live: a
    mission's reported new best of 0.773 only reproduced loading .../best/
    directly (0.7727); the bare directory's final output reproduced 0.2424, a
    completely different, much worse state. The relative form must therefore
    be the *same directory the absolute form is* plus /best appended — not
    equal to it."""
    from backend.agent.code_generator import finetune_checkpoint_dir, finetune_checkpoint_dir_relative
    mission_id = "7fd88324-9e19-4388-8d0c-fb3f482d0fd6"
    absolute = finetune_checkpoint_dir(
        "dpo", {"recipe": "ensemble_dpo_v1", "hyperparameters": {}}, mission_id, 7,
    )
    relative = finetune_checkpoint_dir_relative(mission_id, 7)
    absolute_suffix = absolute.split("adapters/")[-1]
    assert relative == f"adapters/{absolute_suffix}/best"
    assert relative != f"adapters/{absolute_suffix}"


def test_clamp_finetune_pivot_hp_drops_unrecognized_keys():
    from backend.agent.code_generator import _clamp_finetune_pivot_hp
    result = _clamp_finetune_pivot_hp("dpo", {"learning_rate": 0.001, "num_layers": 5, "temp": 1.0})
    assert result == {"temp": 1.0}


def test_clamp_finetune_pivot_hp_is_task_scoped():
    from backend.agent.code_generator import _clamp_finetune_pivot_hp
    # iters was a distill-only knob — a dpo pivot proposing it is dropped
    assert _clamp_finetune_pivot_hp("dpo", {"iters": 500}) == {}
    # distill has NO pivot lever while the pre-RL warm-start experiment runs:
    # a plan-settable iters overrode the recipe (mission 472e226c launched at
    # 800 against a recipe declaring 500), which would have made the warm-start
    # not the only changed variable versus its comparator.
    assert _clamp_finetune_pivot_hp("distill", {"iters": 9999, "temp": 1.0}) == {}
    # dpo/grpo levers are untouched by that pin.
    assert _clamp_finetune_pivot_hp("dpo", {"temp": 9.0}) == {"temp": 1.5}
    assert _clamp_finetune_pivot_hp("grpo", {"num_generations": 99}) == {"num_generations": 8}


# ── grpo template ─────────────────────────────────────────────────────────────

def test_build_user_prompt_grpo_wraps_existing_script_not_reimplemented(tmp_path, monkeypatch):
    """The GRPO template must instruct the AstraRL facade, not reimplementing GRPO math."""
    monkeypatch.setattr("backend.config.settings.data_path", str(tmp_path))
    monkeypatch.setattr("backend.config.settings.api_port", 8200)
    monkeypatch.setattr("backend.config.settings.sandbox_host", None)

    gen = CodeGenerator(_make_provider())
    plan = {
        "task_type": "grpo",
        "recipe": "ensemble_grpo_v1",
        "hyperparameters": {},
        "target_metric": {"pass_rate": 0.9},
    }
    prompt = gen._build_user_prompt("grpo", "test-id", plan, str(tmp_path / "ckpt"))
    assert "astrarl.cli" in prompt or "astrarl.make" in prompt
    assert "do NOT reimplement" in prompt


def test_build_user_prompt_grpo_uses_recipe_defaults(tmp_path, monkeypatch):
    """grpo prompt fills missing HP from ensemble_grpo_v1.yaml recipe."""
    monkeypatch.setattr("backend.config.settings.data_path", str(tmp_path))
    monkeypatch.setattr("backend.config.settings.api_port", 8200)
    monkeypatch.setattr("backend.config.settings.sandbox_host", None)

    gen = CodeGenerator(_make_provider())
    plan = {
        "task_type": "grpo",
        "recipe": "ensemble_grpo_v1",
        "hyperparameters": {},
        "target_metric": {"pass_rate": 0.9},
    }
    prompt = gen._build_user_prompt("grpo", "test-id", plan, str(tmp_path / "ckpt"))
    assert "gemma-3-12b-it-4bit" in prompt
    assert "iters=100" in prompt   # iters from recipe (documented best practice, not the script's raw 300 default)


def test_resolve_hyperparams_grpo_uses_recipe_clip_epsilon():
    """grpo task gets clip_epsilon=0.1 from ensemble_grpo_v1.yaml when plan omits it."""
    from backend.agent.code_generator import _resolve_hyperparams
    result = _resolve_hyperparams("ensemble_grpo_v1", {})
    assert result["clip_epsilon"] == 0.1


def test_build_user_prompt_grpo_includes_dapo_rollout_flags(tmp_path, monkeypatch):
    """Optional DAPO-lite / openai rollout kwargs appear on astrarl.make(...)."""
    monkeypatch.setattr("backend.config.settings.data_path", str(tmp_path))
    monkeypatch.setattr("backend.config.settings.api_port", 8200)
    monkeypatch.setattr("backend.config.settings.sandbox_host", None)

    gen = CodeGenerator(_make_provider())
    plan = {
        "task_type": "grpo",
        "recipe": "ensemble_grpo_v1",
        "hyperparameters": {
            "clip_epsilon_high": 0.28,
            "dynamic_sample_retries": 2,
            "rollout_backend": "openai",
            "rollout_base_url": "http://127.0.0.1:8081/v1",
        },
        "target_metric": {"pass_rate": 0.9},
    }
    prompt = gen._build_user_prompt("grpo", "test-id", plan, str(tmp_path / "ckpt"))
    assert "astrarl.make" in prompt
    assert "clip_epsilon_high=0.28" in prompt
    assert "dynamic_sample_retries=2" in prompt
    assert 'rollout_backend="openai"' in prompt
    assert 'rollout_base_url="http://127.0.0.1:8081/v1"' in prompt


def test_build_grpo_context_forwards_no_auto_cases(tmp_path, monkeypatch):
    """Recipe no_auto_cases: true must land on astrarl.make as no_auto_cases=True."""
    monkeypatch.setattr("backend.config.settings.data_path", str(tmp_path))
    monkeypatch.setattr("backend.config.settings.api_port", 8200)
    monkeypatch.setattr("backend.config.settings.sandbox_host", None)

    gen = CodeGenerator(_make_provider())
    plan = {
        "task_type": "grpo",
        "recipe": "ensemble_grpo_v1",
        "hyperparameters": {
            "no_auto_cases": True,
            "no_auto_focus": True,
            "baseline_mode": "group_mean",
            "kl_beta": 0.02,
            "ppo_epochs": 2,
            "prompts_per_step": 4,
        },
        "target_metric": {"pass_rate": 0.9},
    }
    ctx = gen._build_grpo_context("test-id", plan, str(tmp_path / "ckpt"))
    script = gen._build_user_prompt("grpo", "test-id", plan, str(tmp_path / "ckpt"))
    assert "no_auto_cases=True" in ctx["facade_dapo_kwargs"]
    assert "no_auto_focus=True" in ctx["facade_dapo_kwargs"]
    assert 'baseline_mode="group_mean"' in ctx["facade_dapo_kwargs"]
    assert "kl_beta=0.02" in ctx["facade_dapo_kwargs"]
    assert "ppo_epochs=2" in ctx["facade_dapo_kwargs"]
    assert "prompts_per_step=4" in ctx["facade_dapo_kwargs"]
    assert "no_auto_cases=True" in script


def test_build_grpo_context_generic_cold_start_uses_learner_and_dataset(tmp_path, monkeypatch):
    """QU / mlx_grpo_generic: learner_id + no_warmstart + dataset_path, no planner adapter."""
    monkeypatch.setattr("backend.config.settings.data_path", str(tmp_path))
    monkeypatch.setattr("backend.config.settings.api_port", 8200)
    monkeypatch.setattr("backend.config.settings.sandbox_host", None)
    monkeypatch.setattr(
        "backend.agent.code_generator._load_recipe_for_env",
        lambda *_a, **_k: {
            "name": "ensemble_qu_grpo_v1",
            "task_type": "grpo",
            "learner_id": "mlx_grpo_generic",
            "hyperparameters": {
                "no_warmstart": True,
                "dataset_path": "data/query_understanding",
                "learning_rate": 1e-6,
                "num_layers": -1,
                "base_model": "mlx-community/gemma-3-1b-it-4bit",
                "no_auto_cases": True,
                "baseline_mode": "group_mean",
                "kl_beta": 0.02,
            },
        },
    )
    monkeypatch.setattr(
        "backend.agent.code_generator._resolve_hyperparams",
        lambda recipe_key, plan_hp, **kw: {
            **{
                "no_warmstart": True,
                "dataset_path": "data/query_understanding",
                "learning_rate": 1e-6,
                "num_layers": -1,
                "base_model": "mlx-community/gemma-3-1b-it-4bit",
                "no_auto_cases": True,
                "baseline_mode": "group_mean",
                "kl_beta": 0.02,
                "lora_rank": 16,
                "lora_scale": 20.0,
                "lora_dropout": 0.0,
                "iters": 80,
                "num_generations": 6,
                "temp": 1.0,
                "max_tokens": 256,
                "eval_max_tokens": 256,
                "finetune_dir": "/Users/kewang/finetune",
                "python_bin": "/Users/kewang/finetune-env/bin/python",
                "use_case": "ensemble",
            },
            **(plan_hp or {}),
        },
    )

    gen = CodeGenerator(_make_provider())
    plan = {
        "task_type": "grpo",
        "recipe": "ensemble_qu_grpo_v1",
        "learner_id": "mlx_grpo_generic",
        "hyperparameters": {"use_case": "ensemble"},
    }
    ctx = gen._build_grpo_context("qu-id", plan, str(tmp_path / "ckpt"))
    assert ctx["learner_id"] == "mlx_grpo_generic"
    assert ctx["adapter"] == ""
    assert "no_warmstart=True" in ctx["facade_dapo_kwargs"]
    assert 'dataset_path="data/query_understanding"' in ctx["facade_dapo_kwargs"]
    assert "no_auto_cases=True" in ctx["facade_dapo_kwargs"]
    assert 'baseline_mode="group_mean"' in ctx["facade_dapo_kwargs"]
    assert "kl_beta=0.02" in ctx["facade_dapo_kwargs"]
    assert ctx["learning_rate"] == 1e-6
    assert ctx["num_layers"] == -1
    assert ctx["base_model"] == "mlx-community/gemma-3-1b-it-4bit"

    # Generic wrapper must omit routing-only flags and pass static safety check.
    from backend.agent.code_generator import _GRPO_GENERIC_REMOTE_WRAPPER
    from backend.agent.code_safety_classifier import CodeSafetyClassifier

    cold_script = _GRPO_GENERIC_REMOTE_WRAPPER.format(**ctx)
    assert '"mlx_grpo_generic"' in cold_script
    assert "no_warmstart=True" in cold_script
    assert 'dataset_path="data/query_understanding"' in cold_script
    for routing_flag in ("email_weight=", "focus_weight=", "routing_only=", "prompt_template=", "reward_schema=", 'adapter=""'):
        assert routing_flag not in cold_script
    assert CodeSafetyClassifier._static_check(cold_script).safe

    # On iter 1+ with warm_start_adapter, no_warmstart must clear so chaining works.
    warm_ctx = gen._build_grpo_context(
        "qu-id", plan, str(tmp_path / "ckpt1"), current_iteration=1,
        warm_start_adapter="adapters/astra_qu_iter0/best",
    )
    assert warm_ctx["adapter"] == "adapters/astra_qu_iter0/best"
    assert "no_warmstart=True" not in warm_ctx["facade_dapo_kwargs"]
    warm_script = _GRPO_GENERIC_REMOTE_WRAPPER.format(**warm_ctx)
    assert 'adapter="adapters/astra_qu_iter0/best"' in warm_script
    assert "no_warmstart=True" not in warm_script
    assert CodeSafetyClassifier._static_check(warm_script).safe


def test_resolve_hyperparams_clears_no_warmstart_when_chaining(tmp_path, monkeypatch):
    """Cold-start recipe no_warmstart: true must clear on iter 1+ warm_start_adapter."""
    from backend.agent.code_generator import _resolve_hyperparams

    recipe_file = tmp_path / "cold_grpo_v1.yaml"
    recipe_file.write_text(
        "name: cold_grpo_v1\n"
        "task_type: grpo\n"
        "learner_id: mlx_grpo_generic\n"
        "hyperparameters:\n"
        "  no_warmstart: true\n"
        "  learning_rate: 0.000001\n",
        encoding="utf-8",
    )
    monkeypatch.setattr("backend.services.recipe_paths.find_recipe_file", lambda _name: recipe_file)
    iter0 = _resolve_hyperparams("cold_grpo_v1", {})
    assert iter0["no_warmstart"] is True

    iter1 = _resolve_hyperparams(
        "cold_grpo_v1", {}, warm_start_adapter="adapters/astra_cold_iter0/best",
    )
    assert iter1["adapter"] == "adapters/astra_cold_iter0/best"
    assert iter1["no_warmstart"] is False
    assert iter1["no_adapter"] is False


def test_grpo_pivot_num_generations_allows_k8():
    from backend.agent.code_generator import _FINETUNE_PIVOT_RANGES_BY_TASK

    assert _FINETUNE_PIVOT_RANGES_BY_TASK["grpo"]["num_generations"] == (2, 8)


def test_resolve_hyperparams_grpo_num_layers_matches_warm_start_adapter():
    """num_layers MUST be 8 (not grpo_train.py's raw --num-layers default of 16) —
    all current warm-start adapters (grpo_v9_min/best, retrain_best) are 8-layer;
    a mismatch is a LoRA weight shape error at load time, not a soft warning."""
    from backend.agent.code_generator import _resolve_hyperparams
    result = _resolve_hyperparams("ensemble_grpo_v1", {})
    assert result["num_layers"] == 8


def test_resolve_hyperparams_grpo_uses_current_best_warm_start_adapter():
    """Warm-start must be the documented current-best grpo_v9_min/best, not
    grpo_train.py's generic (and mutable) DEFAULT_ADAPTER constant."""
    from backend.agent.code_generator import _resolve_hyperparams
    result = _resolve_hyperparams("ensemble_grpo_v1", {})
    assert result["adapter"] == "adapters/grpo_v9_min/best"


def test_resolve_hyperparams_grpo_uses_documented_iters_not_raw_default():
    """docs/FINETUNE.md: 'use 100 — gains are front-loaded', not the raw
    --iters default of 300."""
    from backend.agent.code_generator import _resolve_hyperparams
    result = _resolve_hyperparams("ensemble_grpo_v1", {})
    assert result["iters"] == 100


def test_resolve_hyperparams_grpo_uses_documented_max_tokens_not_raw_default():
    """docs/FINETUNE.md: 'use 96 — skill name appears in first ~80 tokens,
    halves step time', not the raw --max-tokens default of 256."""
    from backend.agent.code_generator import _resolve_hyperparams
    result = _resolve_hyperparams("ensemble_grpo_v1", {})
    assert result["max_tokens"] == 96


def test_resolve_hyperparams_grpo_email_weight_excludes_email_cases():
    """All runs since grpo_v8_min use --email-weight 0 ('GRPO-impenetrable'),
    not the raw --email-weight default of 3."""
    from backend.agent.code_generator import _resolve_hyperparams
    result = _resolve_hyperparams("ensemble_grpo_v1", {})
    assert result["email_weight"] == 0


def test_resolve_hyperparams_grpo_chained_uses_dpo_champion():
    """Chained GRPO recipe must warm-start from Stage 2 DPO champion with 4-layer LoRA."""
    from backend.agent.code_generator import _resolve_hyperparams
    result = _resolve_hyperparams("ensemble_sft_dpo_grpo_v1", {})
    assert result["adapter"] == "adapters/astra_4604539c_iter0/best"
    assert result["num_layers"] == 4
    assert result["lora_rank"] == 8
    assert result["prompt_template"] == "backend/prompts/conductor_min.md"


def test_build_user_prompt_dpo_includes_save_pairs(tmp_path, monkeypatch):
    """save_pairs must always be passed so a future pivot can reuse collected pairs."""
    monkeypatch.setattr("backend.config.settings.data_path", str(tmp_path))
    monkeypatch.setattr("backend.config.settings.api_port", 8200)
    monkeypatch.setattr("backend.config.settings.sandbox_host", None)

    gen = CodeGenerator(_make_provider())
    plan = {"task_type": "dpo", "recipe": "ensemble_dpo_v1", "hyperparameters": {}, "target_metric": {"pass_rate": 0.9}}
    prompt = gen._build_user_prompt("dpo", "test-id12345", plan, str(tmp_path / "ckpt"))
    assert 'save_pairs="/Users/kewang/finetune/logs/astra_test-id1_pairs.jsonl"' in prompt


def test_build_user_prompt_grpo_no_telemetry_network_calls(tmp_path, monkeypatch):
    """Same no-network-calls requirement as dpo — astra tails the log itself."""
    monkeypatch.setattr("backend.config.settings.data_path", str(tmp_path))
    monkeypatch.setattr("backend.config.settings.api_port", 8200)
    monkeypatch.setattr("backend.config.settings.sandbox_host", None)

    gen = CodeGenerator(_make_provider())
    plan = {"task_type": "grpo", "recipe": "ensemble_grpo_v1", "hyperparameters": {}, "target_metric": {"pass_rate": 0.9}}
    prompt = gen._build_user_prompt("grpo", "test-id", plan, str(tmp_path / "ckpt"))
    # Healer/docs template still bans network; live canned facade uses astrarl.make.
    assert (
        "Do NOT import subprocess or requests" in prompt
        or ("astrarl.make" in prompt and "use_execv=True" in prompt)
    )
    assert "Telemetry URL" not in prompt


def test_build_user_prompt_grpo_uses_execv_not_subprocess(tmp_path, monkeypatch):
    """Facade must use_execv (zero-orphan) — no subprocess.run fork in the wrapper."""
    monkeypatch.setattr("backend.config.settings.data_path", str(tmp_path))
    monkeypatch.setattr("backend.config.settings.api_port", 8200)
    monkeypatch.setattr("backend.config.settings.sandbox_host", None)

    gen = CodeGenerator(_make_provider())
    plan = {"task_type": "grpo", "recipe": "ensemble_grpo_v1", "hyperparameters": {}, "target_metric": {"pass_rate": 0.9}}
    prompt = gen._build_user_prompt("grpo", "test-id", plan, str(tmp_path / "ckpt"))
    assert "use_execv=True" in prompt
    assert "astrarl.make" in prompt
    assert "subprocess.run(" not in prompt


def test_build_user_prompt_grpo_sets_cwd_to_finetune_dir(tmp_path, monkeypatch):
    """Same cwd requirement as dpo — grpo_train.py also resolves --prompt-template
    and its hardcoded eval-cases path relative to the process cwd."""
    monkeypatch.setattr("backend.config.settings.data_path", str(tmp_path))
    monkeypatch.setattr("backend.config.settings.api_port", 8200)
    monkeypatch.setattr("backend.config.settings.sandbox_host", None)

    gen = CodeGenerator(_make_provider())
    plan = {"task_type": "grpo", "recipe": "ensemble_grpo_v1", "hyperparameters": {}, "target_metric": {"pass_rate": 0.9}}
    prompt = gen._build_user_prompt("grpo", "test-id", plan, str(tmp_path / "ckpt"))
    assert 'os.chdir("/Users/kewang/finetune")' in prompt


def test_build_user_prompt_grpo_smoke_hp_without_reward_schema_does_not_keyerror(tmp_path, monkeypatch):
    """Incomplete smoke plans omit reward_schema; heal-prompt path must default it
    (live incident: KeyError before _GRPO_REMOTE_WRAPPER ran)."""
    monkeypatch.setattr("backend.config.settings.data_path", str(tmp_path))
    monkeypatch.setattr("backend.config.settings.api_port", 8200)
    monkeypatch.setattr("backend.config.settings.sandbox_host", None)

    gen = CodeGenerator(_make_provider())
    plan = {
        "task_type": "grpo",
        "recipe": "ensemble_grpo_astrarl_smoke",
        "gym_id": "routing_prompt",
        "learner_id": "mlx_grpo_routing",
        "hyperparameters": {
            "iters": 3,
            "num_generations": 2,
            "routing_only": True,
            # deliberately omit reward_schema / max_zero_steps / max_one_steps
        },
        "target_metric": {"pass_rate": 0.01},
    }
    prompt = gen._build_user_prompt("grpo", "smoke-id", plan, str(tmp_path / "ckpt"))
    assert 'reward_schema="v1"' in prompt
    assert "astrarl.make" in prompt


def test_generate_training_script_grpo_incomplete_smoke_writes_facade(tmp_path, monkeypatch):
    """Canned GRPO wrapper must survive missing optional HP keys (smoke recipe)."""
    monkeypatch.setattr("backend.config.settings.data_path", str(tmp_path))
    monkeypatch.setattr("backend.config.settings.api_port", 8200)
    monkeypatch.setattr("backend.config.settings.sandbox_host", "mac-mini.local")
    monkeypatch.setattr("backend.config.settings.sandbox_data_path", "/tmp/astra")

    provider = _make_provider("print('should not run')\n")
    gen = CodeGenerator(provider)
    plan = {
        "task_type": "grpo",
        "recipe": "ensemble_grpo_astrarl_smoke",
        "learner_id": "mlx_grpo_routing",
        "hyperparameters": {
            "use_case": "ensemble",
            "iters": 3,
            "num_generations": 2,
            "adapter": "adapters/grpo_v9_min/best",
            "routing_only": True,
        },
        "target_metric": {"pass_rate": 0.01},
    }

    with patch.object(CodeGenerator, "_query_lessons", return_value=[]):
        path = asyncio.get_event_loop().run_until_complete(
            gen.generate_training_script("mission-grpo-smoke", plan)
        )

    text = Path(path).read_text()
    assert "astrarl.make" in text
    assert 'use_case="ensemble"' in text
    assert "mlx_grpo_routing" in text
    assert 'reward_schema="v1"' in text
    assert "use_execv=True" in text
    assert "iters=3" in text
    provider.generate.assert_not_called()


# ── distill template ──────────────────────────────────────────────────────────

def _distill_prompt(tmp_path, monkeypatch, recipe: str = "ensemble_distill_prerl_v1"):
    monkeypatch.setattr("backend.config.settings.data_path", str(tmp_path))
    monkeypatch.setattr("backend.config.settings.api_port", 8200)
    monkeypatch.setattr("backend.config.settings.sandbox_host", None)
    gen = CodeGenerator(_make_provider())
    plan = {
        "task_type": "distill",
        "recipe": recipe,
        "hyperparameters": {},
        "target_metric": {"pass_rate": 0.9},
    }
    return gen._build_user_prompt("distill", "test-id", plan, str(tmp_path / "ckpt"))


def test_build_user_prompt_distill_wraps_existing_script_not_reimplemented(tmp_path, monkeypatch):
    prompt = _distill_prompt(tmp_path, monkeypatch)
    assert "astratune.make" in prompt and "mlx_distill" in prompt
    assert "do NOT" in prompt and "reimplement" in prompt
    assert "teacher_model=" in prompt and "iters=" in prompt


def test_build_user_prompt_distill_uses_recipe_defaults(tmp_path, monkeypatch):
    # Pin the pre-RL warm-start recipe by name (no task_type→Ensemble default).
    prompt = _distill_prompt(tmp_path, monkeypatch, recipe="ensemble_distill_prerl_v1")
    assert "gemma-3-12b-it-4bit" in prompt
    # The active distill recipe (ensemble_distill_prerl_v1) warm-starts from the
    # PRE-RL ancestor. Named as a FILE, not a directory: retrain_v53_min/ also
    # holds a top-level adapters.safetensors, which is the iter500 save rather
    # than the iter400 checkpoint grpo_v9_min was GRPO-trained from — and the
    # directory form is still valid input, so it would load iter500 silently.
    assert 'adapter="adapters/retrain_v53_min/0000400_adapters.safetensors"' in prompt or "adapters/retrain_v53_min/0000400_adapters.safetensors" in prompt
    # Guards the trap directly: the bare directory must never be what we pass.
    assert "adapters/retrain_v53_min\n" not in prompt
    # NOT the post-RL warm-start. retrain_best is byte-identical to
    # grpo_v9_min/best (MD5 f37512c9) — the earlier claim that it was a separate
    # SFT baseline was false, and mission 594322b2 showed that lineage never
    # beating its own warm-start across three scored iterations.
    assert "adapters/retrain_best" not in prompt
    assert "/Users/kewang/finetune" in prompt


def test_build_user_prompt_distill_uses_execv_and_chdir(tmp_path, monkeypatch):
    prompt = _distill_prompt(tmp_path, monkeypatch)
    assert "use_execv=True" in prompt
    assert "subprocess.run(" not in prompt
    assert 'os.chdir("/Users/kewang/finetune")' in prompt


def test_build_user_prompt_distill_no_network_calls(tmp_path, monkeypatch):
    prompt = _distill_prompt(tmp_path, monkeypatch)
    assert "No network calls" in prompt or "no requests" in prompt.lower()
    assert "astratune.make" in prompt


def test_resolve_hyperparams_distill_recipe_authoritative(tmp_path, monkeypatch):
    from backend.agent.code_generator import _resolve_hyperparams
    hp = _resolve_hyperparams("ensemble_distill_prerl_v1", {"learning_rate": 0.9, "num_layers": 99, "iters": 700})
    assert hp["learning_rate"] == 1e-5      # recipe wins
    assert hp["num_layers"] == 8            # recipe wins
    assert hp["iters"] == 500               # recipe wins too — iters is pinned, no pivot lever


def test_resolve_hyperparams_distill_iters_is_pinned_to_recipe(tmp_path, monkeypatch):
    """No plan value can move iters while the pre-RL experiment runs — the
    recipe's 500 must survive any proposal, in range or out."""
    from backend.agent.code_generator import _resolve_hyperparams
    assert _resolve_hyperparams("ensemble_distill_prerl_v1", {"iters": 5000})["iters"] == 500
    assert _resolve_hyperparams("ensemble_distill_prerl_v1", {"iters": 10})["iters"] == 500
    assert _resolve_hyperparams("ensemble_distill_prerl_v1", {"iters": 700})["iters"] == 500


# ── manifest checkpoint patterns ──────────────────────────────────────────────

def test_manifest_checkpoint_pattern_dpo_grpo():
    from backend.services.manifest_generator import _CHECKPOINT_PATTERNS
    assert _CHECKPOINT_PATTERNS["dpo"] == "checkpoints/best/"
    assert _CHECKPOINT_PATTERNS["grpo"] == "checkpoints/best/"
    assert _CHECKPOINT_PATTERNS["distill"] == "checkpoints/best/"
    assert _CHECKPOINT_PATTERNS["opd"] == "checkpoints/best/"


# ── sandbox_host scoping regression (must not leak to non-finetune task types) ─

def test_generate_training_script_rl_uses_local_checkpoint_dir_even_with_sandbox_host(tmp_path, monkeypatch):
    """A configured sandbox_host (for dpo/grpo pinning) must NOT redirect RL
    missions' checkpoint_dir to the remote path — only dpo/grpo do that."""
    monkeypatch.setattr("backend.config.settings.data_path", str(tmp_path))
    monkeypatch.setattr("backend.config.settings.api_port", 8200)
    monkeypatch.setattr("backend.config.settings.sandbox_host", "mac-mini.local")
    monkeypatch.setattr("backend.config.settings.sandbox_data_path", "/tmp/astra")

    code = "import gymnasium as gym\nenv = gym.make('CartPole-v1')\n"
    gen = CodeGenerator(_make_provider(code))

    with patch.object(CodeGenerator, "_query_lessons", return_value=[]):
        path = asyncio.get_event_loop().run_until_complete(
            gen.generate_training_script("mission-rl-with-host", _make_rl_plan())
        )

    # Local data_path, not settings.sandbox_data_path
    assert str(tmp_path) in path
    assert "/tmp/astra" not in path


def test_generate_training_script_dpo_uses_finetune_adapters_dir_with_sandbox_host(tmp_path, monkeypatch):
    """dpo (and grpo) save under finetune_dir/adapters/, matching where
    the product workspace adapter inventory keeps adapters (grpo_v<N>_min/,
    retrain_best/, ...) — not the generic sandbox_data_path checkpoints path.

    DPO is now a canned remote wrapper (no coder LLM) — assert the written
    train.py carries the finetune adapters path.
    """
    monkeypatch.setattr("backend.config.settings.data_path", str(tmp_path))
    monkeypatch.setattr("backend.config.settings.api_port", 8200)
    monkeypatch.setattr("backend.config.settings.sandbox_host", "mac-mini.local")
    monkeypatch.setattr("backend.config.settings.sandbox_data_path", "/tmp/astra")

    provider = _make_provider("print('dpo wrapper')\n")
    gen = CodeGenerator(provider)
    plan = {"task_type": "dpo", "recipe": "ensemble_dpo_v1", "hyperparameters": {}, "target_metric": {"pass_rate": 0.9}}

    with patch.object(CodeGenerator, "_query_lessons", return_value=[]):
        path = asyncio.get_event_loop().run_until_complete(
            gen.generate_training_script("mission-dpo-with-host", plan)
        )

    assert str(tmp_path) in path   # train.py itself is still written locally
    text = Path(path).read_text()
    assert "/Users/kewang/finetune/adapters/astra_mission-" in text
    assert "/tmp/astra" not in text
    assert "astratune.make" in text
    assert "mlx_dpo" in text
    assert "use_execv=True" in text
    provider.generate.assert_not_called()


def test_finetune_checkpoint_dir_uses_recipe_finetune_dir():
    from backend.agent.code_generator import finetune_checkpoint_dir
    result = finetune_checkpoint_dir(
        "dpo",
        {"recipe": "ensemble_dpo_v1", "hyperparameters": {}},
        "abc12345-full-uuid",
        3,
    )
    assert result == "/Users/kewang/finetune/adapters/astra_abc12345_iter3"


def test_finetune_checkpoint_dir_iteration_scoped_never_collides():
    """Real incident: mission-level-only paths (no iteration in the path at
    all) meant every iteration's --save-dir write clobbered whatever the
    previous iteration had left there — including a genuine best checkpoint,
    once Phase 35's chaining fix started reading a later iteration's
    --adapter from that same shared directory. Different iterations of the
    same mission must never resolve to the same directory."""
    from backend.agent.code_generator import finetune_checkpoint_dir, finetune_checkpoint_dir_relative
    mission_id = "abc12345-full-uuid"
    plan = {"recipe": "ensemble_dpo_v1", "hyperparameters": {}}
    assert finetune_checkpoint_dir("dpo", plan, mission_id, 0) != \
        finetune_checkpoint_dir("dpo", plan, mission_id, 1)
    assert finetune_checkpoint_dir_relative(mission_id, 0) != finetune_checkpoint_dir_relative(mission_id, 1)


def test_detect_backend_ignores_sandbox_host():
    """_detect_backend() must not treat a configured sandbox_host as the
    general default — only _FINETUNE_REMOTE_TASK_TYPES force ssh, in launch()."""
    from backend.sandbox.manager import _detect_backend
    with patch("backend.sandbox.manager.settings.sandbox_host", "mac-mini.local"):
        assert _detect_backend() != "ssh"


def test_resolve_hyperparams_mlx_lora_plan_overrides_iters():
    """Explicit plan iters overrides recipe."""
    from backend.agent.code_generator import _resolve_hyperparams
    result = _resolve_hyperparams("mlx_lora", {"iters": 100})
    assert result["iters"] == 100


# ── _inject_curriculum ────────────────────────────────────────────────────────

_SAMPLE_PHASES = [
    {"grid_h": 8,  "grid_w": 8,  "food_target": 15, "timesteps": 300000},
    {"grid_h": 12, "grid_w": 12, "food_target": 40, "timesteps": 700000},
    {"grid_h": 16, "grid_w": 16, "food_target": 100, "timesteps": 2000000},
]

_SAMPLE_ENV_KWARGS = {
    "obs_type": "features",
    "food_reward": 20.0,
    "death_penalty": -10.0,
    "max_steps": 2000,
}

def _make_injectable_script() -> str:
    """Minimal script with the two hooks _inject_curriculum looks for."""
    return (
        "import os\n"
        "import gymnasium as gym\n"
        "import numpy as np\n"
        "import logging\n"
        "env = gym.make('Snake-v0')\n"
        "class CustomCallback(BaseCallback):\n"
        "    def __init__(self, verbose=0):\n"
        "        super().__init__(verbose=verbose)\n"
        "        try:\n"
        '            self._best_reward = float(open("ckpt/best_score.txt").read().strip())\n'
        "        except Exception:\n"
        '            self._best_reward = float("-inf")\n'
        "    def _on_step(self) -> bool:\n"
        "        if self.n_calls % 2048 == 0:\n"
        "            pass\n"
        "        return True\n"
        "callback = CustomCallback()\n"
        "model.learn(total_timesteps=3000000, callback=callback)\n"
        "model.save('ckpt/last_model')\n"
    )


def test_inject_curriculum_replaces_learn_call():
    code = _make_injectable_script()
    result = CodeGenerator._inject_curriculum(code, _SAMPLE_PHASES, "Snake-v0", _SAMPLE_ENV_KWARGS)
    assert "model.learn(total_timesteps=3000000, callback=callback)" not in result
    assert "_CURRICULUM_PHASES" in result
    assert "for _ph_idx, _ph in enumerate(_CURRICULUM_PHASES):" in result


def test_inject_curriculum_phases_list_present():
    code = _make_injectable_script()
    result = CodeGenerator._inject_curriculum(code, _SAMPLE_PHASES, "Snake-v0", _SAMPLE_ENV_KWARGS)
    assert '"grid_h": 8' in result
    assert '"food_target": 15' in result
    assert '"timesteps": 2000000' in result


def test_inject_curriculum_set_env_per_phase():
    code = _make_injectable_script()
    result = CodeGenerator._inject_curriculum(code, _SAMPLE_PHASES, "Snake-v0", _SAMPLE_ENV_KWARGS)
    assert "model.set_env(_ph_env)" in result


def test_inject_curriculum_grid_dims_come_from_phase():
    """grid_h/grid_w must be passed from the phase dict, not hardcoded from env_kwargs."""
    code = _make_injectable_script()
    result = CodeGenerator._inject_curriculum(code, _SAMPLE_PHASES, "Snake-v0", _SAMPLE_ENV_KWARGS)
    assert '_ph["grid_h"]' in result
    assert '_ph["grid_w"]' in result


def test_inject_curriculum_excludes_grid_dims_from_base_kwargs():
    """grid_h/grid_w must not appear in the base astragym.make call (they come from phase)."""
    env_kw_with_grid = {**_SAMPLE_ENV_KWARGS, "grid_h": 16, "grid_w": 16}
    code = _make_injectable_script()
    result = CodeGenerator._inject_curriculum(code, _SAMPLE_PHASES, "Snake-v0", env_kw_with_grid)
    for line in result.splitlines():
        if "_ph_gym = astragym.make" in line:
            assert "grid_h=16" not in line
            assert "grid_w=16" not in line
            assert '_ph["grid_h"]' in line or "grid_h=_ph" in result


def test_inject_curriculum_adds_phase_best_metric_to_init():
    code = _make_injectable_script()
    result = CodeGenerator._inject_curriculum(code, _SAMPLE_PHASES, "Snake-v0", _SAMPLE_ENV_KWARGS)
    assert "self._phase_best_metric = 0" in result


def test_inject_curriculum_adds_food_tracking_to_on_step():
    code = _make_injectable_script()
    result = CodeGenerator._inject_curriculum(code, _SAMPLE_PHASES, "Snake-v0", _SAMPLE_ENV_KWARGS)
    assert 'self.locals.get("infos"' in result
    assert 'self.locals.get("dones"' in result
    assert "self._phase_best_metric" in result
    assert '"food_eaten" in _info' in result  # default metric_name


def test_inject_curriculum_reset_num_timesteps_only_on_first_phase():
    """reset_num_timesteps=True only for phase 0 so step counter is continuous."""
    code = _make_injectable_script()
    result = CodeGenerator._inject_curriculum(code, _SAMPLE_PHASES, "Snake-v0", _SAMPLE_ENV_KWARGS)
    assert "reset_num_timesteps=(_ph_idx == 0)" in result


# ── _inject_curriculum: Tetris-shaped phases (no grid dims) ────────────────────
# Real incident: this function was hardcoded entirely for Snake's phase shape.
# A recipe merge gave Tetris-v0 a curriculum for the first time
# (max_lines_cleared/max_iterations, no grid_h/grid_w — the board is fixed
# 20x10) and every phase transition crashed with KeyError: 'grid_h' because
# the old code unconditionally referenced _ph["grid_h"]/_ph["grid_w"].

_TETRIS_PHASES = [
    {"max_lines_cleared": 50, "max_iterations": 10000},
    {"max_lines_cleared": 100, "max_iterations": 20000},
    {"max_lines_cleared": 200, "max_iterations": 30000},
]


def test_inject_curriculum_tetris_no_grid_dims_in_gym_make():
    """The exact real-incident reproduction: no grid_h/grid_w key access at all."""
    code = _make_injectable_script()
    result = CodeGenerator._inject_curriculum(code, _TETRIS_PHASES, "Tetris-v0", {"max_steps": 1000})
    for line in result.splitlines():
        if "_ph_gym = astragym.make" in line:
            assert "grid_h" not in line
            assert "grid_w" not in line
    assert "_ph_env = _ph_gym.raw_env" in result


def test_inject_curriculum_tetris_uses_max_iterations_as_duration():
    code = _make_injectable_script()
    result = CodeGenerator._inject_curriculum(code, _TETRIS_PHASES, "Tetris-v0", {"max_steps": 1000})
    assert 'model.learn(total_timesteps=_ph["max_iterations"]' in result


def test_inject_curriculum_tetris_uses_target_metric_name():
    code = _make_injectable_script()
    result = CodeGenerator._inject_curriculum(
        code, _TETRIS_PHASES, "Tetris-v0", {"max_steps": 1000}, metric_name="lines_cleared"
    )
    assert '"lines_cleared" in _info' in result
    assert '_info["lines_cleared"]' in result
    assert '"food_eaten"' not in result


def test_inject_curriculum_no_duration_key_skips_injection():
    """Neither 'timesteps' nor 'max_iterations' present — don't crash, just skip."""
    code = _make_injectable_script()
    bad_phases = [{"max_lines_cleared": 50}]
    result = CodeGenerator._inject_curriculum(code, bad_phases, "Tetris-v0", {})
    assert result == code  # unchanged — original single model.learn() call kept
    assert "model.learn(total_timesteps=3000000, callback=callback)" in result


def test_inject_curriculum_empty_phases_returns_unchanged():
    code = _make_injectable_script()
    result = CodeGenerator._inject_curriculum(code, [], "Tetris-v0", {})
    assert result == code


def test_generate_training_script_snake_injects_curriculum(tmp_path, monkeypatch):
    """End-to-end: Snake-v0 script gets curriculum injected after LLM generation."""
    monkeypatch.setattr("backend.config.settings.data_path", str(tmp_path))
    monkeypatch.setattr("backend.config.settings.api_port", 8200)
    monkeypatch.setattr("backend.config.settings.sandbox_host", None)

    llm_output = _make_injectable_script()
    gen = CodeGenerator(_make_provider(llm_output))
    plan = {
        "task_type": "rl",
        "algorithm": "PPO",
        "env_id": "Snake-v0",
        "hyperparameters": {"learning_rate": 0.0003},
        "target_metric": {"food_eaten": 100},
    }

    with patch.object(CodeGenerator, "_query_lessons", return_value=[]):
        path = asyncio.get_event_loop().run_until_complete(
            gen.generate_training_script("mission-curriculum", plan)
        )

    content = open(path).read()
    assert "_CURRICULUM_PHASES" in content
    assert "model.set_env(_ph_env)" in content
    assert "_phase_best_metric" in content


def test_generate_training_script_non_snake_no_curriculum(tmp_path, monkeypatch):
    """CartPole has no curriculum in its recipe — no injection."""
    monkeypatch.setattr("backend.config.settings.data_path", str(tmp_path))
    monkeypatch.setattr("backend.config.settings.api_port", 8200)
    monkeypatch.setattr("backend.config.settings.sandbox_host", None)

    llm_output = _make_injectable_script()
    gen = CodeGenerator(_make_provider(llm_output))
    plan = _make_rl_plan(env_id="CartPole-v1")

    with patch.object(CodeGenerator, "_query_lessons", return_value=[]):
        path = asyncio.get_event_loop().run_until_complete(
            gen.generate_training_script("mission-cartpole2", plan)
        )

    content = open(path).read()
    assert "_CURRICULUM_PHASES" not in content


# ── valid_algo_keys tests ──────────────────────────────────────────────────────

def test_valid_algo_keys_ppo():
    keys = CodeGenerator.valid_algo_keys("PPO")
    assert "ent_coef" in keys
    assert "vf_coef" in keys
    assert "buffer_size" not in keys


def test_valid_algo_keys_dqn():
    keys = CodeGenerator.valid_algo_keys("DQN")
    assert "buffer_size" in keys
    assert "exploration_fraction" in keys
    assert "ent_coef" not in keys
    assert "vf_coef" not in keys


def test_valid_algo_keys_dqn_excludes_optimize_memory_usage():
    """Real incident: optimize_memory_usage=True crashes SB3's ReplayBuffer
    (ValueError: incompatible with the default handle_timeout_termination=True,
    which isn't exposed here either) — reachable from a live pivot proposal,
    not just a recipe default, so it must never appear in the valid-key
    allowlist at all."""
    assert "optimize_memory_usage" not in CodeGenerator.valid_algo_keys("DQN")


def test_valid_algo_keys_case_insensitive():
    assert CodeGenerator.valid_algo_keys("dqn") == CodeGenerator.valid_algo_keys("DQN")


def test_valid_algo_keys_sb3_ppo_alias():
    assert CodeGenerator.valid_algo_keys("SB3 PPO") == CodeGenerator.valid_algo_keys("PPO")


def test_valid_algo_keys_unknown_returns_empty():
    assert CodeGenerator.valid_algo_keys("UNKNOWN_ALGO") == set()


def test_canonicalize_algorithm_aliases():
    assert canonicalize_algorithm("SB3 PPO") == "PPO"
    assert canonicalize_algorithm("ppo") == "PPO"
    assert canonicalize_algorithm("SB3 DQN") == "DQN"
    assert canonicalize_algorithm("custom_actor_critic") == "ActorCritic"
    assert canonicalize_algorithm("Actor-Critic") == "ActorCritic"
    assert canonicalize_algorithm("") == ""
    assert canonicalize_algorithm("UNKNOWN_ALGO") == "UNKNOWN_ALGO"


# ── distill cold start ───────────────────────────────────────────────────────

_COLD_DISTILL = "ensemble_distill_gemma4b_v1"


def test_cold_start_recipe_emits_no_adapter_not_adapter(tmp_path, monkeypatch):
    """Facade cold start emits no_adapter=True, not adapter=..."""
    prompt = _distill_prompt(tmp_path, monkeypatch, recipe=_COLD_DISTILL)
    assert "no_adapter=True" in prompt
    assert 'adapter="' not in prompt


def test_cold_start_recipe_passes_the_production_prompt_and_long_context(tmp_path, monkeypatch):
    """conductor_gemma.md is 5,144 tokens. distill_train.py silently DROPS any
    example exceeding --max-seq-len, so the 2560 every conductor_min recipe uses
    would drop every example and report "0 examples ready for training"."""
    prompt = _distill_prompt(tmp_path, monkeypatch, recipe=_COLD_DISTILL)
    assert "backend/prompts/conductor_gemma.md" in prompt
    assert "6144" in prompt
    assert "gemma-3-4b-it-4bit" in prompt


def test_chaining_clears_cold_start(tmp_path, monkeypatch):
    """A cold-start recipe is cold for iteration 0 ONLY. Once an iteration has
    produced a checkpoint, later iterations chain from it — emitting
    --no-adapter alongside a real adapter path would be rejected as mutually
    exclusive, and would discard every iteration's progress if it weren't."""
    from backend.agent.code_generator import _resolve_hyperparams
    cold = _resolve_hyperparams(_COLD_DISTILL, {})
    assert cold["no_adapter"] is True
    assert not cold.get("adapter")

    warm = _resolve_hyperparams(
        _COLD_DISTILL, {}, warm_start_adapter="adapters/astra_abc12345_iter0/best")
    assert warm["no_adapter"] is False
    assert warm["adapter"] == "adapters/astra_abc12345_iter0/best"


# ── rft (rejection-sampling fine-tuning) ─────────────────────────────────────

def _rft_prompt(tmp_path, monkeypatch):
    monkeypatch.setattr("backend.config.settings.data_path", str(tmp_path))
    monkeypatch.setattr("backend.config.settings.api_port", 8200)
    monkeypatch.setattr("backend.config.settings.sandbox_host", None)
    gen = CodeGenerator(_make_provider())
    plan = {"task_type": "rft", "recipe": "ensemble_rft_v1", "hyperparameters": {}, "target_metric": {"pass_rate": 0.9}}
    return gen._build_user_prompt("rft", "test-id", plan, str(tmp_path / "ckpt"))


def test_rft_template_wraps_the_existing_script(tmp_path, monkeypatch):
    """Facade use_execv discipline — same pid as rft_train.py."""
    p = _rft_prompt(tmp_path, monkeypatch)
    assert "astratune.make" in p and "mlx_rft" in p
    assert "use_execv=True" in p
    assert "subprocess.run(" not in p
    assert 'os.chdir("/Users/kewang/finetune")' in p


def test_rft_passes_sampling_args(tmp_path, monkeypatch):
    """k_samples and temp ARE the method — temp must be > 0."""
    p = _rft_prompt(tmp_path, monkeypatch)
    m = re.search(r"temp=([\d.]+)", p)
    assert m, "rft must pass temp="
    assert float(m.group(1)) > 0.0, f"temp must be > 0, got {m.group(1)}"
    k = re.search(r"k_samples=(\d+)", p)
    assert k and int(k.group(1)) >= 2, "rejection sampling needs at least 2 candidates"
    assert "no_adapter=True" in p  # cold start


def test_rft_uses_production_prompt_and_long_context(tmp_path, monkeypatch):
    """conductor_gemma.md is 5,144 tokens; a 2560 max_seq_len would drop every
    training example, as it would for the distill recipe."""
    p = _rft_prompt(tmp_path, monkeypatch)
    assert "backend/prompts/conductor_gemma.md" in p
    assert "6144" in p
    assert "gemma-3-4b-it-4bit" in p


def test_rft_pivot_lever_is_k_samples_and_temp():
    from backend.agent.code_generator import _clamp_finetune_pivot_hp
    assert _clamp_finetune_pivot_hp("rft", {"k_samples": 99, "temp": 9.0}) == {
        "k_samples": 16, "temp": 1.0}
    assert _clamp_finetune_pivot_hp("rft", {"k_samples": 1}) == {"k_samples": 4}
    # iters is distill's lever, not rft's — and distill's is pinned empty.
    assert _clamp_finetune_pivot_hp("rft", {"iters": 700}) == {}


def test_focus_cases_flag_csv_and_list():
    from backend.agent.code_generator import _focus_cases_flag
    assert _focus_cases_flag({}) == ""
    assert _focus_cases_flag({"focus_cases": ""}) == ""
    assert _focus_cases_flag({"focus_cases": "a,b"}) == '"--focus-cases", "a,b",'
    assert _focus_cases_flag({"focus_cases": ["a", "b"]}) == '"--focus-cases", "a,b",'


def test_force_gold_cases_flag_csv_and_list():
    from backend.agent.code_generator import _force_gold_cases_flag
    assert _force_gold_cases_flag({}) == ""
    assert _force_gold_cases_flag({"force_gold_cases": ""}) == ""
    assert (
        _force_gold_cases_flag({"force_gold_cases": "route_shell_git_status"})
        == '"--force-gold-cases", "route_shell_git_status",'
    )
    assert (
        _force_gold_cases_flag({"force_gold_cases": ["a", "b"]})
        == '"--force-gold-cases", "a,b",'
    )


def test_rft_focus_recipe_emits_focus_cases_and_warm_start(tmp_path, monkeypatch):
    """ensemble_rft_focus_v1: warm-start iter74/best + 9 MR fails from bare_eval."""
    monkeypatch.setattr("backend.config.settings.data_path", str(tmp_path))
    monkeypatch.setattr("backend.config.settings.api_port", 8200)
    monkeypatch.setattr("backend.config.settings.sandbox_host", None)
    gen = CodeGenerator(_make_provider())
    plan = {
        "task_type": "rft",
        "recipe": "ensemble_rft_focus_v1",
        "hyperparameters": {},
        "target_metric": {"pass_rate": 0.889},
    }
    p = gen._build_user_prompt("rft", "test-id", plan, str(tmp_path / "ckpt"))
    assert 'adapter="adapters/astra_7b6c78a6_iter74/best"' in p
    assert "no_adapter=True" not in p
    assert "conductor_min.md" in p
    assert "focus_cases=" in p
    assert "route_shell_git_status" in p
    assert "route_report_kpi_dashboard" in p
    assert "k_samples=8" in p


# ── opd (on-policy distillation) ─────────────────────────────────────────────

def _opd_prompt(tmp_path, monkeypatch):
    monkeypatch.setattr("backend.config.settings.data_path", str(tmp_path))
    monkeypatch.setattr("backend.config.settings.api_port", 8200)
    monkeypatch.setattr("backend.config.settings.sandbox_host", None)
    gen = CodeGenerator(_make_provider())
    plan = {"task_type": "opd", "recipe": "ensemble_opd_v1", "hyperparameters": {}, "target_metric": {"pass_rate": 0.9}}
    return gen._build_user_prompt("opd", "test-id", plan, str(tmp_path / "ckpt"))


def test_opd_template_wraps_the_existing_script(tmp_path, monkeypatch):
    """Facade use_execv discipline via astrarl.make mlx_opd."""
    p = _opd_prompt(tmp_path, monkeypatch)
    assert "astrarl.make" in p and "mlx_opd" in p
    assert "use_execv=True" in p
    assert "subprocess.run(" not in p
    assert 'os.chdir("/Users/kewang/finetune")' in p


def test_opd_passes_teacher_and_sampling_args(tmp_path, monkeypatch):
    p = _opd_prompt(tmp_path, monkeypatch)
    assert "teacher_model=" in p
    assert "gemma-3-12b-it-4bit" in p
    m = re.search(r"temp=([\d.]+)", p)
    assert m and float(m.group(1)) > 0.0
    assert re.search(r"num_generations=(\d+)", p)
    assert re.search(r"kl_coef=([\d.]+)", p)
    assert "no_adapter=True" in p
    assert "conductor_min.md" in p
    assert "conductor_gemma.md" not in p
    assert "6144" in p


def test_opd_pivot_lever_is_num_generations_and_temp():
    from backend.agent.code_generator import _clamp_finetune_pivot_hp
    assert _clamp_finetune_pivot_hp("opd", {"num_generations": 99, "temp": 9.0}) == {
        "num_generations": 4, "temp": 1.0}
    # Live 7b6c78a6 pivots proposed 1.2 — must not pass the state_machine path either.
    assert _clamp_finetune_pivot_hp("opd", {"temp": 1.2}) == {"temp": 1.0}
    assert _clamp_finetune_pivot_hp("opd", {"num_generations": 1}) == {"num_generations": 2}
    assert _clamp_finetune_pivot_hp("opd", {"iters": 700, "k_samples": 8}) == {}


def test_opd_resolve_hyperparams_recipe_authoritative():
    from backend.agent.code_generator import _resolve_hyperparams
    hp = _resolve_hyperparams("ensemble_opd_v1", {"learning_rate": 0.9, "num_layers": 99, "kl_coef": 9.0})
    assert hp["learning_rate"] == 0.000005
    assert hp["num_layers"] == 8
    assert hp["kl_coef"] == 0.15
    assert hp["outcome_bonus"] == 8.0
    assert hp["adv_clip"] == 5.0
    assert hp["clip_epsilon"] == 0.2
    assert hp["num_generations"] == 2
    assert hp["reward_schema"] == "v2"
    assert hp["teacher_model"] == "mlx-community/gemma-3-12b-it-4bit"
    assert hp["prompt_template"] == "backend/prompts/conductor_min.md"


def test_rlcd_wrapper_execs_the_trainer(tmp_path, monkeypatch):
    monkeypatch.setattr("backend.config.settings.data_path", str(tmp_path))
    monkeypatch.setattr("backend.config.settings.api_port", 8200)
    monkeypatch.setattr("backend.config.settings.sandbox_host", None)
    gen = CodeGenerator(_make_provider())
    plan = {"task_type": "rlcd", "recipe": "ensemble_rlcd_v1", "hyperparameters": {}, "target_metric": {"pass_rate": 0.5}}
    script = gen._build_user_prompt("rlcd", "test-id", plan, "/Users/kewang/finetune/adapters/astra_test_iter0")
    assert "astratune.make" in script
    assert "mlx_rlcd" in script
    assert "use_execv=True" in script
    assert "subprocess" not in script
    assert 'os.chdir("/Users/kewang/finetune")' in script
    assert 'stage="1"' in script
    assert 'score="brier"' in script
    assert "sf_coef=0.3" in script
    assert "kl_beta=0.04" in script
    assert "no_adapter=True" in script
    assert "empty_rationale=True" in script


def test_rlcd_pivot_lever_is_num_generations_and_temp():
    from backend.agent.code_generator import _clamp_finetune_pivot_hp
    assert _clamp_finetune_pivot_hp("rlcd", {"num_generations": 99, "temp": 1.4, "learning_rate": 1.0}) == {
        "num_generations": 4,
        "temp": 1.0,
    }


def test_rlcd_empty_rationale_pivot_lever_is_empty():
    """Choice-facing RLCD must not pivot num_generations/temp (2235f69e)."""
    from backend.agent.code_generator import _clamp_finetune_pivot_hp, _resolve_hyperparams

    assert _clamp_finetune_pivot_hp(
        "rlcd",
        {"num_generations": 4, "temp": 0.8},
        empty_rationale=True,
    ) == {}
    # from_scratch / foundation recipes declare empty_rationale — pivot must not
    # override recipe num_generations=1.
    hp = _resolve_hyperparams(
        "ensemble_decision_from_scratch_v1",
        {"num_generations": 4, "temp": 0.8, "learning_rate": 0.9},
    )
    assert hp["num_generations"] == 1
    assert hp["temp"] == 1.0
    assert hp["empty_rationale"] is True
    assert hp["learning_rate"] == 0.000002


def test_rlcd_resolve_hyperparams_recipe_authoritative():
    from backend.agent.code_generator import _resolve_hyperparams
    hp = _resolve_hyperparams("ensemble_rlcd_v1", {"learning_rate": 0.9, "num_layers": 3, "sf_coef": 1.0})
    assert hp["learning_rate"] == 2e-6
    # v1.1: scale=20 / num_layers=-1 collapsed chat generation on bare_eval.
    assert hp["num_layers"] == 8
    assert hp["lora_scale"] == 4.0
    assert hp["sf_coef"] == 0.3
    assert hp["kl_beta"] == 0.04
    assert hp["stage"] == "1"
    assert hp["empty_rationale"] is True
    assert hp["no_adapter"] is True


def test_rlcd_warm_start_clears_cold_start_and_emits_adapter():
    """After iter0, chaining must warm-start — recipe no_adapter is iter-0 only.

    Mission ede50372 iter1 re-emitted --no-adapter because last_checkpoint_path
    was never saved (_raw_goal_val stayed None on the RLCD eval path).
    """
    from backend.agent.code_generator import _format_rlcd_wrapper, _resolve_hyperparams

    warm = _resolve_hyperparams(
        "rlcd", {}, warm_start_adapter="adapters/astra_ede50372_iter0/best",
    )
    assert warm["no_adapter"] is False
    assert warm["adapter"] == "adapters/astra_ede50372_iter0/best"

    wrapped = _format_rlcd_wrapper(warm, "/Users/kewang/finetune/adapters/astra_ede50372_iter1")
    assert "no_adapter=True" not in wrapped
    assert 'adapter="adapters/astra_ede50372_iter0/best"' in wrapped
    assert "empty_rationale=True" in wrapped


def test_rlcd_wrapper_defaults_empty_rationale_when_hp_omits_it():
    from backend.agent.code_generator import _format_rlcd_wrapper

    wrapped = _format_rlcd_wrapper(
        {"adapter": "adapters/x/best", "routing_only": True},
        "/Users/kewang/finetune/adapters/out",
    )
    assert "empty_rationale=True" in wrapped


def test_decision_foundation_wrapper_passes_cases_not_routing():
    from backend.agent.code_generator import _format_rlcd_wrapper, _resolve_hyperparams

    hp = _resolve_hyperparams("ensemble_decision_foundation_v1", {})
    assert hp.get("cases")
    assert hp.get("routing_only") is False
    wrapped = _format_rlcd_wrapper(hp, "/Users/kewang/finetune/adapters/astra_found_iter0")
    assert 'cases="' in wrapped
    # Recipe uses capped foundation_train.jsonl (~800); full foundation_mix (~4k) is expand-only.
    assert "foundation_train.jsonl" in wrapped
    assert "routing_only=False" in wrapped


def test_opd_passes_adv_clip_and_clip_epsilon(tmp_path, monkeypatch):
    p = _opd_prompt(tmp_path, monkeypatch)
    assert "adv_clip=5" in p
    assert "clip_epsilon=0.2" in p
    assert 'reward_schema="v2"' in p
    assert "kl_coef=0.15" in p
    assert "outcome_bonus=8" in p


def test_prompt_pivot_lever_is_empty():
    from backend.agent.code_generator import _clamp_finetune_pivot_hp
    assert _clamp_finetune_pivot_hp("prompt", {"learning_rate": 0.001, "batch_size": 32}) == {}


# ── prompt (prompt-variant optimization) ─────────────────────────────────────

def _prompt_prompt(tmp_path, monkeypatch):
    monkeypatch.setattr("backend.config.settings.data_path", str(tmp_path))
    monkeypatch.setattr("backend.config.settings.api_port", 8200)
    monkeypatch.setattr("backend.config.settings.sandbox_host", None)
    gen = CodeGenerator(_make_provider())
    plan = {"task_type": "prompt", "recipe": "ensemble_prompt_v1", "hyperparameters": {}, "target_metric": {"pass_rate": 0.9}}
    return gen._build_user_prompt("prompt", "test-id", plan, str(tmp_path / "ckpt"))


def test_prompt_template_never_rewrites_the_base_prompt(tmp_path, monkeypatch):
    """astra must not edit the product's committed conductor prompt. A mission
    reads it and appends to a COPY written into its own checkpoint dir; a
    winning variant is a proposal a human promotes."""
    p = _prompt_prompt(tmp_path, monkeypatch)
    assert "Read-then-append ONLY" in p
    assert "never open the base prompt for writing" in p.lower()
    assert "conductor_variant.md" in p


def test_prompt_template_forbids_reproducing_the_base(tmp_path, monkeypatch):
    """conductor_gemma.md is ~5,144 tokens. Asking a codegen model to restate it
    would silently drop content and score worse for a reason invisible in the
    diff — so the template tells it not to try."""
    p = _prompt_prompt(tmp_path, monkeypatch)
    assert "must not try to reproduce it" in p
    assert "EXTRA_RULES" in p


def test_prompt_template_guides_concrete_rules_and_forbids_meta(tmp_path, monkeypatch):
    """Template must steer the LLM toward concrete rules and away from meta-adages."""
    p = _prompt_prompt(tmp_path, monkeypatch)
    assert "Market Analysis" in p
    assert "Business Reporting" in p
    assert "NEVER write abstract meta-rules" in p


def test_prompt_template_freezes_the_clock(tmp_path, monkeypatch):
    """bare_eval does NOT freeze its own clock — only the product's two eval entry
    points do, and this dispatches bare_eval directly. Without the env var the
    prompt carries a live date and iterations are not comparable: five cases
    produced 4 distinct outputs across 4 dates at temperature 0."""
    p = _prompt_prompt(tmp_path, monkeypatch)
    assert "ENSEMBLE_FROZEN_NOW" in p
    assert "2026-09-08T09:00:00" in p


def test_prompt_template_execs_bare_eval_with_the_variant(tmp_path, monkeypatch):
    p = _prompt_prompt(tmp_path, monkeypatch)
    assert "bare_eval.py" in p
    assert "os.execv(" in p
    assert "subprocess.run(" not in p
    assert '"--prompt-template"' in p
    assert "--no-adapter" in p          # scores the prompt, not an adapter
    assert "/Users/kewang/astra-pkg" in p or "astra_pkg_root" in p


def test_generate_training_script_prompt_canned_wrapper(tmp_path, monkeypatch):
    """Live prompt missions freeze the shell; LLM only supplies EXTRA_RULES."""
    import asyncio
    from pathlib import Path
    from unittest.mock import patch

    monkeypatch.setattr("backend.config.settings.data_path", str(tmp_path))
    monkeypatch.setattr("backend.config.settings.api_port", 8200)
    monkeypatch.setattr("backend.config.settings.sandbox_host", "mac-mini.local")

    rules = (
        'For cloud spend, NEVER route to Email; ALWAYS route to Business Reporting.\n'
        'PLANNING EXAMPLE (billing):\n'
        '- Query: "what is our AWS bill"\n'
    )
    provider = _make_provider(rules)
    gen = CodeGenerator(provider)
    plan = {
        "task_type": "prompt",
        "recipe": "ensemble_prompt_v1",
        "hyperparameters": {},
        "target_metric": {"pass_rate": 0.9},
    }
    with patch.object(CodeGenerator, "_query_lessons", return_value=[]):
        path = asyncio.get_event_loop().run_until_complete(
            gen.generate_training_script("mission-prompt-can", plan)
        )
    text = Path(path).read_text()
    assert "EXTRA_RULES =" in text
    assert "Business Reporting" in text
    assert "bare_eval.py" in text
    assert "os.execv(" in text
    assert "/Users/kewang/finetune" in text
    assert "/Users/kewang/astra-pkg" in text
    assert "/Users/kewang/finetune-env" in text
    assert "expanduser" not in text
    assert "ENSEMBLE_FROZEN_NOW" in text
    provider.generate.assert_awaited()


# ── SFT Code Generation Tests ────────────────────────────────────────────────

def test_build_user_prompt_sft_defaults(tmp_path, monkeypatch):
    monkeypatch.setattr("backend.config.settings.data_path", str(tmp_path))
    monkeypatch.setattr("backend.config.settings.api_port", 8200)
    monkeypatch.setattr("backend.config.settings.sandbox_host", None)

    gen = CodeGenerator(_make_provider())
    plan = {
        "task_type": "sft",
        "recipe": "ensemble_sft_v1",
        "target_metric": {"eval_loss": 1.2},
        "hyperparameters": {},
    }
    prompt = gen._build_user_prompt("sft", "mission-sft-default", plan, str(tmp_path / "ckpt"))

    assert ("mlx-community/gemma-3-12b-it-4bit" in prompt or "meta-llama/Llama-3.1-8B" in prompt)
    assert "Validation split: 0.1" in prompt
    assert "Preserve reasoning traces: True" in prompt
    assert "Max sequence length: 2048" in prompt or "Max sequence length: 4096" in prompt
    assert "train_dataset and eval_dataset" in prompt
    assert "fixed seed 42" in prompt
    assert "<think>...</think>" in prompt
    assert "perplexity" in prompt


def test_build_user_prompt_sft_overrides(tmp_path, monkeypatch):
    monkeypatch.setattr("backend.config.settings.data_path", str(tmp_path))
    monkeypatch.setattr("backend.config.settings.api_port", 8200)
    monkeypatch.setattr("backend.config.settings.sandbox_host", None)

    gen = CodeGenerator(_make_provider())
    # No recipe: plan HPs must win (named ensemble_sft_* stems are recipe-authoritative).
    plan = {
        "task_type": "sft",
        "target_metric": {"eval_loss": 0.8},
        "hyperparameters": {
            "base_model": "deepseek-ai/DeepSeek-R1-Distill-Qwen-8B",
            "dataset_path": "data/reasoning_dataset.jsonl",
            "val_split": 0.15,
            "max_seq_length": 8192,
            "preserve_reasoning": False,
            "learning_rate": 5e-5,
            "lora_r": 32,
            "lora_alpha": 64,
            "batch_size": 8,
            "num_epochs": 5,
            "save_steps": 100,
            "eval_steps": 25,
        },
    }
    prompt = gen._build_user_prompt("sft", "mission-sft-custom", plan, str(tmp_path / "ckpt"))

    assert "deepseek-ai/DeepSeek-R1-Distill-Qwen-8B" in prompt
    assert "data/reasoning_dataset.jsonl" in prompt
    assert "Validation split: 0.15" in prompt
    assert "Max sequence length: 8192" in prompt
    assert "Preserve reasoning traces: False" in prompt
    assert "lr=5e-05" in prompt
    assert "r=32" in prompt
    assert "alpha=64" in prompt
    assert "batch=8" in prompt
    assert "epochs=5" in prompt
    assert "save_steps: 100" in prompt
    assert "eval_steps: 25" in prompt


@pytest.mark.asyncio
async def test_sft_generates_remote_wrapper_when_sandbox_host_configured(tmp_path, monkeypatch):
    monkeypatch.setattr("backend.config.settings.data_path", str(tmp_path))
    monkeypatch.setattr("backend.config.settings.api_port", 8200)
    monkeypatch.setattr("backend.config.settings.sandbox_host", "mac-mini.local")

    gen = CodeGenerator(_make_provider())
    plan = {
        "task_type": "sft",
        "target_metric": {"eval_loss": 1.2},
        "hyperparameters": {
            "base_model": "mlx-community/Llama-3.2-1B-Instruct-4bit",
            "dataset_path": "data/datasets/train.jsonl",
            "iters": 150,
            "batch_size": 4,
            "finetune_dir": "/Users/kewang/finetune",
            "python_bin": "/Users/kewang/finetune-env/bin/python",
            "astra_pkg_root": "/Users/kewang/astra-pkg",
        },
    }
    script_path = await gen.generate_training_script("mission-sft-remote", plan)
    with open(script_path) as f:
        content = f.read()

    assert 'os.chdir("/Users/kewang/finetune")' in content
    assert "astratune.make" in content
    assert "mlx_sft" in content
    assert "use_execv=True" in content
    assert 'model="mlx-community/Llama-3.2-1B-Instruct-4bit"' in content
    assert "iters=150" in content


@pytest.mark.asyncio
async def test_sft_generates_remote_wrapper_with_ensemble_sft_v1_recipe_locks_batch_size(tmp_path, monkeypatch):
    monkeypatch.setattr("backend.config.settings.data_path", str(tmp_path))
    monkeypatch.setattr("backend.config.settings.api_port", 8200)
    monkeypatch.setattr("backend.config.settings.sandbox_host", "mac-mini.local")

    gen = CodeGenerator(_make_provider())
    plan = {
        "task_type": "sft",
        "recipe": "ensemble_sft_v1",
        "target_metric": {"eval_loss": 0.8},
        "hyperparameters": {
            "batch_size": 32,  # Planner hallucination attempt
            "iters": 120,
        },
    }
    script_path = await gen.generate_training_script("mission-sft-locked", plan)
    with open(script_path) as f:
        content = f.read()

    assert 'os.chdir("/Users/kewang/finetune")' in content
    assert 'data="data_ft"' in content
    assert "batch_size=2" in content  # Locked to recipe's 2, ignoring 32
    assert "iters=120" in content    # Clamped within safe finetune pivot range
    assert "resume_adapter_file" not in content  # cold 12B SFT recipe


@pytest.mark.asyncio
async def test_sft_1b_v5_wrapper_resumes_retrain_1b_v4(tmp_path, monkeypatch):
    monkeypatch.setattr("backend.config.settings.data_path", str(tmp_path))
    monkeypatch.setattr("backend.config.settings.api_port", 8200)
    monkeypatch.setattr("backend.config.settings.sandbox_host", "mac-mini.local")

    gen = CodeGenerator(_make_provider())
    plan = {
        "task_type": "sft",
        "recipe": "ensemble_sft_1b_v5",
        "target_metric": {"eval_loss": 0.45},
        "hyperparameters": {},
    }
    script_path = await gen.generate_training_script("mission-sft-1b-v5", plan)
    with open(script_path) as f:
        content = f.read()

    assert 'model="mlx-community/gemma-3-1b-it-4bit"' in content
    assert 'data="data_ft"' in content
    assert "num_layers=-1" in content
    assert "lora_rank=16" in content
    assert "lora_scale=20.0" in content
    assert "batch_size=1" in content
    assert "iters=200" in content
    assert 'resume_adapter_file="adapters/retrain_1b_v4/adapters.safetensors"' in content


