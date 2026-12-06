"""Unit tests for RubiksCube-v0."""
from __future__ import annotations

import numpy as np
import gymnasium as gym

from envs.rubiks_cube_env import (
    ACTION_NAMES,
    RubiksCubeEnv,
    register,
    solved_cube,
    _apply_move,
)


def test_obs_and_action_spaces():
    e = RubiksCubeEnv(scramble_moves=3, max_steps=50)
    assert e.action_space.n == 12
    assert e.observation_space.shape == (54,)
    obs, info = e.reset(seed=1)
    assert obs.shape == (54,)
    assert 0.0 <= float(obs.min()) and float(obs.max()) <= 1.0
    assert "solved" in info and "heuristic" in info and "solve_rate" in info


def test_cw_then_ccw_is_identity():
    for a in range(0, 12, 2):
        c = solved_cube()
        _apply_move(c, a)
        _apply_move(c, a ^ 1)
        assert np.array_equal(c, solved_cube()), ACTION_NAMES[a]


def test_four_cw_restores_solved():
    for a in range(0, 12, 2):
        c = solved_cube()
        for _ in range(4):
            _apply_move(c, a)
        assert np.array_equal(c, solved_cube()), ACTION_NAMES[a]


def test_solve_reward_and_terminal():
    e = RubiksCubeEnv(
        scramble_moves=0,
        max_steps=20,
        step_penalty=-0.1,
        distance_weight=0.0,
        solve_bonus=10.0,
    )
    e.reset(seed=0)
    e.step(0)
    _, reward, terminated, truncated, info = e.step(1)
    assert terminated and not truncated
    assert info["solved"] == 1
    assert info["solve_rate"] == 1.0
    assert abs(reward - 9.9) < 1e-6


def test_scramble_increases_heuristic():
    e = RubiksCubeEnv(scramble_moves=5, max_steps=50, distance_weight=0.1)
    _, info = e.reset(seed=42)
    assert info["scramble_moves"] == 5
    assert info["heuristic"] > 0
    assert info["solved"] == 0


def test_distance_shaping_positive_on_progress():
    e = RubiksCubeEnv(
        scramble_moves=0,
        max_steps=20,
        step_penalty=0.0,
        distance_weight=1.0,
        solve_bonus=0.0,
    )
    e.reset(seed=0)
    # One CW move increases heuristic; inverse should decrease it.
    _, r1, _, _, info1 = e.step(0)
    h1 = info1["heuristic"]
    assert h1 > 0
    assert r1 < 0  # heuristic grew
    _, r2, _, _, info2 = e.step(1)
    assert info2["heuristic"] < h1
    assert r2 > 0


def test_viewer_faces_shape():
    e = RubiksCubeEnv(scramble_moves=2)
    e.reset(seed=0)
    faces = e.get_viewer_faces()
    assert len(faces) == 6
    assert all(len(f) == 9 for f in faces)
    assert len(e.get_viewer_grid()) == 54


def test_gym_register():
    register()
    env = gym.make("RubiksCube-v0")
    obs, _ = env.reset(seed=0)
    assert obs.shape == (54,)
    env.close()


def test_register_for_env_id():
    from envs.register import register_for_env_id

    register_for_env_id("RubiksCube-v0")
    env = gym.make("RubiksCube-v0")
    env.reset(seed=1)
    env.close()


def test_recipes_and_env_recipe_map():
    from pathlib import Path

    from backend.agent.code_generator import _ENV_RECIPE, _RUBIKS_SETUP

    dqn = Path("recipes/rubiks_dqn_v1.yaml").read_text()
    ppo = Path("recipes/rubiks_ppo_v1.yaml").read_text()
    assert "task_type: rl" in dqn
    assert "learner_id: sb3_dqn" in dqn
    assert "solve_rate:" in dqn
    assert "scramble_moves:" in dqn
    assert "learner_id: sb3_ppo" in ppo
    assert _ENV_RECIPE["RubiksCube-v0"] == "rubiks_dqn_v1.yaml"
    assert _ENV_RECIPE["RubiksCube-v0/PPO"] == "rubiks_ppo_v1.yaml"
    assert "rubiks_cube_env" in _RUBIKS_SETUP


def test_astragym_make_rubiks():
    import astragym

    gym_wrap = astragym.make("gymnasium:RubiksCube-v0", scramble_moves=2, max_steps=30)
    obs, info = gym_wrap.raw_env.reset(seed=0)
    assert obs.shape == (54,)
    assert "heuristic" in info
    gym_wrap.raw_env.close()
