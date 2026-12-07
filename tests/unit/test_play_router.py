"""Unit tests for backend/routers/play.py — train_config loading and algo dispatch."""
from __future__ import annotations

import json
import os
import pytest


def test_load_train_config_reads_json(tmp_path):
    from backend.routers.play import _load_train_config

    cfg = {"algorithm": "DQN", "env_id": "Snake-v0", "env_kwargs": {"food_reward": 20.0}}
    (tmp_path / "train_config.json").write_text(json.dumps(cfg))

    result = _load_train_config(str(tmp_path))
    assert result["algorithm"] == "DQN"
    assert result["env_kwargs"]["food_reward"] == 20.0


def test_load_train_config_returns_defaults_when_missing(tmp_path):
    from backend.routers.play import _load_train_config

    result = _load_train_config(str(tmp_path))
    assert result["algorithm"] == "PPO"
    assert result["env_kwargs"] == {}


def test_load_train_config_empty_env_kwargs(tmp_path):
    from backend.routers.play import _load_train_config

    cfg = {"algorithm": "PPO", "env_id": "CartPole-v1", "env_kwargs": {}}
    (tmp_path / "train_config.json").write_text(json.dumps(cfg))

    result = _load_train_config(str(tmp_path))
    assert result["env_kwargs"] == {}


def test_get_algo_class_ppo():
    from backend.routers.play import _get_algo_class
    from stable_baselines3 import PPO

    assert _get_algo_class("PPO") is PPO


def test_get_algo_class_dqn():
    from backend.routers.play import _get_algo_class
    from stable_baselines3 import DQN

    assert _get_algo_class("DQN") is DQN


def test_get_algo_class_a2c():
    from backend.routers.play import _get_algo_class
    from stable_baselines3 import A2C

    assert _get_algo_class("A2C") is A2C


def test_get_algo_class_unknown_falls_back_to_ppo():
    from backend.routers.play import _get_algo_class
    from stable_baselines3 import PPO

    # Unknown algorithm → defaults to PPO
    assert _get_algo_class("UNKNOWN") is PPO


def test_get_algo_class_case_insensitive():
    from backend.routers.play import _get_algo_class
    from stable_baselines3 import DQN

    assert _get_algo_class("dqn") is DQN


# ── _checkpoint_algorithm ─────────────────────────────────────────────────────

def test_checkpoint_algorithm_prefers_algo_file(tmp_path):
    from backend.routers.play import _checkpoint_algorithm

    (tmp_path / "best_model_algo.txt").write_text("DQN")
    cfg = {"algorithm": "PPO", "env_kwargs": {}}
    assert _checkpoint_algorithm(str(tmp_path), cfg) == "DQN"


def test_checkpoint_algorithm_falls_back_to_config(tmp_path):
    from backend.routers.play import _checkpoint_algorithm

    cfg = {"algorithm": "PPO", "env_kwargs": {}}
    assert _checkpoint_algorithm(str(tmp_path), cfg) == "PPO"


def test_checkpoint_algorithm_empty_algo_file_falls_back(tmp_path):
    from backend.routers.play import _checkpoint_algorithm

    (tmp_path / "best_model_algo.txt").write_text("   ")
    cfg = {"algorithm": "A2C", "env_kwargs": {}}
    assert _checkpoint_algorithm(str(tmp_path), cfg) == "A2C"


def test_checkpoint_algorithm_no_config_defaults_ppo(tmp_path):
    from backend.routers.play import _checkpoint_algorithm

    assert _checkpoint_algorithm(str(tmp_path), {}) == "PPO"


# ── _tetris_viewer_grid ───────────────────────────────────────────────────────

def test_tetris_viewer_grid_returns_224_elements():
    from backend.routers.play import _tetris_viewer_grid
    from envs.tetris_env import TetrisEnv

    env = TetrisEnv()
    env.reset(seed=0)
    grid = _tetris_viewer_grid(env)
    assert len(grid) == 224


def test_tetris_viewer_grid_board_section_is_binary():
    from backend.routers.play import _tetris_viewer_grid
    from envs.tetris_env import TetrisEnv

    env = TetrisEnv()
    env.reset(seed=0)
    grid = _tetris_viewer_grid(env)
    board = grid[:200]
    assert all(v in (0, 1) for v in board)


def test_tetris_viewer_grid_current_piece_one_hot():
    from backend.routers.play import _tetris_viewer_grid
    from envs.tetris_env import TetrisEnv

    env = TetrisEnv()
    env.reset(seed=0)
    env._current_piece = 3  # S-piece
    grid = _tetris_viewer_grid(env)
    cur_oh = grid[200:207]
    assert cur_oh[3] == 1.0
    assert sum(cur_oh) == 1.0


def test_tetris_viewer_grid_next_piece_one_hot():
    from backend.routers.play import _tetris_viewer_grid
    from envs.tetris_env import TetrisEnv

    env = TetrisEnv()
    env.reset(seed=0)
    env._next_piece = 5  # J-piece
    grid = _tetris_viewer_grid(env)
    nxt_oh = grid[207:214]
    assert nxt_oh[5] == 1.0
    assert sum(nxt_oh) == 1.0


def test_tetris_viewer_grid_heights_match_empty_board():
    from backend.routers.play import _tetris_viewer_grid
    from envs.tetris_env import TetrisEnv

    env = TetrisEnv()
    env.reset(seed=0)
    # Empty board — all column heights should be 0.0
    grid = _tetris_viewer_grid(env)
    heights = grid[214:224]
    assert all(h == 0.0 for h in heights)


# ── _snake_viewer_grid ────────────────────────────────────────────────────────

def test_snake_viewer_grid_returns_256_elements():
    from backend.routers.play import _snake_viewer_grid
    from envs.snake_env import SnakeEnv

    env = SnakeEnv(obs_type="features")
    env.reset(seed=0)
    grid = _snake_viewer_grid(env)
    assert len(grid) == 256


def test_snake_viewer_grid_head_is_1():
    from backend.routers.play import _snake_viewer_grid
    from envs.snake_env import SnakeEnv

    env = SnakeEnv(obs_type="features")
    env.reset(seed=0)
    grid = _snake_viewer_grid(env)
    head_r, head_c = list(env._snake)[-1]
    assert grid[head_r * env.grid_w + head_c] == 1.0


def test_snake_viewer_grid_food_is_minus_1():
    from backend.routers.play import _snake_viewer_grid
    from envs.snake_env import SnakeEnv

    env = SnakeEnv(obs_type="features")
    env.reset(seed=0)
    grid = _snake_viewer_grid(env)
    fr, fc = env._food
    assert grid[fr * env.grid_w + fc] == -1.0


def test_snake_viewer_grid_body_is_0_5():
    from backend.routers.play import _snake_viewer_grid
    from envs.snake_env import SnakeEnv

    env = SnakeEnv(obs_type="features")
    env.reset(seed=0)
    grid = _snake_viewer_grid(env)
    body = list(env._snake)[:-1]
    for r, c in body:
        assert grid[r * env.grid_w + c] == 0.5


def test_checkpoint_dir_for_file_strips_iter_subdir(tmp_path):
    from backend.routers.play import checkpoint_dir_for_file

    p = tmp_path / "checkpoints" / "iter" / "checkpoint_iter_0.zip"
    p.parent.mkdir(parents=True)
    p.write_bytes(b"x")
    assert checkpoint_dir_for_file(str(p)) == str((tmp_path / "checkpoints").resolve())


def test_mission_best_checkpoint_prefers_pth(tmp_path, monkeypatch):
    import backend.routers.play as play

    monkeypatch.setattr(play.settings, "data_path", str(tmp_path))
    d = tmp_path / "missions" / "m1" / "checkpoints"
    d.mkdir(parents=True)
    (d / "best_model.zip").write_bytes(b"z")
    (d / "best_model.pth").write_bytes(b"p")
    assert play.mission_best_checkpoint("m1") == str(d / "best_model.pth")


def test_mission_best_checkpoint_missing(tmp_path, monkeypatch):
    import backend.routers.play as play

    monkeypatch.setattr(play.settings, "data_path", str(tmp_path))
    assert play.mission_best_checkpoint("nope") is None


def test_snake_viewer_grid_works_with_grid_obs_type():
    from backend.routers.play import _snake_viewer_grid
    from envs.snake_env import SnakeEnv

    env = SnakeEnv(obs_type="grid")
    env.reset(seed=0)
    grid = _snake_viewer_grid(env)
    assert len(grid) == 256
    assert 1.0 in grid  # head present


def test_run_episode_pacman_includes_player_dir():
    from backend.routers.play import _run_episode
    from envs.grid_pacman_env import GridPacManEnv
    import numpy as np

    class MockLeftModel:
        device = "cpu"
        def predict(self, obs, deterministic=True):
            return np.array(1), None  # LEFT

    env = GridPacManEnv(max_steps=3)
    env.reset(seed=0)
    env._ghosts = []
    frames, _ = _run_episode(MockLeftModel(), env)
    assert frames
    assert frames[0]["player_dir"] == 2
    assert frames[0]["selected_action"] == "LEFT"


def test_run_episode_handles_0d_numpy_action():
    from backend.routers.play import _run_episode
    from envs.minatar_env import MinAtarBreakoutEnv
    import numpy as np

    class Mock0DModel:
        device = "cpu"
        def predict(self, obs, deterministic=True):
            return np.array(0), None

    env = MinAtarBreakoutEnv()
    model = Mock0DModel()
    frames, reward = _run_episode(model, env)
    assert len(frames) > 0
    assert "selected_action" in frames[0]
    assert frames[0]["selected_action"] == "NOOP"


def test_run_episode_2048_action_masking():
    from backend.routers.play import _run_episode
    from envs.game2048_env import Game2048Env
    import numpy as np

    class MockFixedActionModel:
        device = "cpu"
        def predict(self, obs, deterministic=True):
            # Predict UP (0) always
            return 0, None

    env = Game2048Env(max_steps=20)
    env.reset(seed=0)
    # Put tiles all in top row so UP cannot move
    env._board = np.array([
        [2, 4, 8, 16],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
    ], dtype=np.int32)

    model = MockFixedActionModel()
    frames, reward = _run_episode(model, env)
    assert len(frames) > 0
    # The first action should NOT be UP because UP is invalid
    assert frames[0]["selected_action"] != "UP"
    assert frames[0]["selected_action"] in ("DOWN", "LEFT", "RIGHT")
    # All frames should have moved the board (never static)
    for i in range(1, len(frames)):
        assert frames[i]["grid"] != frames[i - 1]["grid"]


def test_run_episode_rubiks_faces_and_actions():
    from backend.routers.play import _run_episode
    from envs.rubiks_cube_env import RubiksCubeEnv

    class MockRubiksModel:
        device = "cpu"

        def predict(self, obs, deterministic=True):
            return 0, None  # U

    env = RubiksCubeEnv(scramble_moves=1, max_steps=5, distance_weight=0.0)
    env.reset(seed=0)
    frames, _reward = _run_episode(MockRubiksModel(), env)
    assert len(frames) > 0
    assert frames[0]["selected_action"] == "U"
    assert "faces" in frames[0]
    assert len(frames[0]["faces"]) == 6
    assert len(frames[0]["grid"]) == 54
    assert "heuristic" in frames[0]


def test_run_episode_rubiks_frames_carry_move_and_prev_faces():
    """Each Rubik's frame names the move and the cube before it, so the viewer can animate the turn."""
    import numpy as np
    from backend.routers.play import _run_episode
    from envs.rubiks_cube_env import ACTION_NAMES, RubiksCubeEnv, _apply_move

    class Cycle:
        device = "cpu"

        def __init__(self):
            self.n = 0

        def predict(self, obs, deterministic=True):
            a = (4, 8, 2)[self.n % 3]  # F, L, D
            self.n += 1
            return a, None

    env = RubiksCubeEnv(scramble_moves=2, max_steps=4, distance_weight=0.0)
    frames, _reward = _run_episode(Cycle(), env)
    assert len(frames) >= 3
    for f in frames:
        assert f["selected_action"] == ACTION_NAMES[f["move"]]
        flat_prev = np.array([c for face in f["prev_faces"] for c in face], dtype=np.int32)
        _apply_move(flat_prev, f["move"])
        assert flat_prev.tolist() == [c for face in f["faces"] for c in face]
    assert [f["selected_action"] for f in frames[:3]] == ["F", "L", "D"]
    for prev, nxt in zip(frames, frames[1:]):
        assert nxt["prev_faces"] == prev["faces"]


