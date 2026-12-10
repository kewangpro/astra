"""Stage-2 search for RubiksCube-v0: encoding, backward scrambles, beam search."""
from __future__ import annotations

import numpy as np

from envs.rubiks_cube_env import _apply_move, solved_cube, cubie_mismatch
from envs.rubiks_search import (
    backward_scramble_dataset,
    beam_solve,
    encode,
    make_value_net,
)


def _sticker_distance_fn(cubes):
    target = solved_cube()
    return np.sum(cubes != target, axis=1).astype(np.float32)


def test_encode_is_one_hot_per_sticker():
    x = encode(np.stack([solved_cube(), solved_cube()]))
    assert x.shape == (2, 54 * 6)
    assert np.all(x.reshape(2, 54, 6).sum(axis=2) == 1.0)


def test_backward_scramble_labels_match_walk_length():
    rng = np.random.default_rng(0)
    cubes, depths = backward_scramble_dataset(500, max_depth=6, rng=rng)
    assert depths.min() >= 0 and depths.max() <= 6
    solved = cubes[depths == 0]
    assert len(solved) > 0
    assert all(np.array_equal(c, solved_cube()) for c in solved)


def test_beam_solve_path_actually_solves_the_cube():
    rng = np.random.default_rng(1)
    for n in (1, 2, 3):
        c = solved_cube()
        prev = -1
        for _ in range(n):
            a = int(rng.integers(12))
            while prev >= 0 and a == (prev ^ 1):
                a = int(rng.integers(12))
            _apply_move(c, a)
            prev = a
        ok, path = beam_solve(c, _sticker_distance_fn, beam_width=64, max_steps=6)
        assert ok, f"scramble length {n} not solved"
        replay = c.copy()
        for a in path:
            _apply_move(replay, a)
        assert np.array_equal(replay, solved_cube())


def test_beam_solve_on_solved_cube_is_empty_path():
    ok, path = beam_solve(solved_cube(), _sticker_distance_fn, beam_width=8, max_steps=3)
    assert ok and path == []


def test_beam_solve_does_not_mutate_input():
    c = solved_cube()
    _apply_move(c, 0)
    before = c.copy()
    beam_solve(c, _sticker_distance_fn, beam_width=16, max_steps=3)
    assert np.array_equal(c, before)


def test_value_net_output_shape():
    import torch

    net = make_value_net()
    x = torch.zeros(4, 54 * 6)
    assert net(x).shape == (4, 1)


def test_cubie_distance_is_a_valid_search_signal():
    # Sanity: the cubie distance used by the env is zero only when solved.
    c = solved_cube()
    _apply_move(c, 2)
    assert cubie_mismatch(c) > 0


def _run_gen(coro):
    """Run a coroutine on a private loop; asyncio.run() would clear the global loop for later tests."""
    import asyncio

    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()


def test_beam_player_solves_live_cube_one_turn_at_a_time():
    from envs.rubiks_search import BeamPlayer
    from envs.rubiks_cube_env import RubiksCubeEnv

    env = RubiksCubeEnv(scramble_moves=2, seed=3)
    env.reset(seed=3)
    player = BeamPlayer(_sticker_distance_fn, beam_width=256, max_steps=12)
    player.reset()
    cube = env._cube.copy()
    for _ in range(12):
        if np.array_equal(cube, solved_cube()):
            break
        _apply_move(cube, player.next_action(cube))
    assert np.array_equal(cube, solved_cube())


def test_beam_player_reset_clears_cached_path():
    from envs.rubiks_search import BeamPlayer

    player = BeamPlayer(_sticker_distance_fn)
    player.path = [1, 2, 3]
    player.reset()
    assert player.path is None


def test_beam_player_move_scores_rank_the_solving_turn_best():
    from envs.rubiks_search import BeamPlayer

    c = solved_cube()
    _apply_move(c, 4)  # F; F' (5) solves it
    scores = BeamPlayer(_sticker_distance_fn).move_scores(c)
    assert scores.shape == (12,)
    assert scores[5] == 0.0
    assert int(np.argmin(scores)) == 5 and np.all(np.delete(scores, 5) > 0)


def test_play_episode_with_beam_player_reports_move_distribution():
    import gymnasium as gym
    from backend.routers.play import _run_episode
    from envs.register import register_for_env_id
    from envs.rubiks_cube_env import ACTION_NAMES
    from envs.rubiks_search import BeamPlayer

    register_for_env_id("RubiksCube-v0")
    env = gym.make("RubiksCube-v0", scramble_moves=2, max_steps=12)
    frames, _ = _run_episode(BeamPlayer(_sticker_distance_fn), env)
    assert frames
    for f in frames:
        assert set(f["action_probs"]) == set(ACTION_NAMES)
        assert abs(sum(f["action_probs"].values()) - 1.0) < 0.02
        assert set(f["q_values"]) == set(ACTION_NAMES)
        assert f["entropy"] is not None


def test_autodidactic_recipe_declares_trainer_and_matches_ppo_only():
    from backend.agent.code_generator import _load_named_rl_recipe

    recipe = _load_named_rl_recipe("rubiks_autodidactic_v1", "RubiksCube-v0", "PPO")
    assert recipe.get("trainer_type") == "autodidactic_value"
    assert _load_named_rl_recipe("rubiks_autodidactic_v1", "RubiksCube-v0", "SAC") == {}


def test_codegen_autodidactic_writes_script_and_beam_config(tmp_path, monkeypatch):
    import json
    from unittest.mock import AsyncMock, patch

    from backend.agent.code_generator import CodeGenerator
    from backend.config import settings

    monkeypatch.setattr(settings, "data_path", str(tmp_path))
    provider = AsyncMock()
    plan = {
        "task_type": "rl", "algorithm": "PPO", "env_id": "RubiksCube-v0",
        "target_metric": {"solve_rate": 0.5}, "recipe": "rubiks_autodidactic_v1",
        "trainer_type": "autodidactic_value", "env_kwargs": {},
    }
    with patch.object(CodeGenerator, "_query_lessons", return_value=[]):
        path = _run_gen(
            CodeGenerator(provider).generate_training_script("t-ad", plan, current_iteration=2)
        )
    provider.generate.assert_not_called()
    code = open(path).read()
    compile(code, path, "exec")
    assert "trainer_type.txt" in code and "value_net.pt" in code
    assert '_post("loss"' in code and "value_mse" not in code
    assert "_CURRICULUM_PHASES" not in code
    assert "__PROJECT_ROOT__" not in code and "__TELEMETRY_URL__" not in code

    ckpt = tmp_path / "missions" / "t-ad" / "checkpoints" / "train_config.json"
    cfg = json.loads(ckpt.read_text())
    assert cfg["trainer_type"] == "autodidactic_value"
    assert cfg["eval_search"] == "beam"
    assert cfg["beam_width"] == 256 and cfg["beam_max_steps"] == 12
    assert cfg["env_kwargs"]["scramble_moves"] == 10


def test_non_autodidactic_train_config_has_no_beam_keys(tmp_path, monkeypatch):
    import json
    from unittest.mock import AsyncMock, patch

    from backend.agent.code_generator import CodeGenerator
    from backend.config import settings

    monkeypatch.setattr(settings, "data_path", str(tmp_path))
    provider = AsyncMock()
    provider.generate = AsyncMock(return_value="import os\n")
    plan = {
        "task_type": "rl", "algorithm": "PPO", "env_id": "RubiksCube-v0",
        "target_metric": {"solve_rate": 0.5}, "recipe": "rubiks_ppo_gated_v1",
        "env_kwargs": {},
    }
    with patch.object(CodeGenerator, "_query_lessons", return_value=[]):
        _run_gen(CodeGenerator(provider).generate_training_script("t-ppo", plan))
    cfg = json.loads((tmp_path / "missions" / "t-ppo" / "checkpoints" / "train_config.json").read_text())
    assert "eval_search" not in cfg and "beam_width" not in cfg


def test_seeded_metric_rollout_routes_autodidactic_to_beam(tmp_path):
    """GymSuite loader scores a value-net checkpoint by beam solve rate, not SB3."""
    import json

    import torch

    from backend.evaluator.benchmark import _is_autodidactic, seeded_metric_rollout
    from envs.rubiks_search import make_value_net

    ckpt = tmp_path / "checkpoints"
    ckpt.mkdir()
    (ckpt / "trainer_type.txt").write_text("autodidactic_value")
    torch.save(make_value_net().state_dict(), ckpt / "value_net.pt")
    (ckpt / "best_model.pth").write_bytes(b"")  # placeholder; must not be loaded
    (ckpt / "train_config.json").write_text(json.dumps({
        "env_kwargs": {"scramble_moves": 1}, "beam_width": 16, "beam_max_steps": 4,
    }))
    path = str(ckpt / "best_model.pth")
    assert _is_autodidactic(path)
    # One-turn scrambles are always solved: the first beam expansion finds the solution.
    scores = seeded_metric_rollout(
        path,
        "RubiksCube-v0",
        seeds=list(range(5)),
        primary_metric="solve_rate",
        env_kwargs={"scramble_moves": 1},
    )
    assert scores == [1.0] * 5


def test_autodidactic_checkpoint_is_not_actor_critic(tmp_path):
    from backend.evaluator.benchmark import _is_actor_critic, _is_autodidactic

    (tmp_path / "trainer_type.txt").write_text("autodidactic_value")
    path = str(tmp_path / "best_model.pth")
    assert _is_autodidactic(path)
    assert not _is_actor_critic(path)
