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


def test_cubie_shaping_reward_sign_matches_progress():
    e = RubiksCubeEnv(
        scramble_moves=0,
        max_steps=20,
        step_penalty=0.0,
        distance_weight=1.0,
        solve_bonus=0.0,
        shaping="cubie",
    )
    e.reset(seed=0)
    # Turn 0 moves away from solved: cubie distance grows, reward is negative.
    _, r1, _, _, info1 = e.step(0)
    assert info1["heuristic"] > 0
    assert r1 < 0
    # Turn 1 undoes it: cubie distance returns to 0, reward is positive.
    _, r2, _, _, info2 = e.step(1)
    assert info2["heuristic"] == 0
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


def test_named_recipe_overrides_env_default():
    from backend.agent.code_generator import (
        _load_recipe_for_env,
        _recipe_hyperparameters_for,
        _resolve_env_kwargs,
    )

    deep = _load_recipe_for_env("RubiksCube-v0", "PPO", "rubiks_ppo_deep_v1")
    depths = [p["scramble_moves"] for p in deep["curriculum"]["phases"]]
    assert depths == [3, 5, 7]
    assert _recipe_hyperparameters_for("RubiksCube-v0", "PPO", "rubiks_ppo_deep_v1")[
        "total_timesteps"
    ] == 1000000
    kw = _resolve_env_kwargs("RubiksCube-v0", {"distance_weight": 0.2}, "rubiks_ppo_deep_v1")
    assert kw["scramble_moves"] == 7
    assert kw["max_steps"] == 100
    assert kw["distance_weight"] == 0.2


def test_named_recipe_ignored_on_algorithm_or_env_mismatch():
    from backend.agent.code_generator import _load_recipe_for_env

    assert _load_recipe_for_env("RubiksCube-v0", "DQN", "rubiks_ppo_deep_v1")["name"] == "rubiks_dqn_v1"
    assert _load_recipe_for_env("Snake-v0", "PPO", "rubiks_ppo_deep_v1")["name"] != "rubiks_ppo_deep_v1"
    assert _load_recipe_for_env("RubiksCube-v0", "PPO")["name"] == "rubiks_ppo_v1"


def test_state_machine_seeds_named_recipe_hyperparameters():
    from backend.loop.state_machine import LoopStateMachine

    plan = {
        "task_type": "rl",
        "env_id": "RubiksCube-v0",
        "algorithm": "PPO",
        "recipe": "rubiks_ppo_deep_v1",
        "hyperparameters": {"total_timesteps": 500000},
    }
    seeded = LoopStateMachine._seed_plan_algorithm(plan, "Train a RubiksCube-v0 PPO agent")
    assert seeded["hyperparameters"]["total_timesteps"] == 1000000
    assert seeded["hyperparameters"]["ent_coef"] == 0.02


def test_pivot_cannot_change_scramble_depth():
    from backend.loop.state_machine import LoopStateMachine

    # Fresh-plan clamp keeps recipe-owned scramble when already present.
    kw = LoopStateMachine._clamp_env_kwargs(
        {"scramble_moves": 7, "max_steps": 80}, "RubiksCube-v0",
    )
    assert kw["scramble_moves"] == 7
    assert kw["max_steps"] == 80
    # Pivot apply ignores proposed scramble_moves and re-attaches plan depth.
    applied = LoopStateMachine._apply_pivot_env_kwargs(
        {"scramble_moves": 7, "max_steps": 100, "distance_weight": 0.1},
        {"scramble_moves": 10, "max_steps": 80, "distance_weight": 0.05, "solve_bonus": 12.0},
        "RubiksCube-v0",
    )
    assert applied["scramble_moves"] == 7
    assert applied["max_steps"] == 80
    assert applied["distance_weight"] == 0.05
    assert applied["solve_bonus"] == 12.0


def test_rubik_distance_weight_allows_anneal_snake_still_floored():
    from backend.loop.state_machine import LoopStateMachine

    rubik = LoopStateMachine._clamp_env_kwargs(
        {"distance_weight": 0.05, "max_steps": 80}, "RubiksCube-v0",
    )
    assert rubik["distance_weight"] == 0.05
    snake = LoopStateMachine._clamp_env_kwargs(
        {"distance_weight": 0.05, "food_reward": 10.0}, "Snake-v0",
    )
    assert snake["distance_weight"] == 0.1


def test_astragym_make_rubiks():
    import astragym

    gym_wrap = astragym.make("gymnasium:RubiksCube-v0", scramble_moves=2, max_steps=30)
    obs, info = gym_wrap.raw_env.reset(seed=0)
    assert obs.shape == (54,)
    assert "heuristic" in info
    gym_wrap.raw_env.close()


# ---------------------------------------------------------------------------
# Cube geometry invariants. These pin the engine to the real 3x3 move group.
# Before the _cycle4 direction fix, side strips rotated opposite to the face
# turn, so the 12 "moves" were not cube turns (R U R' U' did not return to
# solved; R U had order 4 instead of 105).
# ---------------------------------------------------------------------------

def _perm(seq):
    arr = np.arange(54)
    for a in seq:
        _apply_move(arr, a)
    return arr


def _order(p):
    cur, k = p.copy(), 1
    ident = np.arange(54)
    while not np.array_equal(cur, ident):
        cur = p[cur]
        k += 1
        assert k <= 200, "order search did not terminate"
    return k


_U, _R, _RI, _UI = 0, 6, 7, 1


def test_cube_group_orders_match_real_cube():
    assert _order(_perm([_R, _U])) == 105
    assert _order(_perm([_R, _UI])) == 63
    assert _order(_perm([_R, _U, _RI, _UI])) == 6  # sexy-move commutator


def test_every_turn_has_order_four():
    for a in range(12):
        assert _order(_perm([a])) == 4


def test_cubies_partition_non_center_stickers():
    from envs.rubiks_cube_env import _CORNER_CUBIES, _EDGE_CUBIES

    stickers = [i for tri in _CORNER_CUBIES for i in tri]
    stickers += [i for pair in _EDGE_CUBIES for i in pair]
    assert len(stickers) == 48 and len(set(stickers)) == 48
    centers = {4, 13, 22, 31, 40, 49}
    assert set(stickers).isdisjoint(centers)


def test_cubies_are_closed_under_every_turn():
    from envs.rubiks_cube_env import _CORNER_CUBIES, _EDGE_CUBIES

    corners = {frozenset(t) for t in _CORNER_CUBIES}
    edges = {frozenset(p) for p in _EDGE_CUBIES}
    for a in range(12):
        f = np.empty(54, dtype=int)
        arr = np.arange(54)
        _apply_move(arr, a)
        f[arr] = np.arange(54)  # f[source] = destination
        for tri in corners:
            assert frozenset(f[s] for s in tri) in corners
        for pair in edges:
            assert frozenset(f[s] for s in pair) in edges


def test_cubie_shaping_zero_iff_solved_on_random_walks():
    from envs.rubiks_cube_env import cubie_mismatch

    rng = np.random.default_rng(0)
    for _ in range(200):
        c = solved_cube()
        n = int(rng.integers(0, 12))
        for _m in range(n):
            _apply_move(c, int(rng.integers(12)))
        solved = np.array_equal(c, solved_cube())
        assert (cubie_mismatch(c) == 0) == solved


def test_cubie_shaping_changes_at_most_eight_per_turn():
    from envs.rubiks_cube_env import cubie_mismatch

    rng = np.random.default_rng(1)
    c = solved_cube()
    for _ in range(300):
        before = cubie_mismatch(c)
        _apply_move(c, int(rng.integers(12)))
        assert abs(cubie_mismatch(c) - before) <= 8


def test_cubie_mode_solve_reward_and_terminal():
    e = RubiksCubeEnv(scramble_moves=0, max_steps=50, shaping="cubie")
    e.reset(seed=0)
    e._cube = solved_cube()
    _apply_move(e._cube, 0)
    _, reward, terminated, _, info = e.step(1)  # U then U' -> solved
    assert terminated and info["solved"] == 1
    assert info["heuristic"] == 0
    assert reward > e.solve_bonus - 1.0


def test_sticker_shaping_is_default_and_unchanged():
    e = RubiksCubeEnv(scramble_moves=0, max_steps=50)
    assert e.shaping == "sticker"
    e.reset(seed=0)
    _apply_move(e._cube, 0)
    assert e._heuristic() == int(np.sum(e._cube != solved_cube()))


def test_invalid_shaping_rejected():
    import pytest

    with pytest.raises(ValueError):
        RubiksCubeEnv(shaping="bogus")


def test_clamp_env_kwargs_keeps_valid_shaping_only():
    from backend.loop.state_machine import LoopStateMachine

    clamp = LoopStateMachine._clamp_env_kwargs
    kept = clamp({"shaping": "cubie", "scramble_moves": 9}, "RubiksCube-v0")
    # scramble_moves is recipe-owned: preserved when present; shaping kept.
    assert kept == {"shaping": "cubie", "scramble_moves": 9}
    bad = clamp({"shaping": "bogus", "max_steps": 50}, "RubiksCube-v0")
    assert "shaping" not in bad and bad["max_steps"] == 50
    assert clamp({"shaping": "bogus"}, "RubiksCube-v0") == {}


def test_depth1_lookahead_undoes_any_single_turn_scramble():
    # The inverse turn is the only move that reaches distance 0, so depth 1 must pick it.
    for shaping in ("sticker", "cubie"):
        for a in range(12):
            e = RubiksCubeEnv(scramble_moves=0, max_steps=50, shaping=shaping)
            e.reset(seed=0)
            _apply_move(e._cube, a)
            assert e.lookahead_action(1) == (a ^ 1), (shaping, a)


def test_depth2_lookahead_returns_valid_turn():
    # Depth 2 is greedy on the best 2-turn line, so it has no undo guarantee
    # (no 2-turn word equals a single turn). Only the contract is checked here.
    e = RubiksCubeEnv(scramble_moves=0, max_steps=50, shaping="cubie")
    e.reset(seed=0)
    for a in range(12):
        _apply_move(e._cube, a)
        act = e.lookahead_action(2)
        assert 0 <= act < 12


def test_lookahead_does_not_mutate_cube_and_is_deterministic():
    e = RubiksCubeEnv(scramble_moves=0, max_steps=50, shaping="cubie")
    e.reset(seed=3)
    _apply_move(e._cube, 4)
    before = e._cube.copy()
    first = e.lookahead_action(2)
    assert np.array_equal(e._cube, before)
    assert e.lookahead_action(2) == first


def test_lookahead_rejects_bad_depth():
    import pytest

    e = RubiksCubeEnv(scramble_moves=0, max_steps=50)
    with pytest.raises(ValueError):
        e.lookahead_action(3)


def test_action_names_follow_face_order():
    from envs.rubiks_cube_env import FACE_NAMES

    assert len(ACTION_NAMES) == 12
    for a, name in enumerate(ACTION_NAMES):
        assert name == FACE_NAMES[a // 2] + ("'" if a % 2 else "")


# The 3D viewer (frontend/src/components/hud/RubiksCube3D.tsx) places each sticker by a
# cubie cell and animates a turn by rotating the cubies of one layer about one axis. These
# tables mirror the viewer's, so a change to either side that breaks the animation fails here.
_VIEWER_NORMAL = {0: (0, -1, 0), 1: (0, 1, 0), 2: (0, 0, 1), 3: (0, 0, -1), 4: (-1, 0, 0), 5: (1, 0, 0)}
_VIEWER_LAYER = {
    0: lambda c: c[1] == 1, 1: lambda c: c[1] == -1,
    2: lambda c: c[2] == 1, 3: lambda c: c[2] == -1,
    4: lambda c: c[0] == -1, 5: lambda c: c[0] == 1,
}
# Clockwise-as-seen-from-outside rotation per face: (CSS axis, degrees).
_VIEWER_CW = {0: ("y", -90), 1: ("y", 90), 2: ("z", 90), 3: ("z", -90), 4: ("x", -90), 5: ("x", 90)}


def _viewer_cell(face: int, i: int) -> tuple[int, int, int]:
    r, c = divmod(i, 3)
    return {
        0: (c - 1, 1, r - 1), 1: (c - 1, -1, 1 - r), 2: (c - 1, 1 - r, 1),
        3: (1 - c, 1 - r, -1), 4: (-1, 1 - r, c - 1), 5: (1, 1 - r, 1 - c),
    }[face]


def _viewer_rotate(v, axis: str, deg: int):
    t = np.radians(deg)
    c, s = int(round(np.cos(t))), int(round(np.sin(t)))
    x, y, z = v
    if axis == "x":
        return (x, c * y - s * z, s * y + c * z)
    if axis == "y":
        return (c * x + s * z, y, -s * x + c * z)
    return (c * x - s * y, s * x + c * y, z)


def test_viewer_layer_rotation_matches_engine_for_every_move():
    slot_of = {}
    for f in range(6):
        for i in range(9):
            x, y, z = _viewer_cell(f, i)
            slot_of[((x, -y, z), _VIEWER_NORMAL[f])] = f * 9 + i
    assert len(slot_of) == 54
    for a in range(12):
        face, ccw = a // 2, a % 2
        axis, deg = _VIEWER_CW[face]
        deg = -deg if ccw else deg
        old = np.arange(54, dtype=np.int32)
        predicted = old.copy()
        for (pos, normal), s in slot_of.items():
            if _VIEWER_LAYER[face]((pos[0], -pos[1], pos[2])):
                moved = (_viewer_rotate(pos, axis, deg), _viewer_rotate(normal, axis, deg))
                predicted[slot_of[moved]] = old[s]
        engine = old.copy()
        _apply_move(engine, a)
        assert np.array_equal(predicted, engine), ACTION_NAMES[a]
