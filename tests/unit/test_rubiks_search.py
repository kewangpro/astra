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
