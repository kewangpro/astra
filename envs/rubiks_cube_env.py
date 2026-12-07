"""RubiksCube-v0 — 3×3 cube, Discrete(12) face turns, flat sticker observation."""
from __future__ import annotations

from typing import Optional

import gymnasium as gym
import numpy as np
from gymnasium import spaces

# Face indices / solved colors: U D F B L R
U, D, F, B, L, R = 0, 1, 2, 3, 4, 5
FACE_NAMES = ("U", "D", "F", "B", "L", "R")
# Action a is face a // 2 (order U D F B L R), clockwise when a is even and
# counter-clockwise when odd, so the names follow FACE_NAMES.
ACTION_NAMES = tuple(f"{name}{suffix}" for name in FACE_NAMES for suffix in ("", "'"))


def _face_idx(face: int, i: int) -> int:
    return face * 9 + i


def _rotate_face_cw(cube: np.ndarray, face: int) -> None:
    """Rotate the 3×3 face stickers clockwise in place."""
    f = cube[face * 9 : face * 9 + 9].copy()
    # 0 1 2      6 3 0
    # 3 4 5  ->  7 4 1
    # 6 7 8      8 5 2
    cube[face * 9 : face * 9 + 9] = [
        f[6], f[3], f[0],
        f[7], f[4], f[1],
        f[8], f[5], f[2],
    ]


def _cycle4(cube: np.ndarray, a: list[int], b: list[int], c: list[int], d: list[int]) -> None:
    """Cycle four triples of sticker indices so content flows a→d→c→b→a.

    This is the direction the per-move comments in ``_apply_move`` describe
    ("X ← Y" means X receives Y's stickers). It must match the face rotation
    direction in ``_rotate_face_cw``; the opposite direction makes every move
    a non-rigid permutation, not a cube turn.
    """
    tmp = cube[a].copy()
    cube[a] = cube[b]
    cube[b] = cube[c]
    cube[c] = cube[d]
    cube[d] = tmp


def _apply_move(cube: np.ndarray, action: int) -> None:
    """Apply one of 12 face turns (even=CW, odd=CCW) to facelet array."""
    face = action // 2
    times = 1 if action % 2 == 0 else 3
    for _ in range(times):
        _rotate_face_cw(cube, face)
        if face == U:
            # U CW: F top ← R top ← B top ← L top ← F top
            _cycle4(
                cube,
                [_face_idx(F, i) for i in (0, 1, 2)],
                [_face_idx(R, i) for i in (0, 1, 2)],
                [_face_idx(B, i) for i in (0, 1, 2)],
                [_face_idx(L, i) for i in (0, 1, 2)],
            )
        elif face == D:
            # D CW: F bot ← L bot ← B bot ← R bot ← F bot
            _cycle4(
                cube,
                [_face_idx(F, i) for i in (6, 7, 8)],
                [_face_idx(L, i) for i in (6, 7, 8)],
                [_face_idx(B, i) for i in (6, 7, 8)],
                [_face_idx(R, i) for i in (6, 7, 8)],
            )
        elif face == F:
            # F CW: U bot ← L right ← D top ← R left ← U bot
            _cycle4(
                cube,
                [_face_idx(U, i) for i in (6, 7, 8)],
                [_face_idx(L, i) for i in (8, 5, 2)],
                [_face_idx(D, i) for i in (2, 1, 0)],
                [_face_idx(R, i) for i in (0, 3, 6)],
            )
        elif face == B:
            # B CW: U top ← R right ← D bot ← L left ← U top
            _cycle4(
                cube,
                [_face_idx(U, i) for i in (0, 1, 2)],
                [_face_idx(R, i) for i in (2, 5, 8)],
                [_face_idx(D, i) for i in (8, 7, 6)],
                [_face_idx(L, i) for i in (6, 3, 0)],
            )
        elif face == L:
            # L CW: U left ← B right ← D left ← F left ← U left
            _cycle4(
                cube,
                [_face_idx(U, i) for i in (0, 3, 6)],
                [_face_idx(B, i) for i in (8, 5, 2)],
                [_face_idx(D, i) for i in (0, 3, 6)],
                [_face_idx(F, i) for i in (0, 3, 6)],
            )
        elif face == R:
            # R CW: U right ← F right ← D right ← B left ← U right
            _cycle4(
                cube,
                [_face_idx(U, i) for i in (2, 5, 8)],
                [_face_idx(F, i) for i in (2, 5, 8)],
                [_face_idx(D, i) for i in (2, 5, 8)],
                [_face_idx(B, i) for i in (6, 3, 0)],
            )


def solved_cube() -> np.ndarray:
    return np.array([c for c in range(6) for _ in range(9)], dtype=np.int32)


# Cubie geometry: each corner is a triple of sticker indices, each edge a pair.
# Derived from the move group (closed under all 12 turns, partitions the 48
# non-center stickers) and pinned by tests/unit/test_rubiks_cube_env.py.
_CORNER_CUBIES: tuple[tuple[int, int, int], ...] = (
    (0, 29, 36), (2, 27, 47), (6, 18, 38), (8, 20, 45),
    (9, 24, 44), (11, 26, 51), (15, 35, 42), (17, 33, 53),
)
_EDGE_CUBIES: tuple[tuple[int, int], ...] = (
    (1, 28), (3, 37), (5, 46), (7, 19), (10, 25), (12, 43),
    (14, 52), (16, 34), (21, 41), (23, 48), (30, 50), (32, 39),
)
SHAPING_MODES = ("sticker", "cubie")


def cubie_mismatch(cube: np.ndarray) -> int:
    """Number of corners plus edges not in their solved position and orientation.

    Ranges 0..20. Zero iff the cube is solved (centers never move).
    A single turn changes this by at most 8 (4 corners and 4 edges cycle).
    """
    target = solved_cube()
    n = 0
    for tri in _CORNER_CUBIES:
        if any(cube[i] != target[i] for i in tri):
            n += 1
    for pair in _EDGE_CUBIES:
        if any(cube[i] != target[i] for i in pair):
            n += 1
    return n


class RubiksCubeEnv(gym.Env):
    """
    3×3 Rubik's Cube.

    Actions (Discrete 12): U U' D D' F F' B B' L L' R R' (2 * face + direction)
    Observation: Box(54,) sticker colors / 5.0 in [0, 1]
    Reward: step_penalty + distance_weight * (prev_h - h) + solve_bonus on solve
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        scramble_moves: int = 5,
        max_steps: int = 100,
        solve_bonus: float = 10.0,
        step_penalty: float = -0.1,
        distance_weight: float = 0.1,
        shaping: str = "sticker",
        render_mode: Optional[str] = None,
        **kwargs,
    ):
        super().__init__()
        self.scramble_moves = int(scramble_moves)
        self.max_steps = int(max_steps)
        self.solve_bonus = float(solve_bonus)
        self.step_penalty = float(step_penalty)
        self.distance_weight = float(distance_weight)
        if shaping not in SHAPING_MODES:
            raise ValueError(f"shaping must be one of {SHAPING_MODES}, got {shaping!r}")
        # "sticker": count of mismatched stickers (0..54), the original default.
        # "cubie": count of misplaced corners/edges (0..20); a smaller, more
        # structured signal that changes by at most 8 per turn.
        self.shaping = shaping
        self.render_mode = render_mode

        self.action_space = spaces.Discrete(12)
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(54,), dtype=np.float32,
        )

        self._cube = solved_cube()
        self._steps = 0
        self._moves = 0
        self._scramble_applied = 0

    def _distance(self, cube: np.ndarray) -> int:
        """Distance to solved, per ``self.shaping`` (0 iff solved in both modes)."""
        if self.shaping == "cubie":
            return cubie_mismatch(cube)
        return int(np.sum(cube != solved_cube()))

    def _heuristic(self) -> int:
        return self._distance(self._cube)

    def lookahead_action(self, depth: int = 1) -> int:
        """Greedy search over the next ``depth`` (1 or 2) turns on a copy of the cube.

        Scores each candidate line by ``_distance`` of the resulting state and
        returns the first turn of the best line. Ties go to the lowest action
        index. The live cube is never modified.

        This reads the simulator state, so it is a search, not the policy. Use
        it only where the metric is meant to measure search (see the recipe's
        ``eval_lookahead`` key).
        """
        if depth not in (1, 2):
            raise ValueError(f"lookahead depth must be 1 or 2, got {depth}")
        best_action, best_score = 0, None
        for a in range(12):
            c = self._cube.copy()
            _apply_move(c, a)
            if depth == 1:
                score = self._distance(c)
            else:
                score = min(self._two_ply(c, b) for b in range(12))
            if best_score is None or score < best_score:
                best_action, best_score = a, score
        return best_action

    def _two_ply(self, cube: np.ndarray, b: int) -> int:
        c = cube.copy()
        _apply_move(c, b)
        return self._distance(c)

    def _is_solved(self) -> bool:
        # Sticker count, as the plan specifies for the solved check. It is zero
        # exactly when the cube is solved, the same as cubie_mismatch.
        return int(np.sum(self._cube != solved_cube())) == 0

    def _get_obs(self) -> np.ndarray:
        return (self._cube.astype(np.float32) / 5.0).clip(0.0, 1.0)

    def _info(self, solved: bool) -> dict:
        return {
            "solved": int(solved),
            "solve_rate": 1.0 if solved else 0.0,
            "heuristic": self._heuristic(),
            "moves": self._moves,
            "scramble_moves": self._scramble_applied,
            "steps": self._steps,
        }

    def reset(self, *, seed: Optional[int] = None, options=None):
        super().reset(seed=seed)
        options = options or {}
        n = int(options.get("scramble_moves", self.scramble_moves))
        self._cube = solved_cube()
        self._steps = 0
        self._moves = 0
        self._scramble_applied = n
        prev = -1
        for _ in range(n):
            while True:
                a = int(self.np_random.integers(12))
                # Skip immediate inverse of the previous move.
                if prev >= 0 and a == (prev ^ 1):
                    continue
                break
            _apply_move(self._cube, a)
            prev = a
        return self._get_obs(), self._info(self._is_solved())

    def step(self, action: int):
        action = int(action)
        prev_h = self._heuristic()
        _apply_move(self._cube, action)
        self._steps += 1
        self._moves += 1
        h = self._heuristic()
        solved = h == 0
        reward = self.step_penalty + self.distance_weight * float(prev_h - h)
        if solved:
            reward += self.solve_bonus
        terminated = solved
        truncated = (not solved) and self._steps >= self.max_steps
        return self._get_obs(), float(reward), terminated, truncated, self._info(solved)

    def get_viewer_faces(self) -> list[list[int]]:
        """Six faces × 9 stickers (U D F B L R) for the play UI."""
        return [self._cube[f * 9 : f * 9 + 9].tolist() for f in range(6)]

    def get_viewer_grid(self) -> list[int]:
        """Flat 54 sticker colors for generic play frame consumers."""
        return self._cube.tolist()


def register():
    if "RubiksCube-v0" not in gym.envs.registry:
        gym.register(
            id="RubiksCube-v0",
            entry_point="envs.rubiks_cube_env:RubiksCubeEnv",
            kwargs={"scramble_moves": 5, "max_steps": 100},
        )
