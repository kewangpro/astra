"""Stage-2 search for RubiksCube-v0: an autodidactic value net plus beam search.

Autodidactic iteration (ADI) in its simplest form: scramble the solved cube
backward, label each state with its scramble depth, and fit a value net to
predict that depth. At solve time, beam search expands every turn of each beam
state and keeps the children with the smallest predicted depth.

Like the lookahead in RubiksCubeEnv, beam search reads the simulator state, so
its solve rate measures search plus the learned value, not the policy alone.
"""
from __future__ import annotations

import numpy as np

from envs.rubiks_cube_env import _apply_move, solved_cube

N_STICKERS = 54
N_COLORS = 6


def encode(cubes: np.ndarray) -> np.ndarray:
    """One-hot encode (N, 54) sticker-color arrays to (N, 324) float32."""
    cubes = np.asarray(cubes, dtype=np.int64).reshape(-1, N_STICKERS)
    out = np.zeros((cubes.shape[0], N_STICKERS, N_COLORS), dtype=np.float32)
    rows = np.arange(cubes.shape[0])[:, None]
    out[rows, np.arange(N_STICKERS)[None, :], cubes] = 1.0
    return out.reshape(cubes.shape[0], N_STICKERS * N_COLORS)


def backward_scramble_dataset(
    n_samples: int, max_depth: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Random walks from the solved cube, labeled by walk length (0..max_depth).

    Each walk avoids immediately undoing the previous turn, as the env scramble
    does. The label is the number of turns applied, an upper bound on the true
    distance, which is what ADI-style value learning uses.
    """
    depths = rng.integers(0, max_depth + 1, size=n_samples)
    cubes = np.empty((n_samples, N_STICKERS), dtype=np.int32)
    base = solved_cube()
    for i, d in enumerate(depths):
        c = base.copy()
        prev = -1
        for _ in range(int(d)):
            a = int(rng.integers(12))
            while prev >= 0 and a == (prev ^ 1):
                a = int(rng.integers(12))
            _apply_move(c, a)
            prev = a
        cubes[i] = c
    return cubes, depths.astype(np.float32)


def make_value_net():
    import torch.nn as nn

    return nn.Sequential(
        nn.Linear(N_STICKERS * N_COLORS, 512),
        nn.ReLU(),
        nn.Linear(512, 256),
        nn.ReLU(),
        nn.Linear(256, 1),
    )


def train_value_net(
    max_depth: int = 12,
    n_samples: int = 200_000,
    epochs: int = 8,
    batch_size: int = 512,
    lr: float = 1e-3,
    seed: int = 0,
    log=None,
):
    """Train the depth-regression value net on backward scrambles. Returns the model."""
    import torch

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    cubes, depths = backward_scramble_dataset(n_samples, max_depth, rng)
    x = torch.from_numpy(encode(cubes))
    y = torch.from_numpy(depths).unsqueeze(1)
    model = make_value_net()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = torch.nn.MSELoss()
    n = x.shape[0]
    for ep in range(epochs):
        perm = torch.randperm(n)
        total = 0.0
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            opt.zero_grad()
            loss = loss_fn(model(x[idx]), y[idx])
            loss.backward()
            opt.step()
            total += float(loss.detach()) * idx.numel()
        if log is not None:
            log(f"value net epoch {ep + 1}/{epochs} mse={total / n:.3f}")
    model.eval()
    return model


def value_fn_from_model(model):
    """Batch scorer: (N, 54) cubes -> (N,) predicted depths."""
    import torch

    def score(cubes: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return model(torch.from_numpy(encode(cubes))).squeeze(1).numpy()

    return score


def beam_solve(
    cube: np.ndarray,
    value_fn,
    beam_width: int = 256,
    max_steps: int = 12,
) -> tuple[bool, list[int]]:
    """Beam search from ``cube`` toward solved. Returns (solved, turns)."""
    if np.array_equal(cube, solved_cube()):
        return True, []
    solved = solved_cube()
    beam = [(cube.copy(), [])]
    for _ in range(max_steps):
        children: list[tuple[np.ndarray, list[int]]] = []
        seen: set[bytes] = set()
        for state, path in beam:
            for a in range(12):
                c = state.copy()
                _apply_move(c, a)
                key = c.tobytes()
                if key in seen:
                    continue
                seen.add(key)
                if np.array_equal(c, solved):
                    return True, path + [a]
                children.append((c, path + [a]))
        if not children:
            break
        scores = value_fn(np.stack([c for c, _ in children]))
        keep = np.argsort(scores, kind="stable")[:beam_width]
        beam = [children[i] for i in keep]
    return False, []


def beam_solve_rate(
    model,
    scramble_moves: int,
    episodes: int = 100,
    beam_width: int = 256,
    max_steps: int = 12,
    seed_offset: int = 30_000,
) -> float:
    """Fraction of random ``scramble_moves``-turn scrambles beam search solves."""
    from envs.rubiks_cube_env import RubiksCubeEnv

    value_fn = value_fn_from_model(model)
    solved_count = 0
    for s in range(episodes):
        env = RubiksCubeEnv(scramble_moves=scramble_moves, max_steps=scramble_moves)
        env.reset(seed=seed_offset + s)
        ok, _ = beam_solve(env._cube, value_fn, beam_width=beam_width, max_steps=max_steps)
        solved_count += int(ok)
    return solved_count / episodes


class BeamPlayer:
    """Play adapter for the play endpoint: one turn per call, from a beam solve.

    The first call of each episode runs beam search from the live cube and
    caches the solution path; later calls pop its turns. ``reset()`` clears the
    cache at the start of an episode.
    """

    def __init__(self, value_fn, beam_width: int = 256, max_steps: int = 12):
        self.value_fn = value_fn
        self.beam_width = int(beam_width)
        self.max_steps = int(max_steps)
        self.path: list[int] | None = None

    @classmethod
    def from_net(cls, net, beam_width: int = 256, max_steps: int = 12) -> "BeamPlayer":
        return cls(value_fn_from_model(net), beam_width=beam_width, max_steps=max_steps)

    def reset(self) -> None:
        self.path = None

    def move_scores(self, cube: np.ndarray) -> np.ndarray:
        """Predicted moves-to-solve after each of the 12 turns (0 when a turn solves it)."""
        solved = solved_cube()
        children = []
        for a in range(12):
            c = cube.copy()
            _apply_move(c, a)
            children.append(c)
        depths = np.asarray(self.value_fn(np.stack(children)), dtype=np.float64)
        for a, c in enumerate(children):
            if np.array_equal(c, solved):
                depths[a] = 0.0
        return depths

    def next_action(self, cube: np.ndarray) -> int:
        if self.path is None:
            _ok, path = beam_solve(
                cube, self.value_fn, beam_width=self.beam_width, max_steps=self.max_steps,
            )
            self.path = list(path)
        return self.path.pop(0) if self.path else 0
