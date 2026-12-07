"""Performance-gated curriculum phases (advance_when) in _inject_curriculum.

The injected callback is extracted from the generated script and run against
scripted episode results, so the gate logic is exercised without SB3 or Gym.
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests" / "unit"))

from backend.agent.code_generator import CodeGenerator  # noqa: E402
from test_code_generator import _make_injectable_script  # noqa: E402


class _StubBaseCallback:
    def __init__(self, verbose: int = 0) -> None:
        self.n_calls = 0
        self.locals: dict = {}


def _callback_class(phases: list, metric: str = "solve_rate"):
    code = CodeGenerator._inject_curriculum(
        _make_injectable_script(), phases, "RubiksCube-v0", {}, metric,
    )
    tree = ast.parse(code)
    cls_node = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "CustomCallback"
    )
    module = ast.Module(body=[cls_node], type_ignores=[])
    ns: dict = {"BaseCallback": _StubBaseCallback, "np": None, "os": __import__("os")}
    exec(compile(module, "<injected>", "exec"), ns)
    return code, ns["CustomCallback"]


def _feed(cb, outcomes: list[float]) -> list[bool]:
    """Run one _on_step per episode outcome; return each call's return value."""
    returns = []
    for value in outcomes:
        cb.locals = {"infos": [{"solve_rate": value}], "dones": [True]}
        returns.append(cb._on_step())
    return returns


def _gated_phases(threshold: float = 0.6, window: int = 4) -> list:
    return [
        {"scramble_moves": 3, "timesteps": 1000, "advance_when": {"solve_rate": threshold},
         "gate_window": window},
        {"scramble_moves": 5, "timesteps": 1000},
    ]


def test_injected_loop_passes_gate_fields_per_phase():
    code = CodeGenerator._inject_curriculum(
        _make_injectable_script(), _gated_phases(), "RubiksCube-v0", {}, "solve_rate",
    )
    ast.parse(code)  # generated script is valid Python
    assert '_ph.get("advance_when", {}).get("solve_rate")' in code
    assert 'int(_ph.get("gate_window", 50))' in code
    assert "gate_hit=%s" in code


def test_gate_stops_phase_once_window_mean_reaches_threshold():
    _, cls = _callback_class(_gated_phases(threshold=0.6, window=4))
    cb = cls()
    cb._phase_gate, cb._phase_gate_window = 0.6, 4
    cb._phase_results = []
    # Below the gate: three of four wins is 0.75 only after the fourth result.
    returns = _feed(cb, [0.0, 0.0, 1.0, 1.0])
    # Window [0,0,1,1] = 0.5 < 0.6: still training on every call.
    assert returns == [True, True, True, True]
    assert cb._phase_gate_hit is False
    # Two more wins: window [1,1,1,1] = 1.0 >= 0.6 -> stop.
    more = _feed(cb, [1.0, 1.0])
    assert more[-1] is False
    assert cb._phase_gate_hit is True


def test_gate_does_not_fire_before_a_full_window():
    _, cls = _callback_class(_gated_phases(threshold=0.6, window=4))
    cb = cls()
    cb._phase_gate, cb._phase_gate_window = 0.6, 4
    cb._phase_results = []
    assert _feed(cb, [1.0, 1.0, 1.0]) == [True, True, True]
    assert cb._phase_gate_hit is False


def test_no_gate_means_timestep_only_behaviour_is_unchanged():
    _, cls = _callback_class(_gated_phases())
    cb = cls()
    cb._phase_gate = None
    cb._phase_results = []
    assert _feed(cb, [1.0] * 20) == [True] * 20
    assert cb._phase_gate_hit is False


def test_gate_memory_is_bounded_to_the_window():
    _, cls = _callback_class(_gated_phases(threshold=2.0, window=5))
    cb = cls()
    cb._phase_gate, cb._phase_gate_window = 2.0, 5  # unreachable gate
    cb._phase_results = []
    _feed(cb, [0.0] * 50)
    assert len(cb._phase_results) == 5


def test_gate_ignores_non_terminal_steps():
    _, cls = _callback_class(_gated_phases(threshold=0.6, window=2))
    cb = cls()
    cb._phase_gate, cb._phase_gate_window = 0.6, 2
    cb._phase_results = []
    # solve_rate is 1.0 on every step of a solved episode, but only terminal
    # steps (dones=True) count as a result.
    for _ in range(5):
        cb.locals = {"infos": [{"solve_rate": 1.0}], "dones": [False]}
        assert cb._on_step() is True
    assert cb._phase_results == []


def test_phases_without_gate_still_get_timestep_loop():
    code = CodeGenerator._inject_curriculum(
        _make_injectable_script(),
        [{"scramble_moves": 1, "timesteps": 100}, {"scramble_moves": 3, "timesteps": 100}],
        "RubiksCube-v0", {}, "solve_rate",
    )
    ast.parse(code)
    assert 'model.learn(total_timesteps=_ph["timesteps"]' in code
