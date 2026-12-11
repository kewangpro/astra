"""Unit tests for continuous mean_reward stdout contract & Orchestrator tailing."""
from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from astrarl.train_grpo_generic import _extract_eval_score
from astratune.stdout_contract import (
    MEAN_REWARD_RE,
    extract_mean_reward,
    format_mean_reward,
)
from backend.loop.state_machine import LoopStateMachine


class TestMeanRewardStdoutContract:
    @pytest.mark.parametrize(
        ("line", "expected"),
        [
            ("Mean reward: 0.4230", 0.423),
            ("Baseline mean reward: 0.301", 0.301),
            ("Mean reward: -0.125", -0.125),
            ("Pass rate: 0.0% (0/48)  [QU mean_reward=0.423]", 0.423),
            ("Baseline: 0.0% (0/48)  [mean_reward=0.301]", 0.301),
            ("Baseline pass rate: 0.0% (0/48)  [QU mean_reward=-0.05]", -0.05),
        ],
    )
    def test_regex_matches_standalone_and_bracketed_forms(self, line: str, expected: float):
        m = MEAN_REWARD_RE.search(line)
        assert m is not None, f"expected match for {line!r}"
        assert extract_mean_reward(m) == pytest.approx(expected)

    def test_format_mean_reward_roundtrips(self):
        formatted = format_mean_reward("Mean reward", 0.4567)
        assert formatted == "Mean reward: 0.4567"
        m = MEAN_REWARD_RE.search(formatted)
        assert m is not None
        assert extract_mean_reward(m) == pytest.approx(0.4567)


class TestGenericGrpoExtractEvalScore:
    def test_scalar_passthrough(self):
        assert _extract_eval_score(0.42) == pytest.approx(0.42)
        assert _extract_eval_score(1) == pytest.approx(1.0)
        assert _extract_eval_score(True) is None
        assert _extract_eval_score(None) is None

    def test_dict_mean_reward_prints_contract_line(self, capsys):
        score = _extract_eval_score({"mean_reward": 0.423, "pass_rate": 0.0})
        assert score == pytest.approx(0.423)
        out = capsys.readouterr().out
        assert "Mean reward: 0.4230" in out

    def test_dict_baseline_mean_reward_prints_baseline_line(self, capsys):
        score = _extract_eval_score({"mean_reward": 0.301}, is_baseline=True)
        assert score == pytest.approx(0.301)
        out = capsys.readouterr().out
        assert "Baseline mean reward: 0.3010" in out

    def test_dict_falls_back_to_pass_rate(self):
        assert _extract_eval_score({"pass_rate": 0.75}) == pytest.approx(0.75)


class TestStateMachineMeanRewardTailing:
    @pytest.mark.asyncio
    async def test_tail_remote_metrics_emits_mean_reward_and_tracks_best(self):
        sandbox = MagicMock()
        sandbox.tail_new_output.return_value = (
            "Baseline: 0.0% (0/48)  [QU mean_reward=0.301]\n"
            "Step 1/80 | loss=-0.0412 | ema=0.148 | 120s\n"
            "Pass rate: 0.0% (0/48)  [QU mean_reward=0.423]\n"
            "Mean reward: 0.3980\n"
        )
        sm = LoopStateMachine(
            MagicMock(), MagicMock(), MagicMock(), MagicMock(), sandbox, MagicMock()
        )
        emitted: list[tuple] = []

        async def fake_emit(mission_id, metric_name, value, **kwargs):
            emitted.append((mission_id, metric_name, value, kwargs))

        with patch("backend.loop.state_machine.emit_metric", side_effect=fake_emit), \
             patch("backend.loop.state_machine.emit_log", new_callable=AsyncMock):
            await sm._tail_remote_metrics(
                "m-qu", task_type="grpo", pass_rate_step=1, current_iteration=0
            )

        mr_events = [(v, kw["step"]) for _, name, v, kw in emitted if name == "mean_reward"]
        assert mr_events == [
            (pytest.approx(0.301), 1),
            (pytest.approx(0.423), 2),
            (pytest.approx(0.398), 3),
        ]
        assert sm._live_mean_reward_best["m-qu"] == pytest.approx(0.423)

    def test_mean_reward_from_log_scrapes_highest(self, tmp_path, monkeypatch):
        mission_dir = tmp_path / "missions" / "m-qu-log"
        mission_dir.mkdir(parents=True)
        (mission_dir / "sandbox.log").write_text(
            "Baseline: 0.0% (0/48)  [QU mean_reward=0.301]\n"
            "Pass rate: 0.0% (0/48)  [QU mean_reward=0.423]\n"
            "Mean reward: 0.4510\n",
            encoding="utf-8",
        )
        monkeypatch.setattr("backend.loop.state_machine.settings.data_path", str(tmp_path))
        sm = LoopStateMachine(
            MagicMock(), MagicMock(), MagicMock(), MagicMock(), None, MagicMock()
        )
        assert sm._mean_reward_from_log("m-qu-log") == pytest.approx(0.451)
