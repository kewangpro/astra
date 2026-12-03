"""Unit tests for LoopStateMachine._run_bare_eval — the post-training
authoritative pass_rate check for dpo/grpo missions (analogous to
_run_goal_metric_eval for RL missions, which can't be used here since
adapters are .safetensors, not a Gym-rollout-compatible SB3/actor_critic
checkpoint)."""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from backend.loop.state_machine import LoopStateMachine


def _bare_state_machine() -> LoopStateMachine:
    sm = LoopStateMachine.__new__(LoopStateMachine)
    return sm


def _plan(**overrides) -> dict:
    base = {"task_type": "grpo", "hyperparameters": {}}
    base.update(overrides)
    return base


def _ssh_run(best_tag: str, eval_stdout: str):
    """subprocess.run stand-in that ignores the pre-eval scp push.

    ``_run_bare_eval`` scp's Ensemble finetune scripts before the adapter
    probe whenever the product pack is on disk. A fixed side_effect list
    then answers the probe with the eval transcript.
    """

    def run(argv, **kwargs):
        cmd = argv[-1] if argv else ""
        if argv and argv[0] == "scp":
            return MagicMock(stdout="", stderr="", returncode=0)
        if isinstance(cmd, str) and cmd.startswith("test -f"):
            return MagicMock(stdout=best_tag, stderr="", returncode=0)
        return MagicMock(stdout=eval_stdout, stderr="", returncode=0)

    return run


def _bare_eval_ssh(mock_run) -> str:
    for call in reversed(mock_run.call_args_list):
        argv = call.args[0]
        if argv and argv[0] == "ssh" and "bare_eval.py" in argv[-1]:
            return argv[-1]
    raise AssertionError("no bare_eval ssh command")


class TestRunBareEval:
    def test_returns_none_when_sandbox_host_not_configured(self):
        sm = _bare_state_machine()
        with patch("backend.loop.state_machine.settings.sandbox_host", ""):
            result = sm._run_bare_eval("mission-abc12345", _plan(), 5)
        assert result is None

    def test_parses_pass_rate_from_ssh_output(self):
        sm = _bare_state_machine()
        with patch("backend.loop.state_machine.settings.sandbox_host", "mac-mini.local"), \
             patch("backend.loop.state_machine.subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(
                stdout="Pass rate: 82.5% (55/66)  [11.3 min]\n", stderr="",
            )
            result = sm._run_bare_eval("mission-abc12345", _plan(), 5)

        assert result == pytest.approx(0.825)

    def test_parses_model_routed_metric_from_split_report(self):
        """bare_eval.py switches to a static/dynamic-MCP split report whenever the
        case pool has MCP cases (true for every real dpo/grpo/distill mission) —
        it then prints "Static-skill routing:", never "Pass rate:", so this must
        not silently fall through to "no parseable pass rate" (real incident:
        mission 551839b7's bare_eval ran its full ~19 min and produced a genuine
        result that _run_bare_eval failed to parse both times it ran).

        The goal metric is the MODEL-ROUTED line as of 2026-09-08 — the cases the
        pipeline actually asks the model to route. It replaced blended, whose
        78-case denominator included 17 cases resolved before the LLM plus the 7
        MCP cases: 22% of the metric was work the product never asks for."""
        sm = _bare_state_machine()
        stdout = (
            "Model:    mlx-community/gemma-3-12b-it-4bit\n"
            "Model-routed:         48/54 (88.9%)  ← QUOTE THIS\n"
            "Pre-LLM shortcut:     10/17 (58.8%)\n"
            "Static-skill routing: 10/11 (90.9%)\n"
            "Dynamic MCP routing:  0/7 (0.0%)\n"
            "Blended (all cases):  68/78 (87.2%)  ← historical, not the selector\n"
        )
        with patch("backend.loop.state_machine.settings.sandbox_host", "mac-mini.local"), \
             patch("backend.loop.state_machine.subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(stdout=stdout, stderr="")
            result = sm._run_bare_eval("mission-abc12345", _plan(task_type="distill"), 2)

        assert result == pytest.approx(0.889)          # model-routed, NOT blended
        split = sm._bare_eval_split["mission-abc12345"]
        assert split.static == pytest.approx(0.909)
        assert split.mcp == pytest.approx(0.0)
        assert split.prellm == pytest.approx(0.588)
        assert split.blended == pytest.approx(0.872)   # kept as a diagnostic only
        assert split.blended_total == 54               # the goal's denominator

    def test_split_report_without_blended_line_returns_none(self):
        """A split report missing its blended line means bare_eval.py's output
        shape changed. Falling back to the static line would silently reinstate
        the static-scale selector this change removed — and comparing a static
        number against a blended-scale target_metric is the same population
        mismatch that doom-looped mission b790c69d. Fail loudly instead."""
        sm = _bare_state_machine()
        stdout = (
            "Static-skill routing: 61/71 (85.9%)\n"
            "Dynamic MCP routing:  0/7 (0.0%)\n"
        )
        with patch("backend.loop.state_machine.settings.sandbox_host", "mac-mini.local"), \
             patch("backend.loop.state_machine.subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(stdout=stdout, stderr="")
            result = sm._run_bare_eval("mission-abc12345", _plan(), 5)

        assert result is None

    def test_model_routed_selector_ignores_the_prellm_stratum(self):
        """grpo_v9_min/best scored 46/54 model-routed — worst of four configs —
        while scoring 15/17 on the pre-LLM cases, best of four. It optimised into
        the stratum production never asks it about, because the metric it was
        selected on included those cases. The goal must read 46/54, not a number
        the pre-LLM stratum inflates."""
        sm = _bare_state_machine()
        stdout = (
            "Model-routed:         46/54 (85.2%)\n"
            "Pre-LLM shortcut:     15/17 (88.2%)\n"
            "Static-skill routing: 58/71 (81.7%)\n"
            "Dynamic MCP routing:  3/7 (42.9%)\n"
            "Blended (all cases):  61/78 (78.2%)\n"
        )
        with patch("backend.loop.state_machine.settings.sandbox_host", "mac-mini.local"), \
             patch("backend.loop.state_machine.subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(stdout=stdout, stderr="")
            result = sm._run_bare_eval("mission-abc12345", _plan(task_type="distill"), 2)

        assert result == pytest.approx(0.852)          # 46/54, the goal
        split = sm._bare_eval_split["mission-abc12345"]
        assert split.prellm == pytest.approx(0.882)    # 15/17 — recorded, never read
        assert split.static == pytest.approx(0.817)
        assert split.mcp == pytest.approx(0.429)

    def test_parses_plain_pass_rate_when_report_is_not_split(self):
        """A non-split bare_eval run (e.g. --ids scoped to pure static cases) has
        no "Static-skill routing:" line at all — must still parse the plain
        "Pass rate:" line rather than treating its absence as a hard requirement.
        That number is the whole pool the run was asked about, so it is the goal
        on its own terms and leaves both diagnostics unset."""
        sm = _bare_state_machine()
        with patch("backend.loop.state_machine.settings.sandbox_host", "mac-mini.local"), \
             patch("backend.loop.state_machine.subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(
                stdout="Pass rate: 100.0% (3/3)  [2.1 min]\nAll routing cases pass ✓\n", stderr="",
            )
            result = sm._run_bare_eval("mission-abc12345", _plan(), 5)

        assert result == pytest.approx(1.0)

    def test_ssh_command_uses_finetune_dir_and_astra_adapter_path(self):
        sm = _bare_state_machine()
        with patch("backend.loop.state_machine.settings.sandbox_host", "mac-mini.local"), \
             patch("backend.loop.state_machine.subprocess.run") as mock_run:
            # scp push, then best/ probe, then bare_eval. _ssh_run keeps those apart.
            mock_run.side_effect = _ssh_run("yes\n", "Pass rate: 80.0% (16/20)\n")
            sm._run_bare_eval("mission-abc12345", _plan(), 5)

        call_args = next(
            c.args[0] for c in mock_run.call_args_list
            if c.args[0][0] == "ssh" and "bare_eval.py" in c.args[0][2]
        )
        assert call_args[0] == "ssh"
        assert call_args[1] == "mac-mini.local"
        cmd = call_args[2]
        assert "cd /Users/kewang/finetune" in cmd
        assert "bare_eval.py" in cmd
        # Iteration-scoped (see finetune_checkpoint_dir()'s docstring) — a real
        # incident showed a mission-level-only path let every iteration's
        # --save-dir write clobber whatever the previous iteration had left
        # there, so bare_eval could silently score the wrong iteration.
        assert "--adapter adapters/astra_mission-_iter5/best" in cmd
        assert "--prompt-template backend/prompts/conductor_min.md" in cmd

    def test_returns_none_when_no_pass_rate_line_found(self):
        sm = _bare_state_machine()
        with patch("backend.loop.state_machine.settings.sandbox_host", "mac-mini.local"), \
             patch("backend.loop.state_machine.subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(stdout="Traceback...\nSomeError\n", stderr="")
            result = sm._run_bare_eval("mission-abc12345", _plan(), 5)
        assert result is None

    def test_returns_none_on_subprocess_exception(self):
        sm = _bare_state_machine()
        with patch("backend.loop.state_machine.settings.sandbox_host", "mac-mini.local"), \
             patch("backend.loop.state_machine.subprocess.run", side_effect=RuntimeError("ssh timeout")):
            result = sm._run_bare_eval("mission-abc12345", _plan(), 5)
        assert result is None

    def test_uses_dpo_recipe_finetune_dir_for_dpo_task_type(self):
        sm = _bare_state_machine()
        with patch("backend.loop.state_machine.settings.sandbox_host", "mac-mini.local"), \
             patch("backend.loop.state_machine.subprocess.run") as mock_run:
            mock_run.side_effect = _ssh_run("yes\n", "Pass rate: 70.0% (14/20)\n")
            sm._run_bare_eval("mission-xyz98765", _plan(task_type="dpo"), 12)

        cmd = _bare_eval_ssh(mock_run)
        assert "cd /Users/kewang/finetune" in cmd
        assert "--adapter adapters/astra_mission-_iter12/best" in cmd

    def test_falls_back_to_bare_dir_when_best_checkpoint_missing(self):
        """dpo_train.py only writes <save-dir>/best/ when it tracks a
        best-during-training checkpoint that beats the final epoch's own
        output; when the final epoch is itself the best, no best/ subdir is
        written at all (confirmed ~50% of runs via filesystem audit). Real
        incident: hardcoding /best unconditionally crashed dpo_train.py
        instantly with FileNotFoundError the first time a best/-less
        iteration became the mission's new best — silently looping the
        mission for ~7h/558 iterations with no checkpoint ever produced."""
        sm = _bare_state_machine()
        with patch("backend.loop.state_machine.settings.sandbox_host", "mac-mini.local"), \
             patch("backend.loop.state_machine.subprocess.run") as mock_run:
            mock_run.side_effect = _ssh_run("no\n", "Pass rate: 83.3% (55/66)\n")
            result = sm._run_bare_eval("mission-abc12345", _plan(task_type="dpo"), 134)

        assert result == pytest.approx(0.833)
        cmd = _bare_eval_ssh(mock_run)
        assert "--adapter adapters/astra_mission-_iter134" in cmd
        assert "--adapter adapters/astra_mission-_iter134/best" not in cmd


class TestDistillHeldOutMetric:
    """LoopStateMachine._distill_held_out_metric — distill's goal metric comes
    from the training log's held-out "Best pass rate during training:" line, NOT
    a full-set bare_eval.py run (which leaks training cases and reports a
    different number than the floor's held-out "Baseline:" line — that mismatch
    doom-looped mission b790c69d for ~9h)."""

    def _sm_with_log(self, tmp_path, contents):
        sm = _bare_state_machine()
        log = tmp_path / "sandbox.log"
        log.write_text(contents)
        sm._sandbox = MagicMock()
        sm._sandbox.get_log_path.return_value = str(log)
        return sm

    def test_parses_best_blended_pass_rate_during_training(self, tmp_path):
        """The goal metric is the BLENDED rate of the checkpoint written to
        best/ — captured by distill_train.py at the moment of selection, so it
        describes the weights astra chains forward. The headline "Pass rate:"
        and "Best static pass rate" lines are the static (selection) scale and
        must not be mistaken for it."""
        sm = self._sm_with_log(tmp_path,
            "Baseline: 90.9% (10/11)\n"
            "  static skills: 10/11 (90.9%)\n"
            "  dynamic MCP:   0/7 (0.0%)\n"
            "  blended:       11/12 (91.7%)\n"
            "Pass rate: 100.0% (11/11)\n"
            "  blended:       12/18 (66.7%)\n"
            "Best static pass rate during training: 100.0%\n"
            "Best blended pass rate during training: 91.7% (11/12)\n"
        )
        assert sm._distill_held_out_metric("m-123") == pytest.approx(0.917)

    def test_falls_back_to_blended_under_last_pass_rate_anchor(self, tmp_path):
        """Crashed before the summary line — use the final eval's blended
        breakdown. Degraded, not equivalent: it describes the final adapter
        rather than best/. Must take the blended line under the LAST anchor,
        not the file's first."""
        sm = self._sm_with_log(tmp_path,
            "Baseline: 87.5% (7/8)\n"
            "  blended:       10/15 (66.7%)\n"
            "Pass rate: 75.0% (6/8)\n"
            "  blended:       11/15 (73.3%)\n"
        )
        assert sm._distill_held_out_metric("m-123") == pytest.approx(0.733)

    def test_never_falls_back_to_static_headline(self, tmp_path):
        """A log with anchors but no blended breakdown at all must return None.
        Returning the "Pass rate:" headline would feed a static number to a
        blended-scale target and ceiling — the exact population mismatch that
        doom-looped b790c69d, re-entering through the fallback path."""
        sm = self._sm_with_log(tmp_path,
            "Baseline: 87.5% (7/8)\nPass rate: 75.0% (6/8)\n"
        )
        assert sm._distill_held_out_metric("m-123") is None

    def test_returns_none_when_log_missing(self, tmp_path):
        sm = _bare_state_machine()
        sm._sandbox = MagicMock()
        sm._sandbox.get_log_path.return_value = str(tmp_path / "nope.log")
        assert sm._distill_held_out_metric("m-123") is None

    def test_returns_none_when_no_pass_rate_at_all(self, tmp_path):
        sm = self._sm_with_log(tmp_path, "Loading model...\nTraceback\n")
        assert sm._distill_held_out_metric("m-123") is None


class TestResolveAdapterOrBare:
    """LoopStateMachine._resolve_adapter_or_bare — the existence-checked
    resolution used by both _run_bare_eval and the dpo/grpo warm-start
    chaining decision. See finetune_checkpoint_dir_relative()'s docstring for
    why an unconditional /best append is unsafe."""

    def test_appends_best_when_it_exists_remotely(self):
        sm = _bare_state_machine()
        with patch("backend.loop.state_machine.settings.sandbox_host", "mac-mini.local"), \
             patch("backend.loop.state_machine.subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(stdout="yes\n", stderr="")
            result = sm._resolve_adapter_or_bare("/Users/kewang/finetune", "adapters/astra_abc12345_iter7")
        assert result == "adapters/astra_abc12345_iter7/best"

    def test_falls_back_to_bare_dir_when_best_missing_remotely(self):
        sm = _bare_state_machine()
        with patch("backend.loop.state_machine.settings.sandbox_host", "mac-mini.local"), \
             patch("backend.loop.state_machine.subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(stdout="no\n", stderr="")
            result = sm._resolve_adapter_or_bare("/Users/kewang/finetune", "adapters/astra_abc12345_iter7")
        assert result == "adapters/astra_abc12345_iter7"

    def test_falls_back_to_bare_dir_on_ssh_exception(self):
        sm = _bare_state_machine()
        with patch("backend.loop.state_machine.settings.sandbox_host", "mac-mini.local"), \
             patch("backend.loop.state_machine.subprocess.run", side_effect=RuntimeError("ssh timeout")):
            result = sm._resolve_adapter_or_bare("/Users/kewang/finetune", "adapters/astra_abc12345_iter7")
        assert result == "adapters/astra_abc12345_iter7"

    def test_falls_back_to_bare_dir_when_sandbox_host_not_configured(self):
        sm = _bare_state_machine()
        with patch("backend.loop.state_machine.settings.sandbox_host", ""):
            result = sm._resolve_adapter_or_bare("/Users/kewang/finetune", "adapters/astra_abc12345_iter7")
        assert result == "adapters/astra_abc12345_iter7"

    def test_checks_for_adapters_safetensors_specifically_not_just_the_dir(self):
        """A best/ dir could theoretically exist without weights written into
        it yet (partial write, race). Check for the actual weights file dpo_
        train.py's own loader requires, matching bare_eval's own error
        message ('is missing adapters.safetensors and/or adapter_config.json')."""
        sm = _bare_state_machine()
        with patch("backend.loop.state_machine.settings.sandbox_host", "mac-mini.local"), \
             patch("backend.loop.state_machine.subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(stdout="yes\n", stderr="")
            sm._resolve_adapter_or_bare("/Users/kewang/finetune", "adapters/astra_abc12345_iter7")
        cmd = mock_run.call_args.args[0][2]
        assert "adapters/astra_abc12345_iter7/best/adapters.safetensors" in cmd


class TestWarmStartBareEval:
    """distill's floor baseline is the warm-start's own bare_eval — same tool,
    same 78 cases as the goal metric. Measured once per mission and cached.
    Before 2026-09-06 it came from the training log's "Baseline:" line, which is
    the ~12-case held-out slice; flooring a 78-case goal against that compares
    across populations, which is the bug class the blended change closed."""

    def _sm(self):
        sm = _bare_state_machine()
        sm._warm_start_score = {}
        return sm

    @staticmethod
    def _pin_warm_recipe(monkeypatch):
        """Pin a WARM-START recipe rather than inheriting whichever recipe
        _ENV_RECIPE["distill"] currently points at. distill is
        recipe-authoritative, so plan hyperparameters cannot carry this — the
        recipe mapping is the only lever. The active default is a cold start as
        of 2026-09-06 and has no adapter to score, which would make these tests
        track the default rather than the behaviour they name."""
        from backend.agent import code_generator as _cg
        monkeypatch.setitem(_cg._ENV_RECIPE, "distill", "ensemble_distill_prerl_v1.yaml")

    @staticmethod
    def _warm_plan():
        return _plan(task_type="distill")

    def test_scores_the_recipe_warm_start_not_the_iteration_checkpoint(self, monkeypatch):
        self._pin_warm_recipe(monkeypatch)
        sm = self._sm()
        stdout = (
            "Model-routed:         48/54 (88.9%)\n"
            "Static-skill routing: 59/71 (83.1%)\n"
            "Dynamic MCP routing:  3/7 (42.9%)\n"
            "Blended (all cases):  62/78 (79.5%)\n"
        )
        with patch("backend.loop.state_machine.settings.sandbox_host", "mac-mini.local"), \
             patch("backend.loop.state_machine.subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(stdout=stdout, stderr="")
            score = sm._warm_start_bare_eval("mission-abc12345", self._warm_plan())

        assert score == pytest.approx(0.889)
        cmd = mock_run.call_args_list[-1].args[0][2]
        # The recipe's warm-start, NOT adapters/astra_<mission>_iterN/best.
        assert "--adapter adapters/retrain_v53_min/0000400_adapters.safetensors" in cmd
        assert "astra_mission-" not in cmd

    def test_measured_once_per_mission_and_cached(self, monkeypatch):
        self._pin_warm_recipe(monkeypatch)
        """~15-25 min per call. A re-plan or resume must not pay it again, and
        the warm-start cannot change mid-mission — it is recipe-locked."""
        sm = self._sm()
        stdout = "Model-routed:         48/54 (88.9%)\n"
        with patch("backend.loop.state_machine.settings.sandbox_host", "mac-mini.local"), \
             patch("backend.loop.state_machine.subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(stdout=stdout, stderr="")
            first = sm._warm_start_bare_eval("m-1", self._warm_plan())
            calls_after_first = mock_run.call_count
            second = sm._warm_start_bare_eval("m-1", self._warm_plan())

        assert first == second == pytest.approx(0.889)
        assert mock_run.call_count == calls_after_first   # no second ssh

    def test_failure_caches_none_so_the_floor_is_disabled_not_wrong(self, monkeypatch):
        self._pin_warm_recipe(monkeypatch)
        """No floor beats a floor against the wrong population."""
        sm = self._sm()
        with patch("backend.loop.state_machine.settings.sandbox_host", "mac-mini.local"), \
             patch("backend.loop.state_machine.subprocess.run",
                   side_effect=RuntimeError("ssh died")):
            assert sm._warm_start_bare_eval("m-1", self._warm_plan()) is None
        assert sm._warm_start_score["m-1"] is None


def test_bare_eval_adapter_override_replaces_the_iteration_path():
    sm = _bare_state_machine()
    with patch("backend.loop.state_machine.settings.sandbox_host", "mac-mini.local"), \
         patch("backend.loop.state_machine.subprocess.run") as mock_run:
        mock_run.return_value = MagicMock(
            stdout="Blended (all cases):  62/78 (79.5%)\n", stderr="")
        sm._run_bare_eval("mission-abc12345", _plan(task_type="distill"), 3,
                          adapter_override="adapters/some_warm_start")

    cmd = mock_run.call_args_list[-1].args[0][2]
    assert "--adapter adapters/some_warm_start" in cmd
    assert "_iter3" not in cmd


class TestPromptVariantMetric:
    """A prompt mission's goal metric comes from its OWN log — the run IS the
    eval. _run_bare_eval would score the production adapter path instead of the
    variant the mission produced."""

    def _sm_with_log(self, tmp_path, contents):
        sm = _bare_state_machine()
        log = tmp_path / "sandbox.log"
        log.write_text(contents)
        sm._sandbox = MagicMock()
        sm._sandbox.get_log_path.return_value = str(log)
        return sm

    def test_reads_model_routed_from_the_missions_own_log(self, tmp_path):
        sm = self._sm_with_log(tmp_path,
            "Model-routed:         50/54 (92.6%)\n"
            "Pre-LLM shortcut:     10/17 (58.8%)\n"
            "Static-skill routing: 60/71 (84.5%)\n"
            "Dynamic MCP routing:  3/7 (42.9%)\n"
            "Blended (all cases):  63/78 (80.8%)\n"
        )
        assert sm._prompt_variant_metric("m-1") == pytest.approx(0.926)
        split = sm._bare_eval_split["m-1"]
        assert split.prellm == pytest.approx(0.588)
        assert split.static == pytest.approx(0.845)

    def test_returns_none_when_the_variant_eval_did_not_finish(self, tmp_path):
        """A run that died before printing Model-routed has no score. Returning
        None records no metric rather than inventing one from a partial log."""
        sm = self._sm_with_log(tmp_path, "Loading model...\nwriting variant\n")
        assert sm._prompt_variant_metric("m-1") is None

    def test_returns_none_when_log_missing(self, tmp_path):
        sm = _bare_state_machine()
        sm._sandbox = MagicMock()
        sm._sandbox.get_log_path.return_value = str(tmp_path / "nope.log")
        assert sm._prompt_variant_metric("m-1") is None
