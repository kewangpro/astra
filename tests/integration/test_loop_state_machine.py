"""
Integration tests for LoopStateMachine.

All external I/O is mocked:
  - LeadAgent / CodeGenerator / ErrorAnalyzer / ModelManager — deterministic fakes
  - SandboxManager — configurable in-memory mock (no real processes)
  - SpecialistEvaluator — returns scripted metrics
  - AsyncSessionLocal — in-memory SQLite (via conftest.patch_db)
  - asyncio.sleep — patched to zero duration
  - LoopStateMachine._crystallize — no-op (crystallizer deps not available in CI)
"""
from __future__ import annotations

import os
import tempfile
import uuid
from typing import Optional
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import pytest_asyncio
from sqlalchemy import select

from backend.loop.state_machine import LoopStateMachine, MAX_RETRIES
from backend.models.mission import Mission, MissionStatus
from backend.models.approval import ApprovalGate, ApprovalStatus
from backend.evaluator.manifest_evaluator import ManifestEvaluator


# ── Mock helpers ───────────────────────────────────────────────────────────────

class _MockLeadAgent:
    async def plan(self, goal, task_type, target_metric):
        return {
            "task_type": "rl",
            "algorithm": "PPO",
            "hyperparameters": {"learning_rate": 3e-4, "gamma": 0.99},
            "sandbox_memory_gb": 4.0,
        }

    async def propose_pivot(self, current_metrics, history, escalation_level=0, current_algorithm="PPO", algorithm_locked=False, current_policy_kwargs=None, current_hyperparameters=None, current_env_kwargs=None, best_policy_kwargs=None, best_metric_value=None, best_metric_iteration=None, tried_architectures=None, env_id=""):
        return {"reason": "plateau_detected", "adjustments": {"learning_rate": 1e-4}}

    def flush_iteration_context(self):
        pass


class _MockCodeGen:
    def __init__(self, tmp_dir: str):
        self._tmp_dir = tmp_dir
        self._path = os.path.join(tmp_dir, "train.py")
        with open(self._path, "w") as f:
            f.write("print('mock training script')\n")
        self.call_count = 0

    async def generate_training_script(self, mission_id, plan, current_iteration=0, warm_start_adapter=None):
        self.call_count += 1
        return self._path


class _MockHealer:
    def __init__(self, tmp_dir: str):
        self._tmp_dir = tmp_dir

    async def fix_script(self, script_path, error_output, iteration=0, prior_errors=None, mission_id=None, domain=None, env_id=None):
        fixed = os.path.join(self._tmp_dir, f"train_fixed_{iteration}.py")
        with open(fixed, "w") as f:
            f.write("print('fixed script')\n")
        return fixed


class _MockSandbox:
    """Sandbox that exits immediately. Writes configurable log content."""
    def __init__(self, tmp_dir: str, error_content: str = ""):
        self._tmp_dir = tmp_dir
        self._error_content = error_content
        self._log_paths: dict = {}
        self.terminate_calls: list = []

    def launch(self, mission_id, script_path, **kwargs):
        log_path = os.path.join(self._tmp_dir, f"{mission_id}.log")
        with open(log_path, "w") as f:
            f.write(self._error_content)
        self._log_paths[mission_id] = log_path
        return (1234, None)

    def is_alive(self, mission_id):
        return False

    def get_log_path(self, mission_id):
        return self._log_paths.get(mission_id, "")

    def terminate(self, mission_id):
        self.terminate_calls.append(mission_id)


class _ErrorThenSuccessSandbox:
    """First launch writes an error log; subsequent launches are clean."""
    def __init__(self, tmp_dir: str):
        self._tmp_dir = tmp_dir
        self._call_count = 0
        self._log_paths: dict = {}

    def launch(self, mission_id, script_path, **kwargs):
        self._call_count += 1
        content = "Traceback\nNameError: mock error" if self._call_count == 1 else "Training complete."
        log_path = os.path.join(self._tmp_dir, f"{mission_id}_{self._call_count}.log")
        with open(log_path, "w") as f:
            f.write(content)
        self._log_paths[mission_id] = log_path
        return (1234, None)

    def is_alive(self, mission_id):
        return False

    def get_log_path(self, mission_id):
        return self._log_paths.get(mission_id, "")

    def terminate(self, mission_id):
        pass


class _AlwaysErrorSandbox:
    def __init__(self, tmp_dir: str):
        self._tmp_dir = tmp_dir
        self._log_paths: dict = {}

    def launch(self, mission_id, script_path, **kwargs):
        # Always use the same log file (append) so offset tracking works across retries
        log_path = os.path.join(self._tmp_dir, f"{mission_id}.log")
        with open(log_path, "a") as f:
            f.write("Traceback\nRuntimeError: always fails\n")
        self._log_paths[mission_id] = log_path
        return (1234, None)

    def is_alive(self, mission_id):
        return False

    def get_log_path(self, mission_id):
        return self._log_paths.get(mission_id, "")

    def terminate(self, mission_id):
        pass


class _ReattachedSandbox:
    """Simulates a sandbox already reattached by SandboxManager.recover() before
    run() is even called (as boot-time state recovery now does for a still-alive
    sandbox) — is_alive() starts True and flips False once, as if the process
    finished naturally while being polled. launch() must never be called in
    this scenario; asserting via a flag instead of raising so the failure shows
    up as a clean assertion rather than an opaque exception deep in the loop."""
    def __init__(self, tmp_dir: str, log_content: str = "Training complete."):
        self._tmp_dir = tmp_dir
        self._log_content = log_content
        self.launch_called = False
        self._alive_calls = 0

    def launch(self, mission_id, script_path, **kwargs):
        self.launch_called = True
        return (1234, None)

    def is_alive(self, mission_id):
        self._alive_calls += 1
        return self._alive_calls == 1

    def get_log_path(self, mission_id):
        log_path = os.path.join(self._tmp_dir, f"{mission_id}.log")
        with open(log_path, "w") as f:
            f.write(self._log_content)
        return log_path

    def get_sandbox_id(self, mission_id):
        return "99999"

    def terminate(self, mission_id):
        pass


class _ReattachedSandboxAlwaysErrors:
    """Like _ReattachedSandbox, but the reattached process's own output
    (written between the pre-wait offset snapshot and the final read, as a
    real still-running process would) always contains a fatal error — used to
    verify the resume path's lazily-generated script_path actually reaches
    the healer when a resumed sandbox does fail, not just the clean case."""
    def __init__(self, tmp_dir: str):
        self._tmp_dir = tmp_dir
        self._log_path = os.path.join(tmp_dir, "reattached_error.log")
        open(self._log_path, "w").close()
        self.launch_called = False
        self.launch_call_count = 0
        self._alive_calls = 0

    def launch(self, mission_id, script_path, **kwargs):
        self.launch_called = True
        self.launch_call_count += 1
        return (1234, None)

    def is_alive(self, mission_id):
        # Odd calls: "still alive, just wrote new (fatal) output" — even
        # calls: "now dead". Every iteration polls exactly twice (once True,
        # once False), so this reliably errors on EVERY iteration, not just
        # the first ever call — a call-count-based single-shot check here
        # previously caused later iterations to report clean/dead with no
        # error, so the mission never hit MAX_RETRIES and looped forever
        # across pivot iterations instead of reaching a terminal state.
        self._alive_calls += 1
        if self._alive_calls % 2 == 1:
            with open(self._log_path, "a") as f:
                f.write("Traceback\nRuntimeError: mock resumed sandbox error\n")
            return True
        return False

    def get_log_path(self, mission_id):
        return self._log_path

    def get_sandbox_id(self, mission_id):
        return "99999"

    def terminate(self, mission_id):
        pass


class _LaunchRaisesSandbox:
    """Simulates a launch()-time failure (e.g. the mkdir-over-SSH exit-255 bug),
    while a sandbox from a prior iteration is still tracked as alive. Used to
    verify the generic-failure path attempts graceful cleanup instead of
    leaving that prior sandbox orphaned."""
    def __init__(self, tmp_dir: str):
        self._tmp_dir = tmp_dir
        self.terminate_calls: list = []

    def launch(self, mission_id, script_path, **kwargs):
        raise RuntimeError("ssh mkdir failed: exit status 255")

    def is_alive(self, mission_id):
        return True

    def get_log_path(self, mission_id):
        return os.path.join(self._tmp_dir, f"{mission_id}.log")

    def terminate(self, mission_id):
        self.terminate_calls.append(mission_id)


class _SequenceEvaluator:
    """Returns metrics from a scripted sequence; repeats the last entry."""
    def __init__(self, sequence: list):
        self._seq = sequence
        self._idx = 0

    async def evaluate(self, mission_id, plan):
        metrics = self._seq[min(self._idx, len(self._seq) - 1)]
        self._idx += 1
        return {"metrics": metrics, "verdict": "pass"}


async def _noop_crystallize(self, *args, **kwargs):
    pass


class _SkipFileExistsManifestEvaluator(ManifestEvaluator):
    """Auto-passes file_exists requirements (no real checkpoints in tests)
    but evaluates metric_threshold and no_sandbox_error checks normally."""
    def evaluate(self, manifest, metrics, mission_dir, sandbox_ok):
        from datetime import datetime, timezone
        for r in manifest.requirements:
            if r.check_type == "file_exists" and not r.passed:
                r.passed = True
                r.passed_at = datetime.now(timezone.utc).isoformat()
                r.evidence = "test-skip-file-check"
        return super().evaluate(manifest, metrics, mission_dir, sandbox_ok)


def _build_sm(agent, codegen, healer, sandbox, evaluator):
    mm = MagicMock()  # ModelManager — no-op
    mm.before_sandbox_launch = AsyncMock()  # async (metal_lock.py) — must be awaitable
    sm = LoopStateMachine(
        lead_agent=agent,
        code_generator=codegen,
        error_analyzer=healer,
        model_manager=mm,
        sandbox_manager=sandbox,
        evaluator=evaluator,
    )
    # Override manifest evaluator so tests aren't blocked by missing checkpoint files
    sm._manifest_evaluator = _SkipFileExistsManifestEvaluator()
    # Loop integration mocks do not run Mini capability evals.
    sm._measure_capability = lambda *args, **kwargs: 1.0
    return sm


# ── Fixtures ───────────────────────────────────────────────────────────────────

@pytest_asyncio.fixture
async def seeded_mission(db_session, patch_db):
    mission = Mission(
        id=str(uuid.uuid4()),
        goal="Train a Snake RL agent",
        task_type="rl",
        target_metric={"mean_reward": 100.0},
        autonomy_mode="full_autonomy",
        status=MissionStatus.PENDING.value,
        current_iteration=0,
    )
    db_session.add(mission)
    await db_session.commit()
    return mission


# ── Tests ──────────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_happy_path_goal_met(seeded_mission, db_session, patch_db, monkeypatch):
    monkeypatch.setattr("backend.loop.state_machine.EVAL_POLL_INTERVAL", 0)

    with tempfile.TemporaryDirectory() as tmp:
        evaluator = _SequenceEvaluator([{"mean_reward": 200.0}])
        sandbox = _MockSandbox(tmp)
        sm = _build_sm(
            _MockLeadAgent(),
            _MockCodeGen(tmp),
            _MockHealer(tmp),
            sandbox,
            evaluator,
        )
        with patch.object(LoopStateMachine, "_crystallize", _noop_crystallize):
            await sm.run(seeded_mission.id)

    await db_session.refresh(seeded_mission)
    assert seeded_mission.status == MissionStatus.COMPLETED.value
    # The terminal-success path must also tear the sandbox down — otherwise a
    # completed mission lingers in SandboxManager._sandboxes (keyed by mission_id,
    # nothing evicts it) and shows as a phantom mission in the Nodes panel.
    assert sandbox.terminate_calls == [seeded_mission.id]
    # ...and stamp completed_at, for the mission-card "ended" timestamp.
    assert seeded_mission.completed_at is not None


@pytest.mark.asyncio
async def test_error_recovery_then_goal_met(seeded_mission, db_session, patch_db, monkeypatch):
    monkeypatch.setattr("backend.loop.state_machine.EVAL_POLL_INTERVAL", 0)

    with tempfile.TemporaryDirectory() as tmp:
        evaluator = _SequenceEvaluator([
            {"mean_reward": 0.0},    # not returned (sandbox errors before eval on attempt 1)
            {"mean_reward": 200.0},  # attempt 2 succeeds → goal met
        ])
        sm = _build_sm(
            _MockLeadAgent(),
            _MockCodeGen(tmp),
            _MockHealer(tmp),
            _ErrorThenSuccessSandbox(tmp),
            evaluator,
        )
        with patch.object(LoopStateMachine, "_crystallize", _noop_crystallize):
            await sm.run(seeded_mission.id)

    await db_session.refresh(seeded_mission)
    assert seeded_mission.status == MissionStatus.COMPLETED.value


@pytest.mark.asyncio
async def test_max_retries_exceeded_marks_failed(seeded_mission, db_session, patch_db, monkeypatch):
    monkeypatch.setattr("backend.loop.state_machine.EVAL_POLL_INTERVAL", 0)

    with tempfile.TemporaryDirectory() as tmp:
        sm = _build_sm(
            _MockLeadAgent(),
            _MockCodeGen(tmp),
            _MockHealer(tmp),
            _AlwaysErrorSandbox(tmp),
            _SequenceEvaluator([{"mean_reward": 0.0}]),
        )
        await sm.run(seeded_mission.id)

    await db_session.refresh(seeded_mission)
    assert seeded_mission.status == MissionStatus.FAILED.value
    assert seeded_mission.completed_at is not None  # FAILED is terminal → stamped
    assert seeded_mission.error_log and seeded_mission.error_log.startswith("max_retries:")


@pytest.mark.asyncio
async def test_launch_failure_terminates_sandbox_before_marking_failed(seeded_mission, db_session, patch_db, monkeypatch):
    """A launch()-time exception (e.g. the mkdir-over-SSH bug) must attempt
    sandbox.terminate() for graceful cleanup before the mission is marked
    FAILED, mirroring the existing CancelledError/cancel path — otherwise a
    still-tracked remote process is left running unmanaged."""
    monkeypatch.setattr("backend.loop.state_machine.EVAL_POLL_INTERVAL", 0)

    with tempfile.TemporaryDirectory() as tmp:
        sandbox = _LaunchRaisesSandbox(tmp)
        sm = _build_sm(
            _MockLeadAgent(),
            _MockCodeGen(tmp),
            _MockHealer(tmp),
            sandbox,
            _SequenceEvaluator([{"mean_reward": 0.0}]),
        )
        await sm.run(seeded_mission.id)

    await db_session.refresh(seeded_mission)
    assert seeded_mission.status == MissionStatus.FAILED.value
    assert sandbox.terminate_calls == [seeded_mission.id]


@pytest.mark.asyncio
async def test_resume_existing_sandbox_skips_launch_and_reuses_saved_plan(db_session, patch_db, monkeypatch):
    """resume_existing_sandbox=True (set by boot-time state recovery when a
    sandbox is still alive) must not call sandbox.launch() at all — it
    reattaches to the already-running process (registered by
    SandboxManager.recover() before run() was even called) and just resumes
    polling it, reusing the plan already persisted in current_plan."""
    monkeypatch.setattr("backend.loop.state_machine.EVAL_POLL_INTERVAL", 0)

    mission = Mission(
        id=str(uuid.uuid4()),
        goal="Train a Snake RL agent",
        task_type="rl",
        target_metric={"mean_reward": 100.0},
        autonomy_mode="supervised",   # would normally require an approval gate
        status=MissionStatus.RUNNING.value,
        current_iteration=1,
        current_plan={
            "task_type": "rl", "algorithm": "PPO",
            "hyperparameters": {"learning_rate": 3e-4, "gamma": 0.99},
            "sandbox_memory_gb": 4.0,
        },
        subprocess_pid=99999,
    )
    db_session.add(mission)
    await db_session.commit()

    with tempfile.TemporaryDirectory() as tmp:
        sandbox = _ReattachedSandbox(tmp)
        codegen = _MockCodeGen(tmp)
        sm = _build_sm(
            _MockLeadAgent(),
            codegen,
            _MockHealer(tmp),
            sandbox,
            _SequenceEvaluator([{"mean_reward": 200.0}]),
        )
        # supervised mode would normally require a real approval-gate wait;
        # asserting it's never called both proves the gate is skipped on
        # resume and avoids ever actually blocking on one in this test.
        # _crystallize is also mocked, matching every other test in this file
        # that reaches a goal-met mission — unmocked, it calls the real
        # crystallizer, which writes to the real recipes/ directory on disk
        # (settings.recipes_path defaults to "./recipes", not a tmp path) even
        # though its DB row only ever lands in this test's in-memory session.
        with patch.object(LoopStateMachine, "_request_approval", new=AsyncMock()) as mock_approval, \
             patch.object(LoopStateMachine, "_crystallize", _noop_crystallize):
            await sm.run(mission.id, resume_existing_sandbox=True)
        mock_approval.assert_not_called()

    assert sandbox.launch_called is False
    # A clean reattach that finishes without error must never regenerate the
    # training script — it isn't used (launch() is skipped) and doing it
    # anyway wastes real wall-clock time on the resume path for nothing
    # (confirmed via a real incident: ~2 minutes spent regenerating an unused
    # script before a live mission's "Reattached to running sandbox" status
    # even printed).
    assert codegen.call_count == 0
    await db_session.refresh(mission)
    assert mission.status == MissionStatus.COMPLETED.value


@pytest.mark.asyncio
async def test_resume_existing_sandbox_generates_script_lazily_when_error_found(db_session, patch_db, monkeypatch):
    """If a reattached sandbox's own output does contain a fatal error, the
    healer still needs a script_path to patch — it must be generated lazily
    at that point (script_path was None going in, since this is the resume
    iteration), not skipped entirely."""
    monkeypatch.setattr("backend.loop.state_machine.EVAL_POLL_INTERVAL", 0)

    mission = Mission(
        id=str(uuid.uuid4()),
        goal="Train a Snake RL agent",
        task_type="rl",
        target_metric={"mean_reward": 100.0},
        autonomy_mode="full_autonomy",
        status=MissionStatus.RUNNING.value,
        current_iteration=1,
        current_plan={
            "task_type": "rl", "algorithm": "PPO",
            "hyperparameters": {"learning_rate": 3e-4, "gamma": 0.99},
            "sandbox_memory_gb": 4.0,
        },
        subprocess_pid=99999,
    )
    db_session.add(mission)
    await db_session.commit()

    with tempfile.TemporaryDirectory() as tmp:
        sandbox = _ReattachedSandboxAlwaysErrors(tmp)
        codegen = _MockCodeGen(tmp)
        sm = _build_sm(
            _MockLeadAgent(),
            codegen,
            _MockHealer(tmp),
            sandbox,
            _SequenceEvaluator([{"mean_reward": 0.0}]),
        )
        await sm.run(mission.id, resume_existing_sandbox=True)

    # The first (resumed) iteration skipped launch entirely, then hit an
    # error and had to lazily generate a script for the healer; every
    # subsequent retry iteration launches (and codegens) normally.
    assert sandbox.launch_call_count == MAX_RETRIES
    assert codegen.call_count >= 1
    await db_session.refresh(mission)
    assert mission.status == MissionStatus.FAILED.value


@pytest.mark.asyncio
async def test_plateau_triggers_pivot_then_goal_met(seeded_mission, db_session, patch_db, monkeypatch):
    monkeypatch.setattr("backend.loop.state_machine.EVAL_POLL_INTERVAL", 0)

    with tempfile.TemporaryDirectory() as tmp:
        evaluator = _SequenceEvaluator([
            {"mean_reward": 10.0},   # iter 0 — below target, no pivot yet
            {"mean_reward": 10.0},   # iter 1 — still stalled
            {"mean_reward": 10.0},   # iter 2 — plateau → pivot applied
            {"mean_reward": 200.0},  # iter 3 — goal met
        ])
        agent = _MockLeadAgent()
        propose_calls = []
        _orig = agent.propose_pivot
        async def _track_pivot(*args, **kwargs):
            propose_calls.append((args[0] if args else kwargs.get("current_metrics"), args[1] if len(args) > 1 else None))
            return await _orig(*args, **kwargs)
        agent.propose_pivot = _track_pivot

        sm = _build_sm(agent, _MockCodeGen(tmp), _MockHealer(tmp), _MockSandbox(tmp), evaluator)
        with patch.object(LoopStateMachine, "_crystallize", _noop_crystallize):
            await sm.run(seeded_mission.id)

    await db_session.refresh(seeded_mission)
    assert seeded_mission.status == MissionStatus.COMPLETED.value
    assert len(propose_calls) >= 1


@pytest.mark.asyncio
async def test_propose_pivot_failure_does_not_crash_mission(seeded_mission, db_session, patch_db, monkeypatch):
    """A malformed LLM pivot response (e.g. JSON parse failure surviving
    _generate_structured's own retries) must not kill the mission — confirmed
    via a real incident where this crashed a 370-iteration run. It must fall
    back to a no-op pivot (escalate and continue with the current plan), not
    propagate up to the generic exception handler and mark the mission FAILED."""
    monkeypatch.setattr("backend.loop.state_machine.EVAL_POLL_INTERVAL", 0)

    with tempfile.TemporaryDirectory() as tmp:
        evaluator = _SequenceEvaluator([
            {"mean_reward": 10.0},   # iter 0 — below target, no pivot yet
            {"mean_reward": 10.0},   # iter 1 — still stalled
            {"mean_reward": 10.0},   # iter 2 — plateau → pivot attempted, fails
            {"mean_reward": 200.0},  # iter 3 — goal met despite the failed pivot
        ])
        agent = _MockLeadAgent()
        async def _broken_propose_pivot(*args, **kwargs):
            raise ValueError("Expecting ',' delimiter: line 30 column 202 (char 989)")
        agent.propose_pivot = _broken_propose_pivot

        sm = _build_sm(agent, _MockCodeGen(tmp), _MockHealer(tmp), _MockSandbox(tmp), evaluator)
        with patch.object(LoopStateMachine, "_crystallize", _noop_crystallize):
            await sm.run(seeded_mission.id)

    await db_session.refresh(seeded_mission)
    assert seeded_mission.status == MissionStatus.COMPLETED.value


@pytest.mark.asyncio
async def test_manifest_reconciled_when_plan_task_type_differs(db_session, patch_db, monkeypatch):
    """Mission created with task_type='rl' (UI default) but plan identifies 'ml'.
    Manifest artifact pattern should be reconciled to checkpoints/model.* after iter 0."""
    monkeypatch.setattr("backend.loop.state_machine.EVAL_POLL_INTERVAL", 0)

    mission = Mission(
        id=str(uuid.uuid4()),
        goal="Train a sklearn classifier on iris to 95% accuracy",
        task_type="rl",  # wrong — simulates user leaving dropdown on default
        target_metric={"accuracy": 0.95},
        autonomy_mode="full_autonomy",
        status=MissionStatus.PENDING.value,
        current_iteration=0,
    )
    db_session.add(mission)
    await db_session.commit()

    class _MLLeadAgent:
        async def plan(self, goal, task_type, target_metric):
            return {
                "task_type": "ml",   # LeadAgent correctly identifies ml
                "algorithm": "RandomForestClassifier",
                "hyperparameters": {"n_estimators": 100},
                "sandbox_memory_gb": 1.0,
            }
        async def propose_pivot(self, current_metrics, history, escalation_level=0, current_algorithm="PPO", algorithm_locked=False, current_policy_kwargs=None, current_hyperparameters=None, current_env_kwargs=None, best_policy_kwargs=None, best_metric_value=None, best_metric_iteration=None, tried_architectures=None, env_id=""):
            return {"reason": "plateau", "adjustments": {}}
        def flush_iteration_context(self):
            pass

    with tempfile.TemporaryDirectory() as tmp:
        monkeypatch.setattr("backend.config.settings.data_path", tmp)
        evaluator = _SequenceEvaluator([{"accuracy": 1.0}])
        sm = _build_sm(
            _MLLeadAgent(),
            _MockCodeGen(tmp),
            _MockHealer(tmp),
            _MockSandbox(tmp),
            evaluator,
        )
        with patch.object(LoopStateMachine, "_crystallize", _noop_crystallize):
            await sm.run(mission.id)

        # Check that the saved manifest uses the ml artifact pattern
        import json, glob as _glob
        manifest_path = os.path.join(tmp, "missions", mission.id, "requirements.json")
        assert os.path.isfile(manifest_path), "requirements.json not written"
        reqs = json.load(open(manifest_path))["requirements"]
        artifact = next(r for r in reqs if r["check_type"] == "file_exists")
        assert artifact["path_pattern"] == "checkpoints/model.*", (
            f"Expected checkpoints/model.* but got {artifact['path_pattern']}"
        )

    await db_session.refresh(mission)
    assert mission.status == MissionStatus.COMPLETED.value


@pytest.mark.asyncio
async def test_supervised_gate_rejected_marks_failed(db_session, patch_db, monkeypatch):
    monkeypatch.setattr("backend.loop.state_machine.EVAL_POLL_INTERVAL", 0)

    mission = Mission(
        id=str(uuid.uuid4()),
        goal="Fine-tune an LLM",
        task_type="sft",
        target_metric={"eval_loss": 1.5},
        autonomy_mode="supervised",
        status=MissionStatus.PENDING.value,
        current_iteration=0,
    )
    db_session.add(mission)
    await db_session.commit()

    with tempfile.TemporaryDirectory() as tmp:
        sm = _build_sm(
            _MockLeadAgent(),
            _MockCodeGen(tmp),
            _MockHealer(tmp),
            _MockSandbox(tmp),
            _SequenceEvaluator([{"eval_loss": 0.5}]),
        )
        # Simulate gate rejection without polling
        with patch.object(LoopStateMachine, "_request_approval", new=AsyncMock(return_value=(False, None))):
            await sm.run(mission.id)

    await db_session.refresh(mission)
    assert mission.status == MissionStatus.FAILED.value


@pytest.mark.asyncio
async def test_guided_mode_requests_approval_without_inline_auto_approve(db_session, patch_db, monkeypatch):
    """Guided mode must create the same EXECUTE_CODE gate supervised mode
    does (unlike full_autonomy, which skips it entirely) but with
    allow_inline_auto_approve=False — every gate needs an explicit decision,
    not the classifier shortcut supervised mode gets."""
    monkeypatch.setattr("backend.loop.state_machine.EVAL_POLL_INTERVAL", 0)

    mission = Mission(
        id=str(uuid.uuid4()),
        goal="Fine-tune an LLM",
        task_type="sft",
        target_metric={"eval_loss": 1.5},
        autonomy_mode="guided",
        status=MissionStatus.PENDING.value,
        current_iteration=0,
    )
    db_session.add(mission)
    await db_session.commit()

    with tempfile.TemporaryDirectory() as tmp:
        sm = _build_sm(
            _MockLeadAgent(),
            _MockCodeGen(tmp),
            _MockHealer(tmp),
            _MockSandbox(tmp),
            _SequenceEvaluator([{"eval_loss": 0.5}]),
        )
        # _crystallize mocked like every other goal-met test in this file —
        # unmocked, it calls the real crystallizer, which writes to the real
        # recipes/ directory since settings.recipes_path defaults to
        # "./recipes", not a tmp path (this exact gap already caused real
        # pollution once before — see the resume tests above).
        with patch.object(LoopStateMachine, "_request_approval", new=AsyncMock(return_value=(True, False))) as mock_approval, \
             patch.object(LoopStateMachine, "_crystallize", _noop_crystallize):
            await sm.run(mission.id)

    mock_approval.assert_called_once()
    assert mock_approval.call_args.kwargs["allow_inline_auto_approve"] is False


@pytest.mark.asyncio
async def test_pivot_plan_saved_to_db(seeded_mission, db_session, patch_db, monkeypatch):
    """After a pivot fires the modified plan must be persisted to missions.current_plan."""
    monkeypatch.setattr("backend.loop.state_machine.EVAL_POLL_INTERVAL", 0)

    with tempfile.TemporaryDirectory() as tmp:
        evaluator = _SequenceEvaluator([
            {"mean_reward": 10.0},
            {"mean_reward": 10.0},
            {"mean_reward": 10.0},  # plateau → pivot
            {"mean_reward": 200.0}, # goal met
        ])
        sm = _build_sm(_MockLeadAgent(), _MockCodeGen(tmp), _MockHealer(tmp), _MockSandbox(tmp), evaluator)
        with patch.object(LoopStateMachine, "_crystallize", _noop_crystallize):
            await sm.run(seeded_mission.id)

    await db_session.refresh(seeded_mission)
    # current_plan must be set and contain the pivot-modified learning_rate
    assert seeded_mission.current_plan is not None
    assert seeded_mission.current_plan.get("hyperparameters", {}).get("learning_rate") == 1e-4


@pytest.mark.asyncio
async def test_fresh_plan_clamped_before_codegen_and_persisted_immediately(seeded_mission, db_session, patch_db, monkeypatch):
    """Real incident: a fresh (non-pivot) plan's unsafe hyperparameters (n_steps=128,
    n_epochs=100) reached training with zero validation, since the existing safety
    clamps only ever ran on pivot proposals. Also confirms the clamped plan is
    persisted to missions.current_plan immediately (not just at the end-of-iteration
    catch-all) — otherwise the DB/API view shows stale unclamped hyperparameters for
    the whole iteration even though training itself uses the clamped values.

    Uses an env with no crystallized recipe so `_apply_recipe_hyperparameters` does
    not replace the LLM HPs before `_clamp_fresh_plan` runs (Snake-v0 would
    overwrite with recipe n_steps=2048 / n_epochs=10)."""
    monkeypatch.setattr("backend.loop.state_machine.EVAL_POLL_INTERVAL", 0)

    class _UnsafeHpAgent(_MockLeadAgent):
        async def plan(self, goal, task_type, target_metric):
            return {
                "task_type": "rl",
                "algorithm": "PPO",
                "env_id": "CartPole-v1",
                "hyperparameters": {"learning_rate": 3e-4, "n_steps": 128, "n_epochs": 100},
                "sandbox_memory_gb": 4.0,
            }

    with tempfile.TemporaryDirectory() as tmp:
        codegen = _MockCodeGen(tmp)
        seen_plans = []
        seen_db_plans = []
        orig_generate = codegen.generate_training_script

        async def _spying_generate(mission_id, plan, current_iteration=0, warm_start_adapter=None):
            seen_plans.append(dict(plan.get("hyperparameters", {})))
            await db_session.refresh(seeded_mission)
            seen_db_plans.append(dict(seeded_mission.current_plan.get("hyperparameters", {})))
            return await orig_generate(mission_id, plan, current_iteration)

        codegen.generate_training_script = _spying_generate
        evaluator = _SequenceEvaluator([{"mean_reward": 200.0}])
        sm = _build_sm(_UnsafeHpAgent(), codegen, _MockHealer(tmp), _MockSandbox(tmp), evaluator)
        with patch.object(LoopStateMachine, "_crystallize", _noop_crystallize):
            await sm.run(seeded_mission.id)

    # The plan handed to codegen (what actually trains) must already be clamped.
    assert seen_plans[0]["n_steps"] == 1024
    assert seen_plans[0]["n_epochs"] == 20
    # The DB row must already reflect the clamped plan at that same point in
    # time — not just eventually, at the end of the iteration.
    assert seen_db_plans[0]["n_steps"] == 1024
    assert seen_db_plans[0]["n_epochs"] == 20


@pytest.mark.asyncio
async def test_restart_uses_saved_pivot_plan(db_session, patch_db, monkeypatch):
    """A mission restarted after a pivot must use the saved plan instead of re-planning."""
    monkeypatch.setattr("backend.loop.state_machine.EVAL_POLL_INTERVAL", 0)

    pivot_plan = {
        "task_type": "rl",
        "algorithm": "PPO",
        "hyperparameters": {"learning_rate": 1e-4, "gamma": 0.99},
        "sandbox_memory_gb": 4.0,
    }
    mission = Mission(
        id=str(uuid.uuid4()),
        goal="Train a Snake RL agent",
        task_type="rl",
        target_metric={"mean_reward": 100.0},
        autonomy_mode="full_autonomy",
        status=MissionStatus.PENDING.value,
        current_iteration=3,          # simulates restart after 3 iters
        current_plan=pivot_plan,      # pivoted plan already saved
    )
    db_session.add(mission)
    await db_session.commit()

    plan_calls = []

    class _TrackingAgent(_MockLeadAgent):
        async def plan(self, goal, task_type, target_metric):
            plan_calls.append(True)
            return await super().plan(goal, task_type, target_metric)

    with tempfile.TemporaryDirectory() as tmp:
        evaluator = _SequenceEvaluator([{"mean_reward": 200.0}])
        sm = _build_sm(_TrackingAgent(), _MockCodeGen(tmp), _MockHealer(tmp), _MockSandbox(tmp), evaluator)
        with patch.object(LoopStateMachine, "_crystallize", _noop_crystallize):
            await sm.run(mission.id)

    # LLM plan() must NOT have been called on restart — saved plan used instead
    assert plan_calls == [], f"Expected no LLM re-plan on restart, got {len(plan_calls)} call(s)"
    await db_session.refresh(mission)
    assert mission.status == MissionStatus.COMPLETED.value


@pytest.mark.asyncio
async def test_plan_reused_across_iterations_without_pivot(seeded_mission, db_session, patch_db, monkeypatch):
    """Without a pivot, the plan (including env_kwargs) must carry forward across
    iterations — the LLM must NOT be called again after the first planning step."""
    monkeypatch.setattr("backend.loop.state_machine.EVAL_POLL_INTERVAL", 0)

    plan_calls = []

    class _TrackingAgent(_MockLeadAgent):
        async def plan(self, goal, task_type, target_metric):
            plan_calls.append(True)
            p = await super().plan(goal, task_type, target_metric)
            p["env_kwargs"] = {"distance_weight": 0.5, "food_reward": 20.0}
            return p

    with tempfile.TemporaryDirectory() as tmp:
        # Three iterations with improving metrics — no plateau, no pivot
        evaluator = _SequenceEvaluator([
            {"mean_reward": 50.0},
            {"mean_reward": 100.0},
            {"mean_reward": 200.0},  # goal met
        ])
        sm = _build_sm(_TrackingAgent(), _MockCodeGen(tmp), _MockHealer(tmp), _MockSandbox(tmp), evaluator)
        with patch.object(LoopStateMachine, "_crystallize", _noop_crystallize):
            await sm.run(seeded_mission.id)

    # LLM plan() must be called exactly once (first iteration only)
    assert len(plan_calls) == 1, f"Expected 1 LLM plan call, got {len(plan_calls)}"


@pytest.mark.asyncio
async def test_post_training_mission_executes_all_3_stages_sequentially(db_session, patch_db, monkeypatch):
    """Verify ONE mission with task_type: 'post-training' autonomously executes
    all 3 stages (SFT -> DPO -> GRPO) sequentially, auto-advancing on stage milestones
    and completing when the terminal goal is achieved."""
    monkeypatch.setattr("backend.loop.state_machine.EVAL_POLL_INTERVAL", 0)

    stages = [
        {
            "stage": 1,
            "task": "sft",
            "recipe": "ensemble_sft_v1",
            "target_metric": {"eval_loss": 0.80},
            "hyperparameters": {"finetune_dir": "/tmp/finetune"},
        },
        {
            "stage": 2,
            "task": "dpo",
            "recipe": "ensemble_sft_dpo_v1",
            "target_metric": {"pass_rate": 0.70},
            "hyperparameters": {"finetune_dir": "/tmp/finetune"},
        },
        {
            "stage": 3,
            "task": "grpo",
            "recipe": "ensemble_sft_dpo_grpo_v1",
            "target_metric": {"pass_rate": 0.80},
            "hyperparameters": {"finetune_dir": "/tmp/finetune"},
        },
    ]

    mission = Mission(
        id=str(uuid.uuid4()),
        goal="Post-training conductor routing model",
        task_type="post-training",
        target_metric={"pass_rate": 0.80},
        autonomy_mode="full_autonomy",
        status=MissionStatus.PENDING.value,
        current_iteration=0,
        current_plan={
            "recipe": "ensemble_post_training_v1",
            "task_type": "post-training",
            "stages": stages,
            "stage_index": 0,
            "stage_checkpoints": {},
            "active_task_type": "sft",
            "hyperparameters": stages[0]["hyperparameters"],
        },
    )
    db_session.add(mission)
    await db_session.commit()

    with tempfile.TemporaryDirectory() as tmp:
        evaluator = _SequenceEvaluator([
            {"eval_loss": 0.45},
            {"pass_rate": 0.75},
            {"pass_rate": 0.85},
        ])
        sandbox = _MockSandbox(tmp)
        sm = _build_sm(
            _MockLeadAgent(),
            _MockCodeGen(tmp),
            _MockHealer(tmp),
            sandbox,
            evaluator,
        )
        monkeypatch.setattr(sm, "_resolve_adapter_or_bare", lambda f, b: f"{b}/best")

        with patch.object(LoopStateMachine, "_crystallize", _noop_crystallize):
            await sm.run(mission.id)

    await db_session.refresh(mission)
    assert mission.status == MissionStatus.COMPLETED.value
    final_plan = mission.current_plan
    assert final_plan["stage_index"] == 2
    assert "stage_1" in final_plan["stage_checkpoints"]
    assert "stage_2" in final_plan["stage_checkpoints"]
    assert "stage_3" in final_plan["stage_checkpoints"]
    assert "stage1_sft" in final_plan["stage_checkpoints"]["stage_1"]
    assert "stage2_dpo" in final_plan["stage_checkpoints"]["stage_2"]
    assert "stage3_grpo" in final_plan["stage_checkpoints"]["stage_3"]

