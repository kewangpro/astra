"""Unit tests for SandboxManager.recover() and launch() lifecycle fixes."""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from backend.sandbox.base import SandboxConfig, SandboxStatus
from backend.sandbox.subprocess_sandbox import SubprocessSandbox


def _make_manager():
    """Return a fresh SandboxManager with mocked backend detection."""
    with patch("backend.sandbox.manager._detect_backend", return_value="subprocess"):
        from backend.sandbox.manager import SandboxManager
        return SandboxManager()


def _config(mission_id: str = "test-mission") -> SandboxConfig:
    return SandboxConfig(
        mission_id=mission_id,
        script_path="/tmp/fake.py",
        data_dir="/tmp/fake_data",
    )


# ── SandboxManager.recover ────────────────────────────────────────────────────

class TestRecover:
    def test_reattach_sets_reattach_pid(self):
        """recover() must store the pid on the sandbox so terminate() can kill it."""
        mgr = _make_manager()
        with patch("backend.sandbox.manager.psutil.pid_exists", return_value=True), \
             patch("backend.sandbox.manager.os.path.abspath", return_value="/tmp/fake_data"):
            outcome = mgr.recover("test-mission", subprocess_pid=12345, container_id=None)

        assert outcome == "reattached"
        sandbox = mgr._sandboxes.get("test-mission")
        assert sandbox is not None
        assert sandbox._reattach_pid == 12345

    def test_reattach_returns_dead_when_pid_gone(self):
        mgr = _make_manager()
        with patch("backend.sandbox.manager.psutil.pid_exists", return_value=False):
            outcome = mgr.recover("test-mission", subprocess_pid=12345, container_id=None)

        assert outcome == "dead"
        assert "test-mission" not in mgr._sandboxes

    def test_recover_no_pid_no_container_returns_dead(self):
        mgr = _make_manager()
        outcome = mgr.recover("test-mission", subprocess_pid=None, container_id=None)
        assert outcome == "dead"

    def test_container_reattach_registers_sandbox_for_liveness_polling(self):
        """A reattached container must be registered in self._sandboxes with
        its container_id set — otherwise the resumed loop's is_alive() lookup
        finds nothing and immediately (and incorrectly) treats a genuinely
        running container as dead."""
        mgr = _make_manager()
        with patch("backend.sandbox.container_sandbox.ContainerSandbox.is_container_alive", return_value=True):
            outcome = mgr.recover("test-mission", subprocess_pid=None, container_id="abc123def456")
            assert mgr.is_alive("test-mission") is True

        assert outcome == "reattached"
        sandbox = mgr._sandboxes.get("test-mission")
        assert sandbox is not None
        assert sandbox._container_id == "abc123def456"

    def test_container_recover_returns_dead_when_gone(self):
        mgr = _make_manager()
        with patch("backend.sandbox.container_sandbox.ContainerSandbox.is_container_alive", return_value=False):
            outcome = mgr.recover("test-mission", subprocess_pid=None, container_id="abc123def456")

        assert outcome == "dead"
        assert "test-mission" not in mgr._sandboxes


# ── parse_remote_checkpoint_dir_from_train_py ─────────────────────────────────

class TestParseRemoteCheckpointDir:
    def test_legacy_execv_argv_save_dir(self):
        from backend.sandbox.manager import parse_remote_checkpoint_dir_from_train_py
        src = 'os.execv(py, [py, "dpo_train.py", "--save-dir", "/Users/kewang/finetune/adapters/astra_abc_iter0"])\n'
        assert parse_remote_checkpoint_dir_from_train_py(src) == (
            "/Users/kewang/finetune/adapters/astra_abc_iter0"
        )

    def test_facade_save_dir_kwarg(self):
        from backend.sandbox.manager import parse_remote_checkpoint_dir_from_train_py
        src = (
            'learner = astrarl.make(\n'
            '    "mlx_grpo_routing",\n'
            '    save_dir="/Users/kewang/finetune/adapters/astra_52f4fc8a_iter0",\n'
            '    use_execv=True,\n'
            ')\n'
        )
        assert parse_remote_checkpoint_dir_from_train_py(src) == (
            "/Users/kewang/finetune/adapters/astra_52f4fc8a_iter0"
        )

    def test_missing_returns_none(self):
        from backend.sandbox.manager import parse_remote_checkpoint_dir_from_train_py
        assert parse_remote_checkpoint_dir_from_train_py("print('hi')\n") is None


# ── SandboxManager.recover — remote_pid (SSH/dpo/grpo) ────────────────────────

class TestRecoverRemotePid:
    def test_reattaches_when_remote_process_alive(self):
        mgr = _make_manager()
        with patch("backend.sandbox.manager.settings.sandbox_host", "mac-mini.local"), \
             patch("backend.sandbox.manager.subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(stdout="alive\n")
            outcome = mgr.recover("test-mission", subprocess_pid=None, container_id=None, remote_pid=14516)

        assert outcome == "reattached"
        sandbox = mgr._sandboxes.get("test-mission")
        assert sandbox is not None
        assert sandbox._remote_pid == 14516

    def test_reattach_reads_facade_save_dir_for_rsync(self, tmp_path, monkeypatch):
        """Canned astrarl wrappers use save_dir= — recover must seed
        remote_checkpoint_dir so exit sync fills checkpoints/best/."""
        from backend.sandbox.manager import SandboxManager

        data = tmp_path / "missions" / "facade-mission"
        data.mkdir(parents=True)
        (data / "train.py").write_text(
            'learner = astrarl.make("mlx_grpo_routing",\n'
            '    save_dir="/Users/kewang/finetune/adapters/astra_facade_iter0",\n'
            ')\n',
            encoding="utf-8",
        )
        monkeypatch.setattr(
            "backend.sandbox.manager.settings.data_path", str(tmp_path)
        )
        mgr = _make_manager()
        with patch("backend.sandbox.manager.settings.sandbox_host", "mac-mini.local"), \
             patch("backend.sandbox.manager.subprocess.run") as mock_run:
            mock_run.side_effect = [
                MagicMock(stdout="alive\n"),
                MagicMock(stdout="100\n"),
            ]
            outcome = mgr.recover(
                "facade-mission", subprocess_pid=None, container_id=None, remote_pid=99,
            )
        assert outcome == "reattached"
        sb = mgr._sandboxes["facade-mission"]
        assert sb.config.remote_checkpoint_dir == (
            "/Users/kewang/finetune/adapters/astra_facade_iter0"
        )

    def test_returns_dead_when_remote_process_gone(self):
        mgr = _make_manager()
        with patch("backend.sandbox.manager.settings.sandbox_host", "mac-mini.local"), \
             patch("backend.sandbox.manager.subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(stdout="dead\n", stderr="", returncode=0)
            outcome = mgr.recover("test-mission", subprocess_pid=None, container_id=None, remote_pid=14516)

        assert outcome == "dead"
        assert "test-mission" not in mgr._sandboxes

    def test_returns_unreachable_when_ssh_fails(self):
        """No route to host / empty stdout must NOT look like a dead trainer."""
        import subprocess as sp
        mgr = _make_manager()
        with patch("backend.sandbox.manager.settings.sandbox_host", "mac-mini.local"), \
             patch("backend.sandbox.manager.subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(
                stdout="", stderr="ssh: connect to host mac-mini.local port 22: No route to host\n",
                returncode=255,
            )
            outcome = mgr.recover("test-mission", subprocess_pid=None, container_id=None, remote_pid=14516)
        assert outcome == "unreachable"
        assert "test-mission" not in mgr._sandboxes

    def test_returns_unreachable_on_ssh_timeout(self):
        import subprocess as sp
        mgr = _make_manager()
        with patch("backend.sandbox.manager.settings.sandbox_host", "mac-mini.local"), \
             patch("backend.sandbox.manager.subprocess.run", side_effect=sp.TimeoutExpired(cmd="ssh", timeout=20)):
            outcome = mgr.recover("test-mission", subprocess_pid=None, container_id=None, remote_pid=14516)
        assert outcome == "unreachable"

    def test_returns_dead_when_sandbox_host_unconfigured(self):
        """Can't verify a remote pid with no host configured — must not assume alive."""
        mgr = _make_manager()
        with patch("backend.sandbox.manager.settings.sandbox_host", ""):
            outcome = mgr.recover("test-mission", subprocess_pid=None, container_id=None, remote_pid=14516)
        assert outcome == "dead"

    def test_reattach_syncs_tail_offset_to_current_remote_log_size(self):
        """Reattaching mid-run must not re-tail the entire historical remote
        log as if it were new output — that would re-emit every already-seen
        pass_rate/loss event in one burst. The tail offset must be seeded to
        the remote log's current size before any tail_new_output() call."""
        mgr = _make_manager()
        with patch("backend.sandbox.manager.settings.sandbox_host", "mac-mini.local"), \
             patch("backend.sandbox.manager.subprocess.run") as mock_run:
            mock_run.side_effect = [
                MagicMock(stdout="alive\n"),    # kill -0 liveness check
                MagicMock(stdout="4096\n"),     # wc -c remote log size
            ]
            mgr.recover("test-mission", subprocess_pid=None, container_id=None, remote_pid=14516)

        sandbox = mgr._sandboxes.get("test-mission")
        assert sandbox._tail_offset == 4096

    def test_reattached_sandbox_terminate_kills_the_real_remote_pid(self):
        """Confirms the reattached SSHSandbox's terminate() targets the actual
        training pid (post os.execv fix) — not an orphan-prone wrapper pid."""
        mgr = _make_manager()
        with patch("backend.sandbox.manager.settings.sandbox_host", "mac-mini.local"), \
             patch("backend.sandbox.manager.subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(stdout="alive\n")
            mgr.recover("test-mission", subprocess_pid=None, container_id=None, remote_pid=14516)

        with patch("backend.sandbox.ssh_sandbox.subprocess.run") as mock_ssh_run:
            mgr.terminate("test-mission")

        kill_call = mock_ssh_run.call_args_list[0].args[0]
        assert "kill -TERM 14516" in kill_call[2]


# ── SandboxManager.launch — kills existing sandbox first ─────────────────────

class TestLaunchKillsExisting:
    def test_launch_terminates_alive_existing_sandbox(self, tmp_path):
        """If a sandbox is already registered and alive, launch() must kill it first."""
        mgr = _make_manager()

        # Plant a fake live sandbox
        stale = MagicMock(spec=SubprocessSandbox)
        stale.is_alive.return_value = True
        mgr._sandboxes["test-mission"] = stale

        # Mock the actual launch so we don't spawn a real process
        new_sandbox = MagicMock(spec=SubprocessSandbox)
        new_sandbox.get_sandbox_id.return_value = "9999"

        script = tmp_path / "train.py"
        script.write_text("pass")

        with patch("backend.sandbox.manager.SubprocessSandbox", return_value=new_sandbox), \
             patch("backend.sandbox.manager.os.makedirs"):
            mgr.launch("test-mission", str(script))

        stale.terminate.assert_called_once()

    def test_launch_skips_terminate_when_existing_sandbox_dead(self, tmp_path):
        """Dead sandbox is evicted without calling terminate()."""
        mgr = _make_manager()

        stale = MagicMock(spec=SubprocessSandbox)
        stale.is_alive.return_value = False
        mgr._sandboxes["test-mission"] = stale

        new_sandbox = MagicMock(spec=SubprocessSandbox)
        new_sandbox.get_sandbox_id.return_value = "9999"

        script = tmp_path / "train.py"
        script.write_text("pass")

        with patch("backend.sandbox.manager.SubprocessSandbox", return_value=new_sandbox), \
             patch("backend.sandbox.manager.os.makedirs"):
            mgr.launch("test-mission", str(script))

        stale.terminate.assert_not_called()


# ── SandboxManager.launch — fine-tune task types pinned to Mac Mini ──────────

class TestFinetuneRemoteDispatch:
    def test_dpo_raises_when_sandbox_host_not_configured(self, tmp_path):
        """dpo/grpo must hard-fail, not silently fall back to a local backend."""
        mgr = _make_manager()
        script = tmp_path / "train.py"
        script.write_text("pass")

        with patch("backend.sandbox.manager.settings.sandbox_host", ""):
            with pytest.raises(RuntimeError, match="sandbox_host"):
                mgr.launch("test-mission", str(script), task_type="dpo")

    def test_grpo_raises_when_sandbox_host_not_configured(self, tmp_path):
        mgr = _make_manager()
        script = tmp_path / "train.py"
        script.write_text("pass")

        with patch("backend.sandbox.manager.settings.sandbox_host", ""):
            with pytest.raises(RuntimeError, match="sandbox_host"):
                mgr.launch("test-mission", str(script), task_type="grpo")

    def test_distill_raises_when_sandbox_host_not_configured(self, tmp_path):
        mgr = _make_manager()
        script = tmp_path / "train.py"
        script.write_text("pass")

        with patch("backend.sandbox.manager.settings.sandbox_host", ""):
            with pytest.raises(RuntimeError, match="sandbox_host"):
                mgr.launch("test-mission", str(script), task_type="distill")

    def test_distill_forces_ssh_backend_when_sandbox_host_configured(self, tmp_path):
        mgr = _make_manager()
        script = tmp_path / "train.py"
        script.write_text("pass")

        new_sandbox = MagicMock()
        new_sandbox.get_sandbox_id.return_value = None

        with patch("backend.sandbox.manager.settings.sandbox_host", "mac-mini.local"), \
             patch("backend.sandbox.manager.settings.sandbox_data_path", "/tmp/astra"), \
             patch("backend.sandbox.manager.SSHSandbox", return_value=new_sandbox) as mock_ssh, \
             patch("backend.sandbox.manager.os.makedirs"):
            mgr.launch("test-mission", str(script), task_type="distill")

        mock_ssh.assert_called_once()
        new_sandbox.launch.assert_called_once()

    def test_opd_raises_when_sandbox_host_not_configured(self, tmp_path):
        mgr = _make_manager()
        script = tmp_path / "train.py"
        script.write_text("pass")

        with patch("backend.sandbox.manager.settings.sandbox_host", ""):
            with pytest.raises(RuntimeError, match="sandbox_host"):
                mgr.launch("test-mission", str(script), task_type="opd")

    def test_opd_forces_ssh_backend_when_sandbox_host_configured(self, tmp_path):
        mgr = _make_manager()
        script = tmp_path / "train.py"
        script.write_text("pass")

        new_sandbox = MagicMock()
        new_sandbox.get_sandbox_id.return_value = None

        with patch("backend.sandbox.manager.settings.sandbox_host", "mac-mini.local"), \
             patch("backend.sandbox.manager.settings.sandbox_data_path", "/tmp/astra"), \
             patch("backend.sandbox.manager.SSHSandbox", return_value=new_sandbox) as mock_ssh, \
             patch("backend.sandbox.manager.os.makedirs"):
            mgr.launch("test-mission", str(script), task_type="opd")

        mock_ssh.assert_called_once()
        new_sandbox.launch.assert_called_once()

    def test_dpo_forces_ssh_backend_when_sandbox_host_configured(self, tmp_path):
        mgr = _make_manager()
        script = tmp_path / "train.py"
        script.write_text("pass")

        new_sandbox = MagicMock()
        new_sandbox.get_sandbox_id.return_value = None

        with patch("backend.sandbox.manager.settings.sandbox_host", "mac-mini.local"), \
             patch("backend.sandbox.manager.settings.sandbox_data_path", "/tmp/astra"), \
             patch("backend.sandbox.manager.SSHSandbox", return_value=new_sandbox) as mock_ssh, \
             patch("backend.sandbox.manager.os.makedirs"):
            mgr.launch("test-mission", str(script), task_type="dpo")

        mock_ssh.assert_called_once()
        new_sandbox.launch.assert_called_once()

    def test_sft_forces_ssh_backend_when_sandbox_host_configured(self, tmp_path):
        mgr = _make_manager()
        script = tmp_path / "train.py"
        script.write_text("pass")

        new_sandbox = MagicMock()
        new_sandbox.get_sandbox_id.return_value = None

        with patch("backend.sandbox.manager.settings.sandbox_host", "mac-mini.local"), \
             patch("backend.sandbox.manager.settings.sandbox_data_path", "/tmp/astra"), \
             patch("backend.sandbox.manager.SSHSandbox", return_value=new_sandbox) as mock_ssh, \
             patch("backend.sandbox.manager.os.makedirs"):
            mgr.launch("test-sft-mission", str(script), task_type="sft")

        mock_ssh.assert_called_once()
        new_sandbox.launch.assert_called_once()

    def test_rl_task_type_unaffected_by_finetune_check(self, tmp_path):
        """Non-finetune task types must not trigger the sandbox_host requirement."""
        mgr = _make_manager()
        script = tmp_path / "train.py"
        script.write_text("pass")

        new_sandbox = MagicMock()
        new_sandbox.get_sandbox_id.return_value = "9999"

        with patch("backend.sandbox.manager.settings.sandbox_host", ""), \
             patch("backend.sandbox.manager.SubprocessSandbox", return_value=new_sandbox), \
             patch("backend.sandbox.manager.os.makedirs"):
            mgr.launch("test-mission", str(script), task_type="rl")   # must not raise

    def test_tail_new_output_returns_none_when_no_sandbox(self):
        mgr = _make_manager()
        assert mgr.tail_new_output("nonexistent-mission") is None

    def test_tail_new_output_returns_none_when_backend_unsupported(self):
        """SubprocessSandbox has no tail_new_output — must not raise."""
        mgr = _make_manager()
        mgr._sandboxes["test-mission"] = MagicMock(spec=SubprocessSandbox)
        assert mgr.tail_new_output("test-mission") is None

    def test_tail_new_output_delegates_to_ssh_sandbox(self):
        mgr = _make_manager()
        ssh_sandbox = MagicMock()
        ssh_sandbox.tail_new_output.return_value = "Pass rate: 80.0% (16/20)\n"
        mgr._sandboxes["test-mission"] = ssh_sandbox

        result = mgr.tail_new_output("test-mission")

        assert result == "Pass rate: 80.0% (16/20)\n"
        ssh_sandbox.tail_new_output.assert_called_once()

    def test_get_sandbox_id_returns_none_when_no_sandbox(self):
        mgr = _make_manager()
        assert mgr.get_sandbox_id("nonexistent-mission") is None

    def test_get_sandbox_id_delegates_to_sandbox(self):
        """Used for display/logging (e.g. 'remote_pid=14515' for SSH-dispatched
        missions), not for the Mission Store's subprocess_pid field."""
        mgr = _make_manager()
        ssh_sandbox = MagicMock()
        ssh_sandbox.get_sandbox_id.return_value = "14515"
        mgr._sandboxes["test-mission"] = ssh_sandbox

        result = mgr.get_sandbox_id("test-mission")

        assert result == "14515"
        ssh_sandbox.get_sandbox_id.assert_called_once()

    def test_launch_with_no_task_type_unaffected(self, tmp_path):
        """Backward compatibility: omitting task_type must not raise or change behavior."""
        mgr = _make_manager()
        script = tmp_path / "train.py"
        script.write_text("pass")

        new_sandbox = MagicMock()
        new_sandbox.get_sandbox_id.return_value = "9999"

        with patch("backend.sandbox.manager.settings.sandbox_host", ""), \
             patch("backend.sandbox.manager.SubprocessSandbox", return_value=new_sandbox), \
             patch("backend.sandbox.manager.os.makedirs"):
            mgr.launch("test-mission", str(script))   # no task_type kwarg at all


# ── SandboxManager.node_status ────────────────────────────────────────────────

class TestNodeStatus:
    def test_local_only_when_no_sandbox_host_configured(self):
        mgr = _make_manager()
        with patch("backend.sandbox.manager.settings.sandbox_host", ""), \
             patch.object(mgr, "_local_free_gb", return_value=10.0), \
             patch.object(mgr, "_local_external_jobs", return_value=[]):
            nodes = mgr.node_status()
        assert [n["host"] for n in nodes] == ["local"]
        assert nodes[0]["is_local"] is True
        assert nodes[0]["alive"] is True
        assert nodes[0]["real_available_gb"] == 10.0
        assert nodes[0]["missions"] == []
        assert nodes[0]["external_jobs"] == []

    def test_remote_host_listed_even_when_idle(self):
        """The configured sandbox_host must appear even with zero active
        missions there, so the panel doesn't disappear when idle."""
        mgr = _make_manager()
        with patch("backend.sandbox.manager.settings.sandbox_host", "mac-mini.local"), \
             patch.object(mgr, "_local_free_gb", return_value=10.0), \
             patch.object(mgr, "_local_external_jobs", return_value=[]), \
             patch.object(mgr, "_remote_probe", return_value=(5.0, [])):
            nodes = mgr.node_status()
        hosts = {n["host"] for n in nodes}
        assert hosts == {"local", "mac-mini.local"}
        remote = next(n for n in nodes if n["host"] == "mac-mini.local")
        assert remote["is_local"] is False
        assert remote["alive"] is True   # reachable (vm_stat succeeded) despite no missions
        assert remote["missions"] == []
        assert remote["external_jobs"] == []

    def test_groups_active_missions_by_host(self):
        mgr = _make_manager()
        local_sandbox = MagicMock()
        local_sandbox.host = "local"
        local_sandbox.is_alive.return_value = True
        local_sandbox.get_sandbox_id.return_value = "111"
        remote_sandbox = MagicMock()
        remote_sandbox.host = "mac-mini.local"
        remote_sandbox.is_alive.return_value = True
        remote_sandbox.get_sandbox_id.return_value = "222"
        mgr._sandboxes["mission-a"] = local_sandbox
        mgr._sandboxes["mission-b"] = remote_sandbox

        ext_job = {
            "pid": "999",
            "script": "rlcd.py",
            "model": "mlx-community/gemma-4-e2b-it-4bit",
            "adapter_out": "ensemble_rlcd_gemma4_e2b_v2",
            "elapsed": "04:12",
            "command": "python rlcd.py --model mlx-community/gemma-4-e2b-it-4bit --save-dir adapters/ensemble_rlcd_gemma4_e2b_v2",
        }
        with patch("backend.sandbox.manager.settings.sandbox_host", "mac-mini.local"), \
             patch.object(mgr, "_local_free_gb", return_value=10.0), \
             patch.object(mgr, "_local_external_jobs", return_value=[]), \
             patch.object(mgr, "_remote_probe", return_value=(5.0, [ext_job])) as mock_probe:
            nodes = mgr.node_status()

        mock_probe.assert_called_once_with("mac-mini.local", {"222"})
        local = next(n for n in nodes if n["host"] == "local")
        remote = next(n for n in nodes if n["host"] == "mac-mini.local")
        assert local["missions"] == [{"mission_id": "mission-a", "sandbox_id": "111"}]
        assert remote["missions"] == [{"mission_id": "mission-b", "sandbox_id": "222"}]
        assert remote["external_jobs"] == [ext_job]

    def test_remote_node_not_alive_when_mission_process_dead(self):
        mgr = _make_manager()
        dead_sandbox = MagicMock()
        dead_sandbox.host = "mac-mini.local"
        dead_sandbox.is_alive.return_value = False
        dead_sandbox.get_sandbox_id.return_value = "222"
        mgr._sandboxes["mission-b"] = dead_sandbox

        with patch("backend.sandbox.manager.settings.sandbox_host", "mac-mini.local"), \
             patch.object(mgr, "_local_free_gb", return_value=10.0), \
             patch.object(mgr, "_local_external_jobs", return_value=[]), \
             patch.object(mgr, "_remote_probe", return_value=(5.0, [])):
            nodes = mgr.node_status()

        remote = next(n for n in nodes if n["host"] == "mac-mini.local")
        assert remote["alive"] is False

    def test_remote_free_gb_returns_none_on_ssh_failure(self):
        """Mirrors SSHSandbox.is_alive()'s fail-safe convention: a transient SSH
        blip must read as unknown, never as 0 GB free."""
        mgr = _make_manager()
        with patch("backend.sandbox.manager.subprocess.run", side_effect=OSError("no route to host")):
            assert mgr._remote_free_gb("mac-mini.local") is None

    def test_remote_free_gb_parses_vm_stat(self):
        mgr = _make_manager()
        vm_stat_output = (
            "Mach Virtual Memory Statistics: (page size of 4096 bytes)\n"
            "Pages free:                   100000.\n"
            "Pages inactive:                50000.\n"
            "Pages active:                 200000.\n"
        )
        with patch(
            "backend.sandbox.manager.subprocess.run",
            return_value=MagicMock(returncode=0, stdout=vm_stat_output),
        ):
            result = mgr._remote_free_gb("mac-mini.local")
        expected = (150000 * 4096) / (1024 ** 3)
        assert result == pytest.approx(expected)

    def test_parse_external_jobs_detects_trainers_and_ignores_servers(self):
        from backend.sandbox.manager import _parse_external_jobs

        ps_out = "\n".join([
            "10996 14:20:10 /Users/kewang/finetune-env/bin/python /Users/kewang/finetune-env/bin/mlx_lm.server --model mlx-community/gemma-3-1b-it-4bit --port 8081",
            "11006 14:20:10 /Users/kewang/finetune-env/bin/python /Users/kewang/finetune/serve_adapter.py --model mlx-community/gemma-3-1b-it-4bit --adapter-path /Users/kewang/finetune/adapters/astra_c7b78b5d_iter0/best --port 8082",
            " 2771 15:00:00 /Applications/Ollama.app/Contents/Resources/ollama serve",
            "45790 02:10:00 /Users/kewang/.venv/bin/python -m backend.agent.inference.mlx_worker",
            "20001 03:45 /Users/kewang/finetune-env/bin/python /Users/kewang/finetune/rlcd.py --model mlx-community/gemma-4-e2b-it-4bit --save-dir /Users/kewang/finetune/adapters/ensemble_rlcd_gemma4_e2b_v2",
            "20002 01:12 /Users/kewang/finetune-env/bin/python -m mlx_lm.lora --model mlx-community/gemma-4-e2b-it-4bit --adapter-path /Users/kewang/finetune/adapters/exp_v1/best",
            "20003 00:30 /Users/kewang/finetune-env/bin/python -m astrarl.cli grpo --model mlx-community/gemma-3-1b-it-4bit --save-dir /Users/kewang/finetune/adapters/astra_c0674958_iter0",
            "20004 00:15 /Users/kewang/finetune-env/bin/python sft.py --model=mlx-community/gemma-4-e2b-it-4bit --out-dir=/tmp/out_sft",
        ])
        # PID 20003 is already tracked by Astra
        jobs = _parse_external_jobs(ps_out, known_pids={"20003"})
        assert [j["pid"] for j in jobs] == ["20001", "20002", "20004"]

        assert jobs[0]["script"] == "rlcd.py"
        assert jobs[0]["model"] == "mlx-community/gemma-4-e2b-it-4bit"
        assert jobs[0]["adapter_out"] == "ensemble_rlcd_gemma4_e2b_v2"
        assert jobs[0]["elapsed"] == "03:45"

        assert jobs[1]["script"] == "mlx_lm.lora"
        assert jobs[1]["model"] == "mlx-community/gemma-4-e2b-it-4bit"
        assert jobs[1]["adapter_out"] == "exp_v1/best"

        assert jobs[2]["script"] == "sft.py"
        assert jobs[2]["adapter_out"] == "out_sft"

    def test_remote_probe_parses_vm_stat_and_ps_in_one_call(self):
        from backend.sandbox.manager import _PS_SENTINEL

        mgr = _make_manager()
        combined = (
            "Mach Virtual Memory Statistics: (page size of 4096 bytes)\n"
            "Pages free:                   100000.\n"
            "Pages inactive:                50000.\n"
            f"\n{_PS_SENTINEL}\n"
            "30001 05:10 /Users/kewang/finetune-env/bin/python /Users/kewang/finetune/sft.py "
            "--model mlx-community/gemma-4-e2b-it-4bit --save-dir /Users/kewang/finetune/adapters/test_sft\n"
        )
        with patch(
            "backend.sandbox.manager.subprocess.run",
            return_value=MagicMock(returncode=0, stdout=combined),
        ):
            free_gb, jobs = mgr._remote_probe("mac-mini-64.local", set())
        assert free_gb == pytest.approx((150000 * 4096) / (1024 ** 3))
        assert len(jobs) == 1
        assert jobs[0]["pid"] == "30001"
        assert jobs[0]["script"] == "sft.py"
        assert jobs[0]["adapter_out"] == "test_sft"

    def test_remote_probe_fails_safe_on_ssh_error(self):
        mgr = _make_manager()
        with patch("backend.sandbox.manager.subprocess.run", side_effect=OSError("unreachable")):
            free_gb, jobs = mgr._remote_probe("mac-mini-64.local", set())
        assert free_gb is None
        assert jobs == []
