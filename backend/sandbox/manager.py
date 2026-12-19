"""
SandboxManager — unified factory and lifecycle coordinator.

Auto-selects SubprocessSandbox on Apple Silicon (Metal GPU access requires
running on the host) and ContainerSandbox on cloud/CUDA targets.
"""
from __future__ import annotations

import os
import platform
import shlex
import subprocess
import time
from typing import Optional

import psutil

from backend.sandbox.base import SandboxConfig, SandboxStatus
from backend.sandbox.subprocess_sandbox import SubprocessSandbox
from backend.sandbox.container_sandbox import ContainerSandbox
from backend.sandbox.ssh_sandbox import SSHSandbox
from backend.config import settings
from backend.logging_config import get_logger

logger = get_logger(__name__)


_PS_SENTINEL = "---ASTRA_PS---"

# Long-lived servers / infra processes that must never show up as training jobs.
_EXTERNAL_EXCLUDE_MARKERS = (
    "serve_adapter.py",
    "mlx_lm.server",
    "ollama",
    "uvicorn",
    "next-server",
    "mlx_worker",
    "pytest",
)

# Known standalone training scripts (Ensemble finetune / generic trainers).
_EXTERNAL_TRAIN_SCRIPTS = frozenset({
    "sft.py",
    "rlcd.py",
    "grpo.py",
    "agrpo.py",
    "dpo.py",
    "distill.py",
    "rft.py",
    "opd.py",
    "star.py",
    "qu_grpo.py",
    "train_embedding.py",
    "train_reranker.py",
    "train_correction_classifier.py",
    "bare_eval.py",
})

# Module names invoked via `python -m <mod>`.
_EXTERNAL_TRAIN_MODULES = frozenset({
    "astrarl.cli",
    "astratune.cli",
    "astrapretrain.cli",
    "mlx_lm.lora",
})

_ADAPTER_OUT_FLAGS = ("--save-dir", "--adapter-path", "--out-dir", "--output-dir", "--adapter-file")


def _extract_flag(tokens: list[str], flags: tuple[str, ...]) -> Optional[str]:
    for i, tok in enumerate(tokens):
        for flag in flags:
            if tok == flag and i + 1 < len(tokens):
                val = tokens[i + 1].strip()
                if val and not val.startswith("-"):
                    return val
            elif tok.startswith(flag + "="):
                val = tok.split("=", 1)[1].strip()
                if val:
                    return val
    return None


def _short_adapter_name(path: Optional[str]) -> Optional[str]:
    if not path:
        return None
    cleaned = path.rstrip("/")
    base = os.path.basename(cleaned)
    if base == "best":
        parent = os.path.basename(os.path.dirname(cleaned))
        return f"{parent}/{base}" if parent else base
    return base or cleaned


def _match_training_command(tokens: list[str], raw_cmd: str) -> Optional[dict]:
    """Identify whether a process command line is an external training job.

    Returns parsed metadata dict (script, model, adapter_out, command) or None.
    """
    if not tokens:
        return None
    low_cmd = raw_cmd.lower()
    if any(marker in low_cmd for marker in _EXTERNAL_EXCLUDE_MARKERS):
        return None
    # Two-token `mlx_lm server` invocation
    for i, tok in enumerate(tokens[:-1]):
        if os.path.basename(tok) == "mlx_lm" and tokens[i + 1] == "server":
            return None

    matched_script: Optional[str] = None
    for i, tok in enumerate(tokens):
        base = os.path.basename(tok)
        if base in _EXTERNAL_TRAIN_SCRIPTS:
            matched_script = base
            break
        if tok == "-m" and i + 1 < len(tokens) and tokens[i + 1] in _EXTERNAL_TRAIN_MODULES:
            mod = tokens[i + 1]
            sub = tokens[i + 2] if i + 2 < len(tokens) and not tokens[i + 2].startswith("-") else None
            matched_script = f"{mod} {sub}" if sub and mod.endswith(".cli") else mod
            break
        if base == "mlx_lm" and i + 1 < len(tokens) and tokens[i + 1] == "lora":
            matched_script = "mlx_lm.lora"
            break

    if not matched_script:
        return None

    model = _extract_flag(tokens, ("--model",))
    adapter_out = _short_adapter_name(_extract_flag(tokens, _ADAPTER_OUT_FLAGS))
    return {
        "script": matched_script,
        "model": model[:120] if model else None,
        "adapter_out": adapter_out[:120] if adapter_out else None,
        "command": raw_cmd.strip()[:240],
    }


def _parse_vm_stat(stdout: str) -> Optional[float]:
    """Parse macOS `vm_stat` output into free + inactive GB."""
    page_size = 4096
    free_pages = 0
    matched = False
    for line in stdout.splitlines():
        if line.startswith("Pages free:") or line.startswith("Pages inactive:"):
            free_pages += int(line.split(":")[1].strip().rstrip("."))
            matched = True
    if not matched:
        return None
    return (free_pages * page_size) / (1024 ** 3)


def _parse_external_jobs(ps_output: str, known_pids: set[str]) -> list[dict]:
    """Parse `ps -eo pid=,etime=,command=` lines into read-only external jobs."""
    jobs: list[dict] = []
    for raw_line in ps_output.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split(None, 2)
        if len(parts) < 3:
            continue
        pid, elapsed, cmd = parts
        if not pid.isdigit() or pid in known_pids:
            continue
        try:
            tokens = shlex.split(cmd)
        except ValueError:
            tokens = cmd.split()
        meta = _match_training_command(tokens, cmd)
        if meta is None:
            continue
        jobs.append({
            "pid": pid,
            "elapsed": elapsed,
            **meta,
        })
    return jobs


def _format_elapsed(seconds: float) -> str:
    total = max(0, int(seconds))
    hours, rem = divmod(total, 3600)
    mins, secs = divmod(rem, 60)
    if hours:
        return f"{hours:02d}:{mins:02d}:{secs:02d}"
    return f"{mins:02d}:{secs:02d}"


def _detect_backend() -> str:
    """Default backend for missions that don't force a specific one.

    Deliberately does NOT check settings.sandbox_host — that setting now only
    controls where _FINETUNE_REMOTE_TASK_TYPES missions go (forced in launch()
    below). Making it the general default here would silently reroute RL/ml
    missions to the Mac Mini the moment sandbox_host is configured for
    fine-tuning, which is not what a non-empty sandbox_host should mean.
    """
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        return "subprocess"
    return "container"


# Fine-tune task types that wrap remote train facades living only on the
# Mac Mini — these always dispatch via SSH to settings.sandbox_host, never
# falling back to a local backend if it isn't configured.
# "prompt" trains nothing, but it still runs remotely: scoring a prompt variant
# means running the model over the eval set, which belongs on the Mini for the
# same memory reasons every other remote type does.
_FINETUNE_REMOTE_TASK_TYPES = {
    "dpo", "grpo", "agrpo", "distill", "rft", "opd", "rlcd", "prompt", "sft",
    "post-training", "star", "rpt", "cpt",
}


def parse_remote_checkpoint_dir_from_train_py(source: str) -> Optional[str]:
    """Extract Mini adapter save dir from a generated ``train.py``.

    Legacy execv wrappers pass ``"--save-dir", "/path/..."`` argv pairs.
    Canned astrarl/astratune facades use ``save_dir="/path/..."`` kwargs —
    recover used to miss those, so post-exit rsync pulled the empty
    ``/tmp/astra/missions/.../checkpoints/`` and the manifest
    ``checkpoints/best/`` artifact check failed after a real Mini save
    (GRPO smoke ``52f4fc8a``).
    """
    import re

    m = re.search(r'["\']--save-dir["\'],\s*["\']([^"\']+)["\']', source)
    if m:
        return m.group(1)
    m = re.search(r'\bsave_dir\s*=\s*["\']([^"\']+)["\']', source)
    if m:
        return m.group(1)
    return None



class GPUPool:
    """
    Tracks GPU assignment per mission.
    Picks the least-loaded GPU index for each new launch.
    gpu_count=0 means GPU pinning is disabled (single-GPU or CPU-only).
    """

    def __init__(self, gpu_count: int = 0) -> None:
        self._gpu_count = gpu_count
        self._assignments: dict[str, int] = {}   # mission_id → gpu_index

    def acquire(self, mission_id: str) -> Optional[int]:
        if self._gpu_count == 0:
            return None
        counts = [0] * self._gpu_count
        for idx in self._assignments.values():
            counts[idx] += 1
        chosen = counts.index(min(counts))
        self._assignments[mission_id] = chosen
        return chosen

    def release(self, mission_id: str) -> None:
        self._assignments.pop(mission_id, None)


class SandboxManager:
    """
    Manages the full lifecycle of training sandboxes:
    launch → monitor → terminate → recover.
    """

    def __init__(self) -> None:
        self.default_backend = _detect_backend()
        self._sandboxes: dict[str, SubprocessSandbox | ContainerSandbox] = {}
        self._gpu_pool = GPUPool(gpu_count=int(os.environ.get("ASTRA_GPU_COUNT", "0")))
        logger.info("SandboxManager initialized (default backend: %s)", self.default_backend)

    def _mission_data_dir(self, mission_id: str) -> str:
        path = os.path.abspath(os.path.join(settings.data_path, "missions", mission_id))
        os.makedirs(path, exist_ok=True)
        return path

    def launch(
        self,
        mission_id: str,
        script_path: str,
        *,
        env_vars: Optional[dict] = None,
        memory_limit_gb: float = 8.0,
        cpu_count: int = 4,
        gpu: bool = False,
        gpu_index: Optional[int] = None,
        image: str = ContainerSandbox.DEFAULT_IMAGE,
        backend: Optional[str] = None,
        task_type: Optional[str] = None,
        remote_checkpoint_dir: Optional[str] = None,
    ) -> tuple[Optional[int], Optional[str]]:
        """
        Launch a sandbox for the given mission.

        Returns (subprocess_pid, container_id) — one will be None depending
        on which backend is used. Store both in the Mission Store.

        remote_checkpoint_dir: for SSHSandbox, where to rsync checkpoints/adapters
        FROM on sync-back, if it differs from the default {remote_mission_dir}/checkpoints
        (e.g. dpo/grpo missions save under finetune_dir/adapters/ instead — see
        backend.agent.code_generator.finetune_checkpoint_dir).
        """
        if task_type in _FINETUNE_REMOTE_TASK_TYPES:
            if not settings.sandbox_host:
                raise RuntimeError(
                    f"{task_type} missions require settings.sandbox_host (Mac Mini) "
                    "to be configured — no local fallback for fine-tune task types"
                )
            backend = "ssh"
        backend = backend or self.default_backend
        data_dir = self._mission_data_dir(mission_id)
        assigned_gpu = gpu_index if gpu_index is not None else self._gpu_pool.acquire(mission_id)

        config = SandboxConfig(
            mission_id=mission_id,
            script_path=script_path,
            data_dir=data_dir,
            env_vars=env_vars or {},
            memory_limit_gb=memory_limit_gb,
            cpu_count=cpu_count,
            gpu=gpu,
            gpu_index=assigned_gpu,
            remote_checkpoint_dir=remote_checkpoint_dir,
        )

        if backend == "ssh":
            sandbox = SSHSandbox(
                config,
                host=settings.sandbox_host,
                remote_data_root=settings.sandbox_data_path,
            )
        elif backend == "subprocess":
            sandbox = SubprocessSandbox(config)
        else:
            sandbox = ContainerSandbox(config, image=image)

        # Kill any existing sandbox for this mission before registering the new one.
        # Guards against leaking processes when retrying after errors.
        existing = self._sandboxes.pop(mission_id, None)
        if existing and existing.is_alive():
            logger.warning("SandboxManager: terminating stale sandbox for mission=%s before new launch", mission_id)
            existing.terminate()

        sandbox.launch()
        self._sandboxes[mission_id] = sandbox

        pid = int(sandbox.get_sandbox_id()) if backend == "subprocess" else None
        container_id = sandbox.get_sandbox_id() if backend == "container" else None
        return pid, container_id

    def terminate(self, mission_id: str) -> None:
        sandbox = self._sandboxes.get(mission_id)
        if sandbox:
            sandbox.terminate()
            del self._sandboxes[mission_id]
        self._gpu_pool.release(mission_id)

    def is_alive(self, mission_id: str) -> bool:
        sandbox = self._sandboxes.get(mission_id)
        return sandbox.is_alive() if sandbox else False

    def get_sandbox_id(self, mission_id: str) -> Optional[str]:
        """The sandbox's own id (local pid, container id, or remote pid string) —
        for display/logging only. Distinct from the Mission Store's
        subprocess_pid, which recovery treats as a LOCAL pid via psutil; do not
        use this to populate that field for non-subprocess backends."""
        sandbox = self._sandboxes.get(mission_id)
        return sandbox.get_sandbox_id() if sandbox else None

    @staticmethod
    def _local_free_gb() -> Optional[float]:
        """Real local memory headroom via psutil — same call ModelManager.real_available_gb()
        uses internally; inlined here rather than importing ModelManager to avoid coupling
        the sandbox layer to the agent layer for a one-line psutil call."""
        try:
            return psutil.virtual_memory().available / (1024 ** 3)
        except Exception:
            return None

    @staticmethod
    def _remote_free_gb(host: str) -> Optional[float]:
        """Real remote memory headroom via a single SSH call to vm_stat (macOS).
        Same fail-safe convention as SSHSandbox.is_alive(): any connection/parse
        failure returns None (unknown), never 0 — a transient SSH blip must not
        read as "no memory free."""
        try:
            result = subprocess.run(
                ["ssh", host, "vm_stat"],
                capture_output=True, text=True, timeout=5,
            )
            if result.returncode != 0:
                return None
            return _parse_vm_stat(result.stdout)
        except Exception:
            return None

    @staticmethod
    def _remote_probe(host: str, known_pids: set[str]) -> tuple[Optional[float], list[dict]]:
        """Collect remote free memory and external training processes in one SSH call.

        Fails safe to (None, []) on any SSH or parse error.
        """
        cmd = f'vm_stat && printf "\\n{_PS_SENTINEL}\\n" && ps -eo pid=,etime=,command='
        try:
            result = subprocess.run(
                ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=3", host, cmd],
                capture_output=True, text=True, timeout=5,
            )
            if result.returncode != 0:
                return None, []
            if _PS_SENTINEL in result.stdout:
                vm_out, ps_out = result.stdout.split(_PS_SENTINEL, 1)
            else:
                vm_out, ps_out = result.stdout, ""
            return _parse_vm_stat(vm_out), _parse_external_jobs(ps_out, known_pids)
        except Exception:
            return None, []

    @staticmethod
    def _local_external_jobs(known_pids: set[str]) -> list[dict]:
        """Discover local training processes not owned by SandboxManager."""
        jobs: list[dict] = []
        now = time.time()
        try:
            for proc in psutil.process_iter(["pid", "cmdline", "create_time"]):
                info = proc.info
                pid = str(info.get("pid", ""))
                if not pid or pid in known_pids:
                    continue
                cmdline = info.get("cmdline") or []
                if not cmdline:
                    continue
                raw_cmd = " ".join(cmdline)
                meta = _match_training_command(list(cmdline), raw_cmd)
                if meta is None:
                    continue
                ct = info.get("create_time")
                elapsed = _format_elapsed(now - ct) if ct else None
                jobs.append({
                    "pid": pid,
                    "elapsed": elapsed,
                    **meta,
                })
        except Exception:
            return []
        return jobs

    def node_status(self) -> list[dict]:
        """Per-node summary (alive, missions running, real free memory, external jobs)
        for the Nodes panel — groups the existing self._sandboxes registry by
        sandbox.host instead of by mission. Always includes "local" and
        settings.sandbox_host (if configured) even with zero active missions,
        so the panel doesn't disappear when idle."""
        by_host: dict[str, list[str]] = {}
        for mission_id, sandbox in self._sandboxes.items():
            by_host.setdefault(sandbox.host, []).append(mission_id)

        known_hosts = {"local"}
        if settings.sandbox_host:
            known_hosts.add(settings.sandbox_host)
        known_hosts |= set(by_host.keys())

        nodes = []
        for host in sorted(known_hosts):
            mission_ids = by_host.get(host, [])
            known_pids = {
                str(sid)
                for mid in mission_ids
                if (sid := self._sandboxes[mid].get_sandbox_id()) is not None
            }
            if host == "local":
                free_gb = self._local_free_gb()
                external_jobs = self._local_external_jobs(known_pids)
            else:
                free_gb, external_jobs = self._remote_probe(host, known_pids)
            if mission_ids:
                # A mission actually running there is the strongest liveness signal.
                alive = any(self._sandboxes[mid].is_alive() for mid in mission_ids)
            else:
                # Idle host: no mission to check, so reachability is the best proxy —
                # local is trivially reachable; remote reuses the vm_stat call above
                # rather than paying for a second SSH round-trip just to ping it.
                alive = True if host == "local" else free_gb is not None
            nodes.append({
                "host": host,
                "is_local": host == "local",
                "alive": alive,
                "real_available_gb": free_gb,
                "missions": [
                    {"mission_id": mid, "sandbox_id": self._sandboxes[mid].get_sandbox_id()}
                    for mid in mission_ids
                ],
                "external_jobs": external_jobs,
            })
        return nodes

    def tail_new_output(self, mission_id: str) -> Optional[str]:
        """New log output since the last call, for backends that support live
        tailing without waiting for the sandbox to exit (currently SSHSandbox
        only). Returns None if there's no active sandbox or it doesn't support this."""
        sandbox = self._sandboxes.get(mission_id)
        if sandbox is None or not hasattr(sandbox, "tail_new_output"):
            return None
        return sandbox.tail_new_output()

    def read_full_log(self, mission_id: str) -> Optional[str]:
        """Full sandbox.log for flywheel event-stream catch-up (SSH only)."""
        sandbox = self._sandboxes.get(mission_id)
        if sandbox is None or not hasattr(sandbox, "read_full_log"):
            return None
        try:
            return sandbox.read_full_log()
        except Exception:
            return None

    def recover(
        self,
        mission_id: str,
        subprocess_pid: Optional[int],
        container_id: Optional[str],
        remote_pid: Optional[int] = None,
    ) -> str:
        """
        Called by the State Recovery Manager on boot for each interrupted mission.

        Returns:
            "reattached"   — sandbox is still running; telemetry will back-fill.
            "dead"         — sandbox is gone; caller should re-launch from checkpoint.
            "unreachable"  — SSH could not verify a remote_pid (host down / timeout);
                             caller must NOT clear remote_pid or treat as dead.

        remote_pid: for SSH-dispatched (dpo/grpo) missions — checked via SSH
        kill -0 against settings.sandbox_host, the same liveness semantics as
        the local subprocess_pid check below via psutil. Requires the wrapper
        script to os.execv into the training process (not subprocess.run/fork)
        so this pid IS the actual training process, not an orphan-prone parent.
        """
        if remote_pid is not None:
            if not settings.sandbox_host:
                logger.warning(
                    "Recovery: mission=%s has remote_pid=%d but sandbox_host is "
                    "unconfigured — cannot verify, treating as dead",
                    mission_id, remote_pid,
                )
                return "dead"
            try:
                result = subprocess.run(
                    ["ssh", "-o", "ConnectTimeout=8", "-o", "BatchMode=yes",
                     settings.sandbox_host,
                     f"kill -0 {remote_pid} 2>/dev/null && echo alive || echo dead"],
                    capture_output=True, text=True, timeout=20,
                )
            except (subprocess.TimeoutExpired, OSError) as exc:
                logger.warning(
                    "Recovery: SSH check failed for remote pid=%d on %s mission=%s "
                    "(%s) — unreachable (not dead)",
                    remote_pid, settings.sandbox_host, mission_id, exc,
                )
                return "unreachable"
            output = result.stdout.strip()
            if output == "alive":
                logger.info(
                    "Recovery: remote pid=%d still alive on %s for mission=%s — reattaching",
                    remote_pid, settings.sandbox_host, mission_id,
                )
                data_dir = self._mission_data_dir(mission_id)
                remote_ckpt_dir = None
                train_py = os.path.join(data_dir, "train.py")
                if os.path.exists(train_py):
                    try:
                        with open(train_py, "r") as f:
                            remote_ckpt_dir = parse_remote_checkpoint_dir_from_train_py(f.read())
                    except Exception:
                        pass
                config = SandboxConfig(
                    mission_id=mission_id,
                    script_path="",
                    data_dir=data_dir,
                    remote_checkpoint_dir=remote_ckpt_dir,
                )
                sandbox = SSHSandbox(config, host=settings.sandbox_host, remote_data_root=settings.sandbox_data_path)
                sandbox._remote_pid = remote_pid
                sandbox.status = SandboxStatus.RUNNING
                sandbox.sync_tail_offset_to_current()
                self._sandboxes[mission_id] = sandbox
                return "reattached"
            if output == "dead":
                logger.warning(
                    "Recovery: remote pid=%d gone on %s for mission=%s",
                    remote_pid, settings.sandbox_host, mission_id,
                )
                return "dead"
            # Non-zero SSH / empty stdout (No route to host, etc.) — same fail-safe
            # as SSHSandbox.is_alive(): do not treat host blips as a dead trainer.
            logger.warning(
                "Recovery: SSH inconclusive for remote pid=%d on %s mission=%s "
                "(stdout=%r stderr=%r rc=%s) — unreachable (not dead)",
                remote_pid, settings.sandbox_host, mission_id,
                result.stdout.strip(), result.stderr.strip(), result.returncode,
            )
            return "unreachable"

        if subprocess_pid is not None:
            if psutil.pid_exists(subprocess_pid):
                logger.info(
                    "Recovery: subprocess pid=%d still alive for mission=%s — reattaching",
                    subprocess_pid, mission_id,
                )
                # Reconstruct a minimal sandbox so terminate() works.
                # Store the pid so terminate() can kill it by pid (no Popen handle).
                data_dir = self._mission_data_dir(mission_id)
                config = SandboxConfig(
                    mission_id=mission_id,
                    script_path="",  # not needed for reattach
                    data_dir=data_dir,
                )
                sandbox = SubprocessSandbox(config)
                sandbox._reattach_pid = subprocess_pid
                sandbox.status = SandboxStatus.RUNNING
                self._sandboxes[mission_id] = sandbox
                return "reattached"
            else:
                logger.warning(
                    "Recovery: subprocess pid=%d gone for mission=%s",
                    subprocess_pid, mission_id,
                )
                return "dead"

        if container_id is not None:
            probe = ContainerSandbox(
                SandboxConfig(mission_id=mission_id, script_path="", data_dir="")
            )
            if probe.is_container_alive(container_id):
                logger.info(
                    "Recovery: container %s still running for mission=%s — reattaching",
                    container_id[:12], mission_id,
                )
                probe._container_id = container_id
                probe.status = SandboxStatus.RUNNING
                self._sandboxes[mission_id] = probe
                return "reattached"
            else:
                logger.warning(
                    "Recovery: container %s gone for mission=%s",
                    container_id[:12], mission_id,
                )
                return "dead"

        return "dead"

    def get_log_path(self, mission_id: str) -> str:
        return os.path.join(self._mission_data_dir(mission_id), "sandbox.log")


# Singleton — shared across the application
sandbox_manager = SandboxManager()
