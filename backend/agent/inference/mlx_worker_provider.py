"""
Crash-isolated MLX provider.

Same contract as ``MLXProvider`` but the model lives in a child process
(``mlx_worker.py``). A Metal out-of-memory abort kills only the worker; this
class respawns it and retries, so the backend and every mission loop survive.
See ``mlx_worker.py`` for the incident history.
"""
from __future__ import annotations

import asyncio
import collections
import json
import os
import sys
from typing import Optional, Sequence

from backend.agent.inference.base import GenerationConfig, InferenceProvider, Message
from backend.agent.inference.metal_lock import get_metal_lock
from backend.agent.inference.mlx_provider import build_chat, extract_json
from backend.logging_config import get_logger

logger = get_logger(__name__)

_PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..")
)
_DEFAULT_WORKER_CMD = (sys.executable, "-m", "backend.agent.inference.mlx_worker")
# Pipe line limit: a single generate response can be many KB.
_STREAM_LIMIT = 32 * 1024 * 1024


class MLXWorkerCrashed(RuntimeError):
    """The worker process died (or hung) while serving a request."""


class MLXWorkerProvider(InferenceProvider):
    #: ModelManager checks ``is True`` to skip in-process Metal calls.
    isolated = True

    def __init__(
        self,
        model_id: str = "mlx-community/Meta-Llama-3.1-8B-Instruct-4bit",
        *,
        worker_cmd: Optional[Sequence[str]] = None,
        request_timeout: float = 900.0,
        load_timeout: float = 600.0,
        max_restarts: int = 2,
        backoff_s: Sequence[float] = (5.0, 15.0),
    ) -> None:
        self._model_id = model_id
        self._worker_cmd = tuple(worker_cmd) if worker_cmd else _DEFAULT_WORKER_CMD
        self._request_timeout = request_timeout
        self._load_timeout = load_timeout
        self._max_restarts = max_restarts
        self._backoff_s = tuple(backoff_s) or (0.0,)
        self._proc: Optional[asyncio.subprocess.Process] = None
        self._loaded = False
        self._next_id = 0
        self._stderr_tail: collections.deque[str] = collections.deque(maxlen=40)
        self._stderr_task: Optional[asyncio.Task] = None
        self._lock: Optional[asyncio.Lock] = None
        self.crash_count = 0

    # ── InferenceProvider surface ─────────────────────────────────────────

    @property
    def model_id(self) -> str:
        return self._model_id

    def is_loaded(self) -> bool:
        return self._loaded and self._proc is not None and self._proc.returncode is None

    async def generate(
        self, messages: list[Message], config: Optional[GenerationConfig] = None,
    ) -> str:
        cfg = config or GenerationConfig()
        payload = {
            "op": "generate",
            "chat": build_chat(messages, cfg),
            "max_tokens": cfg.max_tokens,
            "temperature": cfg.temperature,
            "top_p": cfg.top_p,
        }
        attempts = self._max_restarts + 1
        last_err: Optional[MLXWorkerCrashed] = None
        for attempt in range(attempts):
            try:
                # Lock per attempt (not across backoff) so a crashed worker's
                # recovery never blocks the other provider's inference.
                async with get_metal_lock():
                    resp = await self._call(payload)
                text = resp.get("text", "")
                return extract_json(text) if cfg.json_schema else text
            except MLXWorkerCrashed as exc:
                last_err = exc
                self.crash_count += 1
                logger.warning(
                    "MLXWorkerProvider: worker crashed on %s (attempt %d/%d): %s",
                    self._model_id, attempt + 1, attempts, exc,
                )
                if attempt + 1 < attempts:
                    delay = self._backoff_s[min(attempt, len(self._backoff_s) - 1)]
                    await asyncio.sleep(delay)
        raise RuntimeError(
            f"MLX worker for {self._model_id} crashed {attempts} times in a row; "
            f"backend kept alive. Last error: {last_err}"
        )

    async def unload(self) -> None:
        """Stop the worker, which releases all of its GPU memory at once."""
        async with self._get_lock():
            await self._stop_locked(graceful=True)
        logger.info("MLXWorkerProvider: worker stopped, memory released: %s", self._model_id)

    async def clear_cache(self) -> None:
        """Ask a live worker to drop its Metal buffer cache (best effort)."""
        if self._proc is None or self._proc.returncode is not None:
            return
        try:
            async with get_metal_lock():
                await self._call({"op": "clear_cache"}, ensure_loaded=False)
        except Exception as exc:
            logger.warning("MLXWorkerProvider: clear_cache failed (ignored): %s", exc)

    # ── Process management ────────────────────────────────────────────────

    def _get_lock(self) -> asyncio.Lock:
        if self._lock is None:
            self._lock = asyncio.Lock()
        return self._lock

    async def _spawn_locked(self) -> None:
        self._loaded = False
        self._stderr_tail.clear()
        self._proc = await asyncio.create_subprocess_exec(
            *self._worker_cmd,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=_PROJECT_ROOT,
            limit=_STREAM_LIMIT,
        )
        self._stderr_task = asyncio.ensure_future(self._drain_stderr(self._proc))
        logger.info("MLXWorkerProvider: spawned worker pid=%s for %s", self._proc.pid, self._model_id)

    async def _drain_stderr(self, proc: asyncio.subprocess.Process) -> None:
        try:
            while proc.stderr is not None:
                line = await proc.stderr.readline()
                if not line:
                    return
                self._stderr_tail.append(line.decode(errors="replace").rstrip())
        except Exception:
            return

    async def _stop_locked(self, graceful: bool) -> None:
        proc, self._proc, self._loaded = self._proc, None, False
        if proc is None:
            return
        if proc.returncode is None:
            if graceful and proc.stdin is not None:
                try:
                    proc.stdin.write(b'{"op": "shutdown"}\n')
                    await proc.stdin.drain()
                    await asyncio.wait_for(proc.wait(), timeout=5.0)
                except Exception:
                    pass
            if proc.returncode is None:
                try:
                    proc.kill()
                except ProcessLookupError:
                    pass
                try:
                    await asyncio.wait_for(proc.wait(), timeout=5.0)
                except Exception:
                    pass
        if self._stderr_task is not None:
            self._stderr_task.cancel()
            self._stderr_task = None

    def _crash_detail(self, proc: Optional[asyncio.subprocess.Process]) -> str:
        rc = proc.returncode if proc is not None else None
        tail = " | ".join(list(self._stderr_tail)[-6:]) or "no stderr"
        return f"exit={rc}; {tail}"

    # ── Request plumbing ──────────────────────────────────────────────────

    async def _call(self, payload: dict, ensure_loaded: bool = True) -> dict:
        async with self._get_lock():
            if self._proc is None or self._proc.returncode is not None:
                await self._stop_locked(graceful=False)
                await self._spawn_locked()
            if ensure_loaded and not self._loaded:
                await self._request_locked(
                    {"op": "load", "model": self._model_id}, self._load_timeout,
                )
                self._loaded = True
            return await self._request_locked(payload, self._request_timeout)

    async def _request_locked(self, payload: dict, timeout: float) -> dict:
        proc = self._proc
        assert proc is not None and proc.stdin is not None and proc.stdout is not None
        self._next_id += 1
        req_id = self._next_id
        line = json.dumps({**payload, "id": req_id}) + "\n"
        try:
            proc.stdin.write(line.encode())
            await proc.stdin.drain()
            raw = await asyncio.wait_for(proc.stdout.readline(), timeout=timeout)
        except asyncio.TimeoutError:
            await self._stop_locked(graceful=False)
            raise MLXWorkerCrashed(f"no response within {timeout:.0f}s; worker killed")
        except (BrokenPipeError, ConnectionResetError):
            raw = b""
        except BaseException:
            # Cancelled (or anything unexpected) mid-request: the worker may still
            # be generating and its reply would desync the next call. A fresh
            # process is cheap to start, so discard this one.
            await self._stop_locked(graceful=False)
            raise
        if not raw:
            try:
                await asyncio.wait_for(proc.wait(), timeout=5.0)
            except Exception:
                pass
            # Let the stderr reader flush the last lines before we read the tail.
            await asyncio.sleep(0.05)
            detail = self._crash_detail(proc)
            await self._stop_locked(graceful=False)
            raise MLXWorkerCrashed(detail)
        resp = json.loads(raw)
        if resp.get("id") != req_id:
            await self._stop_locked(graceful=False)
            raise MLXWorkerCrashed(f"protocol desync (expected id {req_id}, got {resp.get('id')})")
        if not resp.get("ok"):
            raise RuntimeError(f"MLX worker error: {resp.get('error')}")
        return resp
