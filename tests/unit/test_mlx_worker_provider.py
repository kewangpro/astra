"""MLXWorkerProvider: a worker abort must not take the backend down.

Uses a fake worker speaking the real line-JSON protocol, so no MLX/Metal is needed.
"""
from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from backend.agent.inference.base import GenerationConfig, Message
from backend.agent.inference.mlx_provider import build_chat, extract_json
from backend.agent.inference.mlx_worker_provider import MLXWorkerProvider

FAKE_WORKER = textwrap.dedent(
    """
    import json, os, sys, time
    state = sys.argv[1]            # file holding how many generates may still crash
    proto = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)
    for raw in sys.stdin:
        req = json.loads(raw)
        op = req["op"]
        if op == "shutdown":
            proto.write(json.dumps({"id": req["id"], "ok": True}) + "\\n"); sys.exit(0)
        if op == "generate":
            left = int(open(state).read() or 0)
            if left > 0:
                open(state, "w").write(str(left - 1))
                sys.stderr.write("[METAL] Command buffer execution failed: Insufficient Memory\\n")
                sys.stderr.flush()
                os._exit(134)
            if req["chat"][-1]["content"] == "hang":
                time.sleep(60)
            if req["chat"][-1]["content"] == "boom":
                proto.write(json.dumps({"id": req["id"], "ok": False, "error": "ValueError: bad"}) + "\\n")
                continue
            proto.write(json.dumps({"id": req["id"], "ok": True,
                                    "text": "pid=%d echo=%s" % (os.getpid(), req["chat"][-1]["content"])}) + "\\n")
        else:
            proto.write(json.dumps({"id": req["id"], "ok": True}) + "\\n")
    """
)


def _provider(tmp_path: Path, crashes: int = 0, **kw) -> MLXWorkerProvider:
    script = tmp_path / "fake_worker.py"
    script.write_text(FAKE_WORKER)
    state = tmp_path / "crashes_left"
    state.write_text(str(crashes))
    kw.setdefault("backoff_s", (0.0,))
    return MLXWorkerProvider(
        model_id="fake/model",
        worker_cmd=[sys.executable, str(script), str(state)],
        **kw,
    )


@pytest.fixture(autouse=True)
def _fresh_metal_lock():
    # The shared lock binds to the first event loop that touches it.
    import backend.agent.inference.metal_lock as metal_lock_module
    metal_lock_module._METAL_LOCK = None
    yield
    metal_lock_module._METAL_LOCK = None


def _msgs(text: str) -> list[Message]:
    return [Message(role="user", content=text)]


@pytest.mark.asyncio
async def test_generate_round_trip_and_loaded_state(tmp_path):
    p = _provider(tmp_path)
    assert p.is_loaded() is False
    out = await p.generate(_msgs("hi"))
    assert out.endswith("echo=hi")
    assert p.is_loaded() is True
    await p.unload()
    assert p.is_loaded() is False


@pytest.mark.asyncio
async def test_worker_crash_is_retried_on_a_fresh_process(tmp_path):
    p = _provider(tmp_path, crashes=1)
    first_pid = None
    out = await p.generate(_msgs("again"))
    assert out.endswith("echo=again")
    assert p.crash_count == 1
    pid = int(out.split()[0].split("=")[1])
    assert pid != first_pid
    await p.unload()


@pytest.mark.asyncio
async def test_persistent_crash_raises_without_killing_caller(tmp_path):
    p = _provider(tmp_path, crashes=99, max_restarts=2)
    with pytest.raises(RuntimeError) as err:
        await p.generate(_msgs("x"))
    assert "crashed 3 times" in str(err.value)
    # Worker stderr (the Metal message) is surfaced for diagnosis.
    assert "Insufficient Memory" in str(err.value)
    assert p.crash_count == 3
    # The provider is still usable afterwards once the fault clears.
    (tmp_path / "crashes_left").write_text("0")
    assert (await p.generate(_msgs("ok"))).endswith("echo=ok")
    await p.unload()


@pytest.mark.asyncio
async def test_hung_worker_is_killed_and_reported(tmp_path):
    p = _provider(tmp_path, request_timeout=0.5, max_restarts=0)
    with pytest.raises(RuntimeError) as err:
        await p.generate(_msgs("hang"))
    assert "no response" in str(err.value)
    assert p.is_loaded() is False


@pytest.mark.asyncio
async def test_application_error_does_not_restart_worker(tmp_path):
    p = _provider(tmp_path)
    ok = await p.generate(_msgs("warm"))
    pid = ok.split()[0]
    with pytest.raises(RuntimeError, match="ValueError: bad"):
        await p.generate(_msgs("boom"))
    assert p.crash_count == 0
    assert (await p.generate(_msgs("after"))).split()[0] == pid
    await p.unload()


@pytest.mark.asyncio
async def test_cancellation_discards_worker_to_avoid_desync(tmp_path):
    p = _provider(tmp_path, request_timeout=30)
    await p.generate(_msgs("warm"))
    task = asyncio.ensure_future(p.generate(_msgs("hang")))
    await asyncio.sleep(0.3)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert p.is_loaded() is False
    # Next call gets a clean worker and a matching reply, not the stale one.
    assert (await p.generate(_msgs("fresh"))).endswith("echo=fresh")
    await p.unload()


@pytest.mark.asyncio
async def test_json_schema_response_is_extracted(tmp_path):
    p = _provider(tmp_path)
    cfg = GenerationConfig(json_schema={"type": "object"})
    out = await p.generate(_msgs('{"a": 1}'), cfg)
    # The fake echoes the prompt (including the schema hint), so only check that
    # extract_json ran: the "pid=… echo=" prefix is gone and it starts at "{".
    assert out.startswith('{"a": 1}') and not out.startswith("pid=")
    await p.unload()


@pytest.mark.asyncio
async def test_clear_cache_is_noop_without_worker_and_works_with_one(tmp_path):
    p = _provider(tmp_path)
    await p.clear_cache()  # no worker yet: must not spawn one
    assert p._proc is None
    await p.generate(_msgs("hi"))
    await p.clear_cache()
    assert p.is_loaded() is True
    await p.unload()


def test_build_chat_injects_schema_into_last_user_turn():
    cfg = GenerationConfig(json_schema={"type": "object"})
    chat = build_chat([Message("system", "s"), Message("user", "u")], cfg)
    assert chat[-1]["role"] == "user" and "valid JSON" in chat[-1]["content"]
    plain = build_chat([Message("user", "u")], GenerationConfig())
    assert plain == [{"role": "user", "content": "u"}]
    assert extract_json('```json\n{"k": 2}\n```') == '{"k": 2}'


@pytest.mark.asyncio
async def test_model_manager_gc_never_touches_metal_in_process(tmp_path):
    from unittest.mock import patch

    from backend.agent.model_manager import ModelManager

    p = _provider(tmp_path)
    await p.generate(_msgs("hi"))
    mm = ModelManager()
    mm.register("lead", p)
    with patch("backend.agent.inference.mlx_provider.is_metal_available") as probe:
        await mm._gc()
        probe.assert_not_called()  # in-process Metal path was skipped entirely
    await p.unload()


def test_orphaned_worker_exits_when_parent_pipe_closes(tmp_path):
    """If the backend is killed hard, stdin closes and the worker must exit
    (otherwise it would hold GPU memory forever)."""
    script = tmp_path / "fake_worker.py"
    script.write_text(FAKE_WORKER)
    state = tmp_path / "s"
    state.write_text("0")
    proc = subprocess.Popen(
        [sys.executable, str(script), str(state)],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    proc.stdin.close()
    assert proc.wait(timeout=10) == 0
