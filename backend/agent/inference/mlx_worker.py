"""
Out-of-process MLX inference worker.

Run as ``python -m backend.agent.inference.mlx_worker``. Speaks a line-delimited
JSON protocol over stdin/stdout so the backend never imports ``mlx`` or touches
Metal itself.

Why: a Metal "Insufficient Memory" command-buffer failure is an uncaught C++
exception (``libc++abi: terminating``), so no ``try/except`` can stop it from
aborting the process that hit it. Three real incidents killed the whole backend
(and every running mission loop) because the Lead Agent / code models ran
in-process. In a child process the same abort only kills this worker; the parent
(``MLXWorkerProvider``) sees EOF, respawns it, and retries.

Requests (one JSON object per line)::

    {"id": 1, "op": "load", "model": "mlx-community/..."}
    {"id": 2, "op": "generate", "chat": [...], "max_tokens": 512,
     "temperature": 0.2, "top_p": 0.95}
    {"id": 3, "op": "clear_cache"}
    {"id": 4, "op": "shutdown"}

Responses: ``{"id": n, "ok": true, ...}`` or ``{"id": n, "ok": false, "error": "..."}``.
"""
from __future__ import annotations

import json
import os
import sys
import traceback

# Bound the Metal buffer cache so a long-lived worker does not hold GBs of freed
# buffers that the rest of the machine (training subprocesses) needs.
_CACHE_LIMIT_BYTES = int(os.environ.get("ASTRA_MLX_CACHE_LIMIT_MB", "512")) * 1024 * 1024


def _clear_cache(mx) -> None:
    for fn in (getattr(mx, "clear_cache", None), getattr(getattr(mx, "metal", None), "clear_cache", None)):
        if fn is not None:
            fn()
            return


def _set_cache_limit(mx) -> None:
    for fn in (getattr(mx, "set_cache_limit", None), getattr(getattr(mx, "metal", None), "set_cache_limit", None)):
        if fn is not None:
            try:
                fn(_CACHE_LIMIT_BYTES)
            except Exception:
                pass
            return


def main() -> int:
    # Protocol channel is a private dup of stdout; anything the model libraries
    # print (progress bars, warnings) lands on stderr instead of corrupting it.
    proto = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)

    import mlx.core as mx
    import mlx_lm
    from mlx_lm.sample_utils import make_sampler

    _set_cache_limit(mx)
    model = tokenizer = None

    def reply(payload: dict) -> None:
        proto.write(json.dumps(payload) + "\n")
        proto.flush()

    for raw in sys.stdin:
        raw = raw.strip()
        if not raw:
            continue
        req_id = None
        try:
            req = json.loads(raw)
            req_id = req.get("id")
            op = req.get("op")
            if op == "shutdown":
                reply({"id": req_id, "ok": True})
                return 0
            if op == "load":
                model, tokenizer = mlx_lm.load(req["model"])
                reply({"id": req_id, "ok": True})
            elif op == "generate":
                if model is None:
                    raise RuntimeError("generate before load")
                prompt = tokenizer.apply_chat_template(
                    req["chat"], tokenize=False, add_generation_prompt=True,
                )
                sampler = make_sampler(
                    temp=float(req.get("temperature", 0.2)),
                    top_p=float(req.get("top_p", 0.95)),
                )
                text = mlx_lm.generate(
                    model, tokenizer, prompt=prompt,
                    max_tokens=int(req.get("max_tokens", 2048)),
                    sampler=sampler, verbose=False,
                )
                _clear_cache(mx)
                reply({"id": req_id, "ok": True, "text": text})
            elif op == "clear_cache":
                _clear_cache(mx)
                reply({"id": req_id, "ok": True})
            else:
                reply({"id": req_id, "ok": False, "error": f"unknown op {op!r}"})
        except Exception as exc:  # recoverable; the worker stays alive
            traceback.print_exc(file=sys.stderr)
            reply({"id": req_id, "ok": False, "error": f"{type(exc).__name__}: {exc}"})
    return 0


if __name__ == "__main__":
    sys.exit(main())
