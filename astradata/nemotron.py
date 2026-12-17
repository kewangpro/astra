"""Bounded NVIDIA Nemotron open-data materializers (MacBook/Mini-safe slices).

Never mirrors full multi-TB shards. Supports ``HF_TOKEN`` for gated subsets and
``_hf_placeholder`` hydration for NeMo Gym RL blends.
"""
from __future__ import annotations

import json
import os
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

from astradata.pretrain_corpus import (
    fetch_hf_rows,
    write_frozen_corpus,
)

# Bounded HF dataset specs: dataset_id -> (hf_id, config, split, kind)
# kind: pretrain | rlvr | sft
NEMOTRON_SPECS: Dict[str, Dict[str, Any]] = {
    "nemotron_cc_math": {
        "hf_id": "nvidia/Nemotron-CC-Math-v1",
        "config": "4plus",
        "split": "train",
        "kind": "pretrain",
        "default_max_docs": 200,
    },
    "nemotron_pretraining_code": {
        "hf_id": "nvidia/Nemotron-Pretraining-Code-v1",
        "config": "default",
        "split": "train",
        "kind": "pretrain",
        "default_max_docs": 200,
    },
    "nemotron_rl_math": {
        # v1 id is gone; v2 is the public replacement. The datasets-server
        # viewer for v2 is currently unreadable, so materialize from the
        # released JSONL when the rows API fails.
        "hf_id": "nvidia/Nemotron-RL-Math-v2",
        "config": "default",
        "split": "train",
        "kind": "rlvr",
        "default_max_docs": 256,
        "jsonl_path": "data/train.jsonl",
    },
    "nemotron_rl_instruction": {
        "hf_id": "nvidia/Nemotron-RL-Instruction-Following",
        "config": "default",
        "split": "train",
        "kind": "rlvr",
        "default_max_docs": 256,
    },
    "nemotron_post_training": {
        "hf_id": "nvidia/Nemotron-Post-Training-Dataset-v1",
        "config": "default",
        "split": "train",
        "kind": "sft",
        "default_max_docs": 256,
    },
}


def _hf_headers() -> Dict[str, str]:
    headers = {"User-Agent": "astra-nemotron/1.0"}
    token = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _default_json_fetcher(url: str, timeout: float = 45.0) -> dict:
    req = urllib.request.Request(url, headers=_hf_headers())
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def rows_from_jsonl_text(text: str) -> List[dict]:
    """Parse a released HF JSONL artifact into row dicts."""
    rows: List[dict] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except Exception:
            continue
        if isinstance(obj, dict):
            rows.append(obj)
    return rows


def fetch_hf_jsonl_rows(
    hf_id: str,
    jsonl_path: str,
    *,
    timeout: float = 120.0,
) -> List[dict]:
    """Download a public dataset JSONL when the datasets-server rows API fails."""
    rel = str(jsonl_path).lstrip("/")
    url = f"https://huggingface.co/datasets/{hf_id}/resolve/main/{rel}"
    req = urllib.request.Request(url, headers=_hf_headers())
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return rows_from_jsonl_text(resp.read().decode("utf-8"))


def hydrate_hf_placeholder(
    row: dict,
    *,
    fetcher: Optional[Callable[[str], dict]] = None,
) -> dict:
    """Expand ``_hf_placeholder`` / nested HF refs into plain fields when present.

    Supports both inline field dicts (``{"expected_answer": "..."}``) and
    external HF row pointers (``{"dataset": ..., "config": ..., "split": ...,
    "index": ...}``) when ``fetcher`` is supplied.
    """
    out = dict(row)
    placeholder = out.pop("_hf_placeholder", None) or out.pop("hf_placeholder", None)
    if not isinstance(placeholder, dict):
        return out
    resolved: dict = dict(placeholder)
    ext_ds = resolved.get("dataset") or resolved.get("hf_id")
    ext_idx = resolved.get("index", resolved.get("row_idx"))
    if ext_ds and ext_idx is not None and callable(fetcher):
        cfg = str(resolved.get("config") or "default")
        split = str(resolved.get("split") or "train")
        try:
            q = urllib.parse.urlencode({
                "dataset": str(ext_ds),
                "config": cfg,
                "split": split,
                "offset": int(ext_idx),
                "length": 1,
            })
            payload = fetcher(f"https://datasets-server.huggingface.co/rows?{q}")
            fetched_rows = payload.get("rows") or []
            if fetched_rows and isinstance(fetched_rows[0], dict):
                ext_row = fetched_rows[0].get("row")
                if isinstance(ext_row, dict):
                    resolved.update(ext_row)
        except Exception:
            pass
    # Shallow merge: placeholder supplies missing keys only.
    for k, v in resolved.items():
        if k in ("dataset", "hf_id", "config", "split", "index", "row_idx"):
            continue
        if k not in out or out[k] in (None, "", [], {}):
            out[k] = v
    return out


def row_to_pretrain_text(
    row: dict,
    *,
    fetcher: Optional[Callable[[str], dict]] = None,
) -> Optional[str]:
    row = hydrate_hf_placeholder(row, fetcher=fetcher)
    for key in ("text", "content", "document", "code", "problem"):
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    q = row.get("question") or row.get("prompt")
    a = row.get("answer") or row.get("solution") or row.get("expected_answer")
    if isinstance(q, str) and isinstance(a, str) and q.strip() and a.strip():
        return f"Problem: {q.strip()}\n\nSolution:\n{a.strip()}"
    return None


def row_to_rlvr(
    row: dict,
    *,
    fetcher: Optional[Callable[[str], dict]] = None,
) -> Optional[dict]:
    """Map a Nemotron RL row → ``{question, expected_answer, verifier}``."""
    row = hydrate_hf_placeholder(row, fetcher=fetcher)
    q = row.get("question") or row.get("prompt") or row.get("query")
    a = (
        row.get("expected_answer")
        or row.get("answer")
        or row.get("solution")
        or row.get("label")
    )
    if not isinstance(q, str) or not q.strip():
        return None
    if not isinstance(a, str) or not a.strip():
        # Some IF tasks store the gold in ``ground_truth`` / ``reference``.
        a = row.get("ground_truth") or row.get("reference") or ""
    if not isinstance(a, str) or not a.strip():
        return None
    verifier = row.get("verifier") or row.get("verifier_tags") or row.get("tags") or "exact_match"
    if isinstance(verifier, (list, tuple)):
        verifier = ",".join(str(x) for x in verifier)
    return {
        "id": str(row.get("id") or row.get("problem_id") or ""),
        "question": q.strip(),
        "expected_answer": a.strip(),
        "verifier": str(verifier),
        "prompt": q.strip(),
    }


def row_to_sft(
    row: dict,
    *,
    fetcher: Optional[Callable[[str], dict]] = None,
) -> Optional[dict]:
    """Map post-training row → chat ``{messages}`` or prompt/completion."""
    row = hydrate_hf_placeholder(row, fetcher=fetcher)
    messages = row.get("messages")
    if isinstance(messages, list) and messages:
        return {"messages": messages}
    prompt = row.get("prompt") or row.get("input") or row.get("question")
    completion = (
        row.get("completion")
        or row.get("output")
        or row.get("response")
        or row.get("answer")
    )
    if isinstance(prompt, str) and isinstance(completion, str) and prompt.strip() and completion.strip():
        return {
            "messages": [
                {"role": "user", "content": prompt.strip()},
                {"role": "assistant", "content": completion.strip()},
            ]
        }
    return None


def materialize_nemotron_slice(
    rev_root: Path,
    *,
    dataset_id: str,
    rev: int = 1,
    max_docs: Optional[int] = None,
    config: Optional[str] = None,
    fetcher: Optional[Callable[[str], dict]] = None,
    rows: Optional[Sequence[dict]] = None,
) -> Dict[str, Any]:
    """Materialize a bounded Nemotron slice under ``rev_root``.

    Writes ``corpus.jsonl`` for pretrain kinds, ``rlvr.jsonl`` for RLVR, and
    ``sft.jsonl`` for post-training SFT replay mixes. Never writes a poisoned
    0-doc ``meta.json`` on HF fetch failure so retries work once ``HF_TOKEN``
    is configured.
    """
    spec = NEMOTRON_SPECS.get(dataset_id)
    if spec is None:
        raise ValueError(
            f"unknown Nemotron dataset_id {dataset_id!r}; "
            f"known: {sorted(NEMOTRON_SPECS)}"
        )
    kind = str(spec["kind"])
    cfg = str(config or spec["config"])
    cap = int(max_docs if max_docs is not None else spec["default_max_docs"])
    fetch = fetcher or _default_json_fetcher

    if rows is None:
        try:
            rows = fetch_hf_rows(
                str(spec["hf_id"]),
                cfg,
                str(spec["split"]),
                max_rows=cap,
                fetcher=fetch,
            )
        except Exception as exc:
            jsonl_path = str(spec.get("jsonl_path") or "").strip()
            if jsonl_path and fetcher is None:
                try:
                    rows = fetch_hf_jsonl_rows(str(spec["hf_id"]), jsonl_path)
                except Exception as jsonl_exc:
                    has_tok = bool(
                        os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
                    )
                    hint = "" if has_tok else " (set HF_TOKEN for gated nvidia/* HF datasets)"
                    raise RuntimeError(
                        f"failed to fetch {spec['hf_id']} ({cfg}:{spec['split']}){hint}: "
                        f"{exc}; jsonl fallback failed: {jsonl_exc}"
                    ) from jsonl_exc
            else:
                has_tok = bool(
                    os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
                )
                hint = "" if has_tok else " (set HF_TOKEN for gated nvidia/* HF datasets)"
                raise RuntimeError(
                    f"failed to fetch {spec['hf_id']} ({cfg}:{spec['split']}){hint}: {exc}"
                ) from exc

    source_desc = f"hf:{spec['hf_id']}/{cfg}:{spec['split']}"

    if kind == "pretrain":
        texts = [
            t for r in rows
            if (t := row_to_pretrain_text(r, fetcher=fetcher)) is not None
        ][:cap]
        return write_frozen_corpus(
            rev_root,
            dataset_id=dataset_id,
            rev=rev,
            texts=texts,
            source_desc=source_desc,
            extra_meta={"kind": "nemotron_pretrain", "hf_id": spec["hf_id"], "config": cfg},
        )

    rev_root.mkdir(parents=True, exist_ok=True)
    if kind == "rlvr":
        out_rows = [
            r for row in rows
            if (r := row_to_rlvr(row, fetcher=fetcher)) is not None
        ][:cap]
        path = rev_root / "rlvr.jsonl"
        path.write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out_rows),
            encoding="utf-8",
        )
        meta = {
            "dataset_id": dataset_id,
            "rev": int(rev),
            "kind": "nemotron_rlvr",
            "n_docs": len(out_rows),
            "source": source_desc,
            "content_hash": __import__("hashlib").sha256(path.read_bytes()).hexdigest(),
            "corpus_file": "rlvr.jsonl",
        }
        (rev_root / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return meta

    # sft
    out_rows = [
        r for row in rows
        if (r := row_to_sft(row, fetcher=fetcher)) is not None
    ][:cap]
    path = rev_root / "sft.jsonl"
    path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out_rows),
        encoding="utf-8",
    )
    meta = {
        "dataset_id": dataset_id,
        "rev": int(rev),
        "kind": "nemotron_sft",
        "n_docs": len(out_rows),
        "source": source_desc,
        "content_hash": __import__("hashlib").sha256(path.read_bytes()).hexdigest(),
        "corpus_file": "sft.jsonl",
    }
    (rev_root / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta
