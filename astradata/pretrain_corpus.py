"""Versioned pre-training corpus materializer for AstraData (``dataset_id@rev``).

Freezes raw ``{"text": ...}`` JSONL corpora under
``<data_root>/<dataset_id>/<rev>/corpus.jsonl`` with a SHA-256 content hash so
CPT (``mlx_cpt``) and RPT (``mlx_rpt``) runs are reproducible and never silently
fall back to smoke fixtures.

Built-in dataset IDs:
- ``rpt_gsm8k``: GSM8K math reasoning traces (``Problem: ... Solution: ...``)
- ``cpt_wikitext``: WikiText-2 raw encyclopedia articles
- ``pretrain_local`` (or any custom ``dataset_id`` with ``source_path=...``):
  local ``.jsonl`` / ``.txt`` / ``.md`` / ``.py`` file or directory.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

_DEFAULT_EXTENSIONS = (".md", ".txt", ".py", ".rst", ".jsonl")
_HF_ROWS_ENDPOINT = "https://datasets-server.huggingface.co/rows"

BUILTIN_HF_SPECS: Dict[str, Tuple[str, str, str]] = {
    "rpt_gsm8k": ("openai/gsm8k", "main", "train"),
    "cpt_wikitext": ("Salesforce/wikitext", "wikitext-2-raw-v1", "train"),
    # Bounded Nemotron pretrain slices (see astradata.nemotron for RLVR/SFT).
    "nemotron_cc_math": ("nvidia/Nemotron-CC-Math-v1", "4plus", "train"),
    "nemotron_pretraining_code": ("nvidia/Nemotron-Pretraining-Code-v1", "default", "train"),
}


def _extract_text_from_jsonl_row(rec: dict) -> Optional[str]:
    text = rec.get("text")
    if isinstance(text, str) and text.strip():
        return text.strip()
    q = rec.get("question")
    a = rec.get("answer")
    if isinstance(q, str) and isinstance(a, str) and q.strip() and a.strip():
        return f"Problem: {q.strip()}\n\nSolution:\n{a.strip()}"
    p = rec.get("prompt")
    c = rec.get("completion") or rec.get("response") or rec.get("output")
    if isinstance(p, str) and isinstance(c, str) and p.strip() and c.strip():
        return f"{p.strip()}\n\n{c.strip()}"
    return None


def collect_texts_from_path(
    source_path: str | Path,
    *,
    extensions: Sequence[str] = _DEFAULT_EXTENSIONS,
    min_chars: int = 32,
    max_docs: Optional[int] = None,
) -> List[str]:
    """Read raw text documents from a local file or directory tree."""
    root = Path(source_path).expanduser()
    if not root.exists():
        raise FileNotFoundError(f"pretrain corpus source not found: {root}")

    ext_set = {e.lower() for e in extensions}
    files: List[Path] = []
    if root.is_file():
        files = [root]
    else:
        for p in sorted(root.rglob("*")):
            if p.is_file() and p.suffix.lower() in ext_set:
                files.append(p)

    texts: List[str] = []
    min_len = max(1, int(min_chars))
    cap = None if max_docs is None else max(1, int(max_docs))

    for fpath in files:
        if fpath.suffix.lower() == ".jsonl":
            with open(fpath, encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    if not isinstance(rec, dict):
                        continue
                    text = _extract_text_from_jsonl_row(rec)
                    if text and len(text) >= min_len:
                        texts.append(text)
                        if cap is not None and len(texts) >= cap:
                            return texts
        else:
            raw = fpath.read_text(encoding="utf-8", errors="ignore").strip()
            if len(raw) >= min_len:
                texts.append(raw)
                if cap is not None and len(texts) >= cap:
                    return texts
    return texts


def _default_json_fetcher(url: str, timeout: float = 30.0) -> dict:
    req = urllib.request.Request(
        url, headers={"User-Agent": "astra-pretrain-corpus/1.0"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fetch_hf_rows(
    dataset: str,
    config: str,
    split: str,
    *,
    max_rows: int = 500,
    page_size: int = 100,
    fetcher: Optional[Callable[[str], dict]] = None,
) -> List[dict]:
    """Fetch rows from the HuggingFace Datasets Server HTTP API (stdlib only)."""
    fetch = fetcher or _default_json_fetcher
    rows: List[dict] = []
    offset = 0
    step = max(1, min(int(page_size), 100))
    limit = max(1, int(max_rows))

    while len(rows) < limit:
        length = min(step, limit - len(rows))
        query = urllib.parse.urlencode({
            "dataset": dataset,
            "config": config,
            "split": split,
            "offset": offset,
            "length": length,
        })
        payload = fetch(f"{_HF_ROWS_ENDPOINT}?{query}")
        batch = payload.get("rows") or []
        if not batch:
            break
        for item in batch:
            row = item.get("row") if isinstance(item, dict) else None
            if isinstance(row, dict):
                rows.append(row)
        if len(batch) < length:
            break
        offset += len(batch)
    return rows


def format_gsm8k_row(row: dict) -> Optional[str]:
    q = (row.get("question") or "").strip()
    a = (row.get("answer") or "").strip()
    if not q or not a:
        return None
    return f"Problem: {q}\n\nSolution:\n{a}"


def format_wikitext_rows(rows: Iterable[dict], *, min_chars: int = 80) -> List[str]:
    """Group WikiText raw lines into article/paragraph documents."""
    docs: List[str] = []
    buf: List[str] = []
    min_len = max(1, int(min_chars))

    def _flush() -> None:
        if not buf:
            return
        doc = "\n".join(buf).strip()
        buf.clear()
        if len(doc) >= min_len:
            docs.append(doc)

    for row in rows:
        line = (row.get("text") or "").strip()
        if not line:
            continue
        # Top-level article header in WikiText looks like "= Title ="
        if line.startswith("= ") and line.endswith(" =") and not line.startswith("= ="):
            _flush()
            buf.append(line)
        else:
            buf.append(line)
    _flush()
    return docs


def write_frozen_corpus(
    rev_root: Path,
    *,
    dataset_id: str,
    rev: int,
    texts: Sequence[str],
    source_desc: str,
    extra_meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Deduplicate and freeze ``texts`` into ``rev_root/corpus.jsonl``."""
    seen: set[str] = set()
    clean: List[str] = []
    for t in texts:
        s = (t or "").strip()
        if not s or s in seen:
            continue
        seen.add(s)
        clean.append(s)
    if not clean:
        raise ValueError(f"no valid text documents collected for {dataset_id}@{rev}")

    rev_root.mkdir(parents=True, exist_ok=True)
    corpus_path = rev_root / "corpus.jsonl"
    raw_lines = "".join(json.dumps({"text": doc}, ensure_ascii=False) + "\n" for doc in clean)
    raw_bytes = raw_lines.encode("utf-8")
    corpus_path.write_bytes(raw_bytes)
    content_hash = hashlib.sha256(raw_bytes).hexdigest()

    meta: Dict[str, Any] = {
        "dataset_id": dataset_id,
        "rev": int(rev),
        "content_hash": content_hash,
        "kind": "pretrain_corpus",
        "corpus_file": "corpus.jsonl",
        "n_docs": len(clean),
        "total_chars": sum(len(d) for d in clean),
        "source": source_desc,
    }
    if extra_meta:
        meta.update(extra_meta)
    return meta


def materialize_pretrain_corpus(
    rev_root: Path,
    *,
    dataset_id: str,
    rev: int = 1,
    source_path: Optional[str | Path] = None,
    max_docs: int = 500,
    min_chars: int = 32,
    fetcher: Optional[Callable[[str], dict]] = None,
) -> Dict[str, Any]:
    """Materialize a versioned ``{"text"}`` JSONL corpus under ``rev_root``."""
    if source_path is not None and str(source_path).strip():
        texts = collect_texts_from_path(
            source_path, min_chars=min_chars, max_docs=max_docs,
        )
        return write_frozen_corpus(
            rev_root,
            dataset_id=dataset_id,
            rev=rev,
            texts=texts,
            source_desc=f"local:{Path(source_path).expanduser()}",
        )

    if dataset_id == "rpt_gsm8k":
        ds, cfg, split = BUILTIN_HF_SPECS[dataset_id]
        rows = fetch_hf_rows(ds, cfg, split, max_rows=max_docs, fetcher=fetcher)
        texts = [t for r in rows if (t := format_gsm8k_row(r)) is not None]
        return write_frozen_corpus(
            rev_root,
            dataset_id=dataset_id,
            rev=rev,
            texts=texts,
            source_desc=f"hf:{ds}/{cfg}:{split}",
        )

    if dataset_id == "cpt_wikitext":
        ds, cfg, split = BUILTIN_HF_SPECS[dataset_id]
        # WikiText rows are individual lines; fetch extra lines to assemble articles.
        rows = fetch_hf_rows(ds, cfg, split, max_rows=max(max_docs * 6, 400), fetcher=fetcher)
        texts = format_wikitext_rows(rows, min_chars=max(min_chars, 80))[:max_docs]
        return write_frozen_corpus(
            rev_root,
            dataset_id=dataset_id,
            rev=rev,
            texts=texts,
            source_desc=f"hf:{ds}/{cfg}:{split}",
        )

    if dataset_id in ("nemotron_cc_math", "nemotron_pretraining_code"):
        from astradata.nemotron import materialize_nemotron_slice

        return materialize_nemotron_slice(
            rev_root,
            dataset_id=dataset_id,
            rev=rev,
            max_docs=max_docs,
            fetcher=fetcher,
        )

    raise ValueError(
        f"cannot materialize pretrain corpus {dataset_id!r} without source_path "
        f"(built-in IDs: {sorted(BUILTIN_HF_SPECS)})"
    )


def main(argv: Optional[List[str]] = None) -> None:
    from astradata.registry import ensure_dataset

    p = argparse.ArgumentParser(prog="astradata.pretrain_corpus")
    p.add_argument("--dataset-id", required=True, help="Dataset ID (e.g. rpt_gsm8k, cpt_wikitext, pretrain_local)")
    p.add_argument("--rev", type=int, default=1)
    p.add_argument("--source-path", default="", help="Optional local file or directory of .jsonl/.md/.txt/.py")
    p.add_argument("--data-root", default="", help="Optional AstraData root directory")
    p.add_argument("--max-docs", type=int, default=500)
    p.add_argument("--min-chars", type=int, default=32)
    p.add_argument("--force", action="store_true")
    args = p.parse_args(argv)

    handle = ensure_dataset(
        args.dataset_id,
        args.rev,
        data_root=args.data_root or None,
        force=args.force,
        source_path=args.source_path or None,
        max_docs=args.max_docs,
        min_chars=args.min_chars,
    )
    print(
        f"Frozen {handle.ref} -> {handle.path('corpus.jsonl')} "
        f"(docs={handle.meta.get('n_docs')}, hash={handle.content_hash[:12]})",
        flush=True,
    )


if __name__ == "__main__":
    main()
