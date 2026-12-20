"""Continued pre-training: full-sequence cross-entropy on raw corpus text.

CPT is offline. Every token of a ``{"text"}`` row is a training target
(``mask_prompt=False``). Chat prompt/completion SFT stays in AstraTune.
Supports optional document chunking/packing (``--pack-sequences``) and selects
the lowest held-out ``Val loss`` checkpoint for ``best/``.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import re
import shutil
import sys
from contextlib import redirect_stdout
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

_PACKAGED_SMOKE = Path(__file__).resolve().parent / "data" / "cpt_smoke.jsonl"
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_VAL_LOSS_RE = re.compile(r"Iter\s+(\d+):\s+Val loss\s+([0-9]+(?:\.[0-9]+)?)")
# mlx-lm >= 0.32 Rich TrainUI formats (after ANSI stripping):
#   val:   "  10    val 1.850    1.02s"
#   train: "  10    2.123 ▼    1,234    12.3k"
_RICH_VAL_LOSS_RE = re.compile(
    r"^\s*(\d+)\s+val\s+([0-9]+(?:\.[0-9]+)?)\s+([0-9]+(?:\.[0-9]+)?)s\b"
)
_RICH_TRAIN_LOSS_RE = re.compile(
    r"^\s*(\d+)\s+([0-9]+(?:\.[0-9]+)?)\s+[▼▲]\s+([0-9,]+)\s+([0-9.]+k)\b"
)


def resolve_corpus_path(
    path: str | None,
    *,
    dataset_id: str | None = None,
    dataset_rev: int = 1,
    data_root: str | Path | None = None,
) -> Path:
    """Resolve a CPT corpus path strictly (no silent fallback on missing custom paths).

    - ``astradata:<dataset_id>[@<rev>]`` resolves/materializes via AstraData.
    - Explicit existing file paths are returned as-is.
    - Empty ``path`` with ``dataset_id`` resolves/materializes via AstraData.
    - Only empty ``path`` (with no ``dataset_id``) or the literal smoke token
      ``cpt_smoke.jsonl`` resolves to the packaged smoke corpus.
    - Any other missing path raises ``FileNotFoundError``.
    """
    from astrapretrain.train_rpt import _resolve_astradata_corpus

    raw = (path or "").strip()
    if raw.startswith("astradata:"):
        ref = raw[len("astradata:"):].strip()
        return _resolve_astradata_corpus(ref, data_root=data_root)
    if raw:
        candidate = Path(raw).expanduser()
        if candidate.is_file():
            return candidate
        if raw == _PACKAGED_SMOKE.name and _PACKAGED_SMOKE.is_file():
            return _PACKAGED_SMOKE
        raise FileNotFoundError(
            f"CPT corpus not found: {raw} "
            "(pass an existing JSONL path, --dataset-id cpt_wikitext, or omit --data for the smoke corpus)"
        )
    ds_id = (dataset_id or "").strip()
    if ds_id:
        return _resolve_astradata_corpus(
            ds_id, dataset_rev=dataset_rev, data_root=data_root,
        )
    if _PACKAGED_SMOKE.is_file():
        return _PACKAGED_SMOKE
    raise FileNotFoundError(f"CPT corpus not found: {_PACKAGED_SMOKE}")


def load_text_rows(path: str | Path) -> list[dict]:
    """Keep only raw ``{"text"}`` rows. Chat JSONL is an SFT corpus."""
    rows: list[dict] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            text = rec.get("text")
            if isinstance(text, str) and text.strip():
                rows.append({"text": text})
    if not rows:
        raise SystemExit(f"CPT corpus {path} has no {{\"text\": ...}} rows")
    return rows


def _chunk_long_text(text: str, max_chars: int, overlap_chars: int) -> list[str]:
    """Split a long document into overlapping windows near word boundaries."""
    if len(text) <= max_chars:
        return [text]
    overlap = max(0, min(int(overlap_chars), max_chars // 2))
    chunks: list[str] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(n, start + max_chars)
        if end < n:
            ws = text.rfind(" ", start + max_chars // 2, end)
            if ws > start:
                end = ws
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= n:
            break
        start = max(start + 1, end - overlap)
    return chunks


def pack_text_rows(
    rows: Sequence[dict],
    *,
    max_chars: int = 3584,
    overlap_chars: int = 128,
    separator: str = "\n\n",
) -> list[dict]:
    """Chunk long documents and pack short documents up to ``max_chars``.

    Avoids silent truncation past ``max_seq_length`` while keeping short rows
    dense. Preserves at least 2 rows when input has >= 2 rows so train/val split
    stays valid.
    """
    budget = max(64, int(max_chars))
    pieces: list[str] = []
    for row in rows:
        text = (row.get("text") or "").strip()
        if not text:
            continue
        pieces.extend(_chunk_long_text(text, budget, overlap_chars))

    packed: list[dict] = []
    buf: list[str] = []
    buf_len = 0
    sep_len = len(separator)
    for piece in pieces:
        add_len = len(piece) if not buf else sep_len + len(piece)
        if buf and buf_len + add_len > budget:
            packed.append({"text": separator.join(buf)})
            buf = [piece]
            buf_len = len(piece)
        else:
            buf.append(piece)
            buf_len += add_len
    if buf:
        packed.append({"text": separator.join(buf)})

    if len(packed) < 2 and len(rows) >= 2:
        return [{"text": r["text"]} for r in rows]
    return packed


def _resolve_resume_adapter_file(adapter: Any) -> str | None:
    """Resolve a directory (``.../best``) or ``.safetensors`` path for ``mlx_lm.lora``."""
    raw = str(adapter or "").strip()
    if not raw or raw in ("None", "none"):
        return None
    from astratune.lora_io import resolve_adapter_weights_path

    return str(resolve_adapter_weights_path(raw))


def _mlx_lora_defaults() -> dict[str, Any]:
    """Return a fresh copy of ``mlx_lm.lora.CONFIG_DEFAULTS`` without cold-importing MLX.

    Cold-importing ``mlx_lm`` inside pure arg-builder helpers aborts with SIGABRT
    under Metal-restricted sandboxes. Callers that actually train (``run_cpt_train``
    / ``run_sft_train``) import ``mlx_lm.lora`` beforehand so it is present in
    ``sys.modules``.
    """
    import copy

    defaults: dict[str, Any] = {
        "fine_tune_type": "lora",
        "optimizer": "adam",
        "optimizer_config": {
            "adam": {},
            "adamw": {},
            "muon": {},
            "sgd": {},
            "adafactor": {},
        },
        "grad_accumulation_steps": 1,
        "clear_cache_threshold": 0,
        "lr_schedule": None,
        "config": None,
        "report_to": None,
        "project_name": None,
        "trust_remote_code": False,
    }
    mlx_lora = sys.modules.get("mlx_lm.lora")
    cfg_defaults = getattr(mlx_lora, "CONFIG_DEFAULTS", None) if mlx_lora is not None else None
    if isinstance(cfg_defaults, dict):
        defaults.update(copy.deepcopy(cfg_defaults))
    return defaults


def build_cpt_lora_args(args: Any, data_dir: str, batch_size: int) -> argparse.Namespace:
    """mlx_lm.lora namespace. Loss covers the whole document."""
    ns_kwargs = _mlx_lora_defaults()
    ns_kwargs.update(
        model=args.model,
        train=True,
        test=False,
        data=data_dir,
        adapter_path=args.save_dir,
        fine_tune_type="lora",
        optimizer="adam",
        optimizer_config={"adam": {}, "adamw": {}, "muon": {}, "sgd": {}, "adafactor": {}},
        batch_size=int(batch_size),
        iters=int(args.iters),
        val_batches=int(getattr(args, "val_batches", 1)),
        learning_rate=float(args.learning_rate),
        steps_per_report=int(getattr(args, "steps_per_report", 1)),
        steps_per_eval=int(args.steps_per_eval),
        save_every=int(getattr(args, "steps_per_eval", getattr(args, "save_every", args.iters))),
        max_seq_length=int(getattr(args, "max_seq_length", 1024)),
        num_layers=int(args.num_layers),
        grad_checkpoint=bool(getattr(args, "grad_checkpoint", False)),
        grad_accumulation_steps=1,
        clear_cache_threshold=0,
        lr_schedule=None,
        lora_parameters={
            "rank": int(args.lora_rank),
            "scale": float(args.lora_scale),
            "dropout": float(args.lora_dropout),
        },
        mask_prompt=False,
        resume_adapter_file=_resolve_resume_adapter_file(getattr(args, "adapter", None)),
        test_batches=1,
        config=None,
        report_to=None,
        project_name=None,
        seed=int(getattr(args, "seed", 0)),
        trust_remote_code=bool(getattr(args, "trust_remote_code", False)),
    )
    return argparse.Namespace(**ns_kwargs)


class _TeeValLossWriter(io.TextIOBase):
    """Forward stdout live while recording Val loss points across mlx-lm versions.

    Supports both legacy ``Iter N: Val loss X.XXX`` lines (mlx-lm < 0.32) and
    ANSI-styled Rich ``TrainUI`` lines (mlx-lm >= 0.32). When a 0.32+ Rich
    train/val line is seen, emits a canonical plain-text ``Iter N: Train/Val loss``
    line so downstream log parsers and Astra's ``stdout_contract`` stay intact
    without duplicating metrics.
    """

    def __init__(self, target: Any):
        self._target = target
        self._buf = ""
        self.val_losses: list[tuple[int, float]] = []

    def write(self, s: str) -> int:
        self._buf += s
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            self._emit_line(line, trailing="\n")
        return len(s)

    def flush(self) -> None:
        if self._buf:
            self._emit_line(self._buf, trailing="")
            self._buf = ""
        self._target.flush()

    def _emit_line(self, line: str, *, trailing: str) -> None:
        clean = _ANSI_RE.sub("", line.rsplit("\r", 1)[-1])
        legacy_matches = list(_VAL_LOSS_RE.finditer(clean))
        if legacy_matches:
            for m in legacy_matches:
                self.val_losses.append((int(m.group(1)), float(m.group(2))))
            self._target.write(line + trailing)
            return

        m_val = _RICH_VAL_LOSS_RE.match(clean)
        if m_val:
            it = int(m_val.group(1))
            loss = float(m_val.group(2))
            val_time = m_val.group(3)
            self.val_losses.append((it, loss))
            self._target.write(f"Iter {it}: Val loss {loss:.3f}, Val took {val_time}s\n")
            return

        m_train = _RICH_TRAIN_LOSS_RE.match(clean)
        if m_train:
            it = int(m_train.group(1))
            loss = float(m_train.group(2))
            tps = m_train.group(3)
            toks = m_train.group(4)
            self._target.write(
                f"Iter {it}: Train loss {loss:.3f}, Tokens/sec {tps}, Trained tokens {toks}\n"
            )
            return

        self._target.write(line + trailing)


def select_best_checkpoint(
    save_dir: str,
    val_losses: Sequence[tuple[int, float]] = (),
) -> tuple[str, int | None, float | None]:
    """Copy the lowest-``Val loss`` saved adapter into ``save_dir/best/``.

    Matches numbered ``{iter:07d}_adapters.safetensors`` snapshots produced by
    ``mlx_lm.lora``; falls back to final ``adapters.safetensors`` when no
    numbered snapshot matches the best eval step.
    """
    best_dir = os.path.join(save_dir, "best")
    os.makedirs(best_dir, exist_ok=True)

    best_iter: int | None = None
    best_loss: float | None = None
    best_weights: str | None = None

    if val_losses:
        ranked = sorted(val_losses, key=lambda pair: (pair[1], pair[0]))
        best_iter, best_loss = ranked[0]
        for step_num, loss_val in ranked:
            cand = os.path.join(save_dir, f"{int(step_num):07d}_adapters.safetensors")
            if os.path.exists(cand):
                best_iter, best_loss = step_num, loss_val
                best_weights = cand
                break

    final_weights = os.path.join(save_dir, "adapters.safetensors")
    weights_src = best_weights or (final_weights if os.path.exists(final_weights) else None)
    if weights_src:
        shutil.copy2(weights_src, os.path.join(best_dir, "adapters.safetensors"))

    cfg_src = os.path.join(save_dir, "adapter_config.json")
    if os.path.exists(cfg_src):
        shutil.copy2(cfg_src, os.path.join(best_dir, "adapter_config.json"))

    return best_dir, best_iter, best_loss


def _ensure_best(save_dir: str, val_losses: Sequence[tuple[int, float]] = ()) -> str:
    best_dir, _, _ = select_best_checkpoint(save_dir, val_losses)
    return best_dir


def run_cpt_train(args: Any) -> None:
    """Full-sequence LoRA CE. Prints ``Eval every`` and mlx_lm's ``Val loss``."""
    from astratune.train_sft import prepare_dataset_dir

    os.makedirs(args.save_dir, exist_ok=True)
    corpus = resolve_corpus_path(
        getattr(args, "data", None) or getattr(args, "dataset_path", None),
        dataset_id=getattr(args, "dataset_id", None),
        dataset_rev=int(getattr(args, "dataset_rev", 1) or 1),
        data_root=getattr(args, "data_root", None),
    )
    rows = load_text_rows(corpus)
    if bool(getattr(args, "pack_sequences", False)):
        max_seq = int(getattr(args, "max_seq_length", 1024))
        cpt_ratio = float(getattr(args, "pack_chars_per_token", 3.5))
        overlap = int(getattr(args, "pack_overlap_chars", 128))
        orig_n = len(rows)
        rows = pack_text_rows(
            rows,
            max_chars=max(64, int(max_seq * cpt_ratio)),
            overlap_chars=overlap,
        )
        print(f"CPT sequence packing: {orig_n} docs -> {len(rows)} packed rows", flush=True)

    staged = os.path.join(args.save_dir, "_corpus.jsonl")
    with open(staged, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")

    data_dir, batch_size = prepare_dataset_dir(
        staged,
        args.save_dir,
        val_split=float(getattr(args, "val_split", 0.25)),
        seed=int(getattr(args, "seed", 0)),
        preserve_reasoning=False,
        batch_size=int(getattr(args, "batch_size", 1)),
    )
    if getattr(args, "no_adapter", False):
        args.adapter = None
    import mlx_lm.lora as mlx_lora

    lora_args = build_cpt_lora_args(args, data_dir, batch_size)
    steps_per_eval = int(lora_args.steps_per_eval)
    print(f"Eval every {steps_per_eval} steps", flush=True)
    print(
        f"Starting MLX CPT training: model={lora_args.model} "
        f"iters={lora_args.iters} lr={lora_args.learning_rate} "
        f"rank={args.lora_rank} batch_size={batch_size} mask_prompt=False",
        flush=True,
    )

    tee = _TeeValLossWriter(sys.stdout)
    with redirect_stdout(tee):
        mlx_lora.run(lora_args)
    tee.flush()

    best_dir, best_iter, best_loss = select_best_checkpoint(args.save_dir, tee.val_losses)
    meta = {
        "iteration": int(best_iter if best_iter is not None else args.iters),
        "total_iters": int(args.iters),
        "best_val_loss": best_loss,
        "base_model": args.model,
        "task": "cpt",
        "mask_prompt": False,
        "pack_sequences": bool(getattr(args, "pack_sequences", False)),
        "saved_at": datetime.now(timezone.utc).isoformat(),
    }
    meta_path = os.path.join(args.save_dir, "checkpoint_metadata.json")
    with open(meta_path, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)
    shutil.copy2(meta_path, os.path.join(best_dir, "checkpoint_metadata.json"))
    try:
        from astrarl.experiment_manifest import maybe_write_from_args
        maybe_write_from_args(
            args,
            step_metrics={
                "best_val_loss": best_loss,
                "best_iter": best_iter,
                "val_loss_points": len(tee.val_losses),
            },
            extra={"suite_id": "cpt_perplexity", "mask_prompt": False},
        )
    except Exception as exc:
        print(f"experiment_manifest skipped: {exc}", flush=True)
    print(f"CPT complete. Best adapter saved to {best_dir}", flush=True)
