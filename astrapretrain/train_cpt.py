"""Continued pre-training: full-sequence cross-entropy on raw corpus text.

CPT is offline. Every token of a ``{"text"}`` row is a training target
(``mask_prompt=False``). Chat prompt/completion SFT stays in AstraTune.
The loop reuses AstraTune's dataset split and ``mlx_lm.lora``; LoRA shape
matches the other PreTrain worker.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_PACKAGED_SMOKE = Path(__file__).resolve().parent / "data" / "cpt_smoke.jsonl"


def resolve_corpus_path(path: str | None) -> Path:
    raw = (path or "").strip()
    if raw:
        candidate = Path(raw).expanduser()
        if candidate.is_file():
            return candidate
    if _PACKAGED_SMOKE.is_file():
        return _PACKAGED_SMOKE
    raise FileNotFoundError(f"CPT corpus not found: {raw or _PACKAGED_SMOKE}")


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


def build_cpt_lora_args(args: Any, data_dir: str, batch_size: int) -> argparse.Namespace:
    """mlx_lm.lora namespace. Loss covers the whole document."""
    return argparse.Namespace(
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
        save_every=int(getattr(args, "save_every", args.iters)),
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
        resume_adapter_file=getattr(args, "adapter", None) or None,
        test_batches=1,
        config=None,
        report_to=None,
        project_name=None,
        seed=int(getattr(args, "seed", 0)),
    )


def _ensure_best(save_dir: str) -> str:
    best_dir = os.path.join(save_dir, "best")
    os.makedirs(best_dir, exist_ok=True)
    for fname in ("adapters.safetensors", "adapter_config.json"):
        src = os.path.join(save_dir, fname)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(best_dir, fname))
    return best_dir


def run_cpt_train(args: Any) -> None:
    """Full-sequence LoRA CE. Prints ``Eval every`` and mlx_lm's ``Val loss``."""
    from astratune.train_sft import prepare_dataset_dir

    os.makedirs(args.save_dir, exist_ok=True)
    corpus = resolve_corpus_path(getattr(args, "data", None) or getattr(args, "dataset_path", None))
    rows = load_text_rows(corpus)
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
    lora_args = build_cpt_lora_args(args, data_dir, batch_size)
    steps_per_eval = int(lora_args.steps_per_eval)
    print(f"Eval every {steps_per_eval} steps", flush=True)
    print(
        f"Starting MLX CPT training: model={lora_args.model} "
        f"iters={lora_args.iters} lr={lora_args.learning_rate} "
        f"rank={args.lora_rank} batch_size={batch_size} mask_prompt=False",
        flush=True,
    )

    import mlx_lm.lora as mlx_lora

    mlx_lora.run(lora_args)
    best_dir = _ensure_best(args.save_dir)
    meta = {
        "iteration": int(args.iters),
        "base_model": args.model,
        "task": "cpt",
        "mask_prompt": False,
        "saved_at": datetime.now(timezone.utc).isoformat(),
    }
    meta_path = os.path.join(args.save_dir, "checkpoint_metadata.json")
    with open(meta_path, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)
    shutil.copy2(meta_path, os.path.join(best_dir, "checkpoint_metadata.json"))
    print(f"CPT complete. Best adapter saved to {best_dir}", flush=True)
