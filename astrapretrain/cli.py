"""AstraPreTrain CLI.

``python -m astrapretrain.cli cpt`` is offline full-sequence CE.
``python -m astrapretrain.cli rpt`` is reinforcement pre-training.
A product plugin may ``parse_args`` for the data path only.
With no ``--use-case``, the platform parser runs the packaged smoke corpus.
"""
from __future__ import annotations

import argparse
import os
import sys

from astra_plugin import ensure_workspace_on_path, load_use_case


def cpt_parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="astrapretrain.cli cpt")
    p.add_argument("--data", default="", help="JSONL of {\"text\": ...} or astradata:<id>@<rev>")
    p.add_argument("--dataset-path", dest="dataset_path", default="")
    p.add_argument("--dataset-id", dest="dataset_id", default="")
    p.add_argument("--dataset-rev", dest="dataset_rev", type=int, default=1)
    p.add_argument("--data-root", dest="data_root", default="")
    p.add_argument("--model", default="mlx-community/gemma-3-1b-it-4bit")
    p.add_argument("--save-dir", dest="save_dir", default="checkpoints")
    p.add_argument("--adapter", default="")
    p.add_argument("--no-adapter", dest="no_adapter", action="store_true")
    p.add_argument("--iters", type=int, default=1)
    p.add_argument("--batch-size", dest="batch_size", type=int, default=1)
    p.add_argument("--learning-rate", dest="learning_rate", type=float, default=1e-4)
    p.add_argument("--num-layers", dest="num_layers", type=int, default=4)
    p.add_argument("--lora-rank", dest="lora_rank", type=int, default=8)
    p.add_argument("--lora-dropout", dest="lora_dropout", type=float, default=0.0)
    p.add_argument("--lora-scale", dest="lora_scale", type=float, default=20.0)
    p.add_argument("--steps-per-eval", dest="steps_per_eval", type=int, default=1)
    p.add_argument("--steps-per-report", dest="steps_per_report", type=int, default=1)
    p.add_argument("--save-every", dest="save_every", type=int, default=1)
    p.add_argument("--val-split", dest="val_split", type=float, default=0.25)
    p.add_argument("--val-batches", dest="val_batches", type=int, default=1)
    p.add_argument("--max-seq-length", dest="max_seq_length", type=int, default=1024)
    p.add_argument("--grad-checkpoint", dest="grad_checkpoint", action="store_true")
    p.add_argument("--pack-sequences", dest="pack_sequences", action="store_true")
    p.add_argument("--pack-chars-per-token", dest="pack_chars_per_token", type=float, default=3.5)
    p.add_argument("--pack-overlap-chars", dest="pack_overlap_chars", type=int, default=128)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--use-case", dest="use_case", default="")
    p.add_argument("--workspace", default="")
    p.add_argument("--finetune-dir", dest="finetune_dir", default="")
    args = p.parse_args(argv)
    if not args.data and args.dataset_path:
        args.data = args.dataset_path
    return args


def platform_parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="astrapretrain.cli rpt")
    p.add_argument("--data", default="", help="JSONL of {\"text\": ...} or astradata:<id>@<rev>")
    p.add_argument("--dataset-path", dest="dataset_path", default="")
    p.add_argument("--dataset-id", dest="dataset_id", default="")
    p.add_argument("--dataset-rev", dest="dataset_rev", type=int, default=1)
    p.add_argument("--data-root", dest="data_root", default="")
    p.add_argument("--model", default="mlx-community/gemma-3-1b-it-4bit")
    p.add_argument("--save-dir", dest="save_dir", default="checkpoints")
    p.add_argument("--adapter", default="")
    p.add_argument("--no-adapter", dest="no_adapter", action="store_true")
    p.add_argument("--iters", type=int, default=1)
    p.add_argument("--num-generations", dest="num_generations", type=int, default=2)
    p.add_argument("--temp", type=float, default=0.8)
    p.add_argument("--max-tokens", dest="max_tokens", type=int, default=32)
    p.add_argument("--eval-max-tokens", dest="eval_max_tokens", type=int, default=32)
    p.add_argument("--learning-rate", dest="learning_rate", type=float, default=1e-5)
    p.add_argument("--num-layers", dest="num_layers", type=int, default=4)
    p.add_argument("--lora-rank", dest="lora_rank", type=int, default=8)
    p.add_argument("--lora-dropout", dest="lora_dropout", type=float, default=0.0)
    p.add_argument("--lora-scale", dest="lora_scale", type=float, default=20.0)
    p.add_argument("--steps-per-eval", dest="steps_per_eval", type=int, default=1)
    p.add_argument("--val-split", dest="val_split", type=float, default=0.25)
    p.add_argument("--min-context-chars", dest="min_context_chars", type=int, default=24)
    p.add_argument("--continuation-chars", dest="continuation_chars", type=int, default=24)
    p.add_argument("--continuation-tokens", dest="continuation_tokens", type=int, default=8)
    p.add_argument("--min-prefix-tokens", dest="min_prefix_tokens", type=int, default=8)
    p.add_argument("--positions-per-doc", dest="positions_per_doc", type=int, default=1)
    p.add_argument("--prefixes-per-step", dest="prefixes_per_step", type=int, default=1)
    p.add_argument("--dynamic-sample-retries", dest="dynamic_sample_retries", type=int, default=1)
    p.add_argument("--clip-epsilon", dest="clip_epsilon", type=float, default=0.2)
    p.add_argument("--clip-epsilon-low", dest="clip_epsilon_low", type=float, default=None)
    p.add_argument("--clip-epsilon-high", dest="clip_epsilon_high", type=float, default=None)
    p.add_argument("--max-grad-norm", dest="max_grad_norm", type=float, default=1.0)
    p.add_argument("--baseline-mode", dest="baseline_mode", default="group_mean")
    p.add_argument("--proxy-model", dest="proxy_model", default="")
    p.add_argument("--entropy-threshold", dest="entropy_threshold", type=float, default=0.0)
    p.add_argument("--entropy-top-k", dest="entropy_top_k", type=int, default=16)
    p.add_argument("--entropy-top-fraction", dest="entropy_top_fraction", type=float, default=None)
    p.add_argument("--max-seq-length", dest="max_seq_length", type=int, default=1024)
    p.add_argument("--rollout-backend", dest="rollout_backend", default="mlx")
    p.add_argument("--rollout-base-url", dest="rollout_base_url", default="")
    p.add_argument("--rollout-api-key", dest="rollout_api_key", default="")
    p.add_argument("--rollout-model", dest="rollout_model", default="default")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--path-verify", dest="path_verify", action="store_true",
                   help="Path-verify smoke: stamp criterion into experiment_manifest")
    p.add_argument("--report-window-steps", dest="report_window_steps", type=int, default=None,
                   help="Pre-specified report/promote horizon for experiment_manifest")
    p.add_argument("--use-case", dest="use_case", default="")
    p.add_argument("--workspace", default="")
    p.add_argument("--finetune-dir", dest="finetune_dir", default="")
    args = p.parse_args(argv)
    if not args.data and args.dataset_path:
        args.data = args.dataset_path
    return args


def main(argv: list[str] | None = None) -> None:
    raw = list(sys.argv[1:] if argv is None else argv)
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("command", nargs="?", default="rpt")
    pre.add_argument("--use-case", dest="use_case", default="")
    pre.add_argument("--workspace", default="")
    pre.add_argument("--finetune-dir", dest="finetune_dir", default="")
    known, rest = pre.parse_known_args(raw)
    if known.command not in ("cpt", "rpt"):
        raise SystemExit(f"unknown AstraPreTrain command: {known.command}")

    workspace = known.workspace or known.finetune_dir or ""
    if workspace:
        os.chdir(workspace)
        ensure_workspace_on_path(workspace)

    use_case = (known.use_case or os.environ.get("ASTRA_USE_CASE") or "").strip()
    args = None
    if use_case:
        plugin = load_use_case(use_case)
        parse = getattr(plugin, "parse_args", None)
        if not callable(parse):
            raise SystemExit(f"use-case {use_case!r} has no parse_args")
        try:
            args = parse(known.command, rest)
        except (KeyError, ValueError):
            # Product plugin does not customize cpt/rpt — fall back to platform parser.
            args = None
        if args is not None:
            args.use_case = use_case
            args.workspace = workspace
            if not getattr(args, "finetune_dir", None):
                args.finetune_dir = workspace
    if args is None:
        if known.command == "cpt":
            args = cpt_parse_args(rest)
        else:
            args = platform_parse_args(rest)
        args.use_case = ""
        args.workspace = workspace
        if workspace and not args.finetune_dir:
            args.finetune_dir = workspace

    if known.command == "cpt":
        from astrapretrain.train_cpt import run_cpt_train

        run_cpt_train(args)
    else:
        from astrapretrain.train_rpt import run_rpt_train

        run_rpt_train(args)


if __name__ == "__main__":
    main()
