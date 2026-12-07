"""Train the RubiksCube stage-2 value net and mark a checkpoint dir for beam eval.

Writes ``<out>/value_net.pt`` and ``<out>/train_config.json`` with
``eval_search: "beam"``, so ``LoopStateMachine._run_goal_metric_eval`` scores
beam-search solve rate at the configured scramble depth.

Usage:
    .venv/bin/python scripts/train_rubiks_value_net.py --out data/missions/<id>/checkpoints \
        --scramble-moves 10 --max-depth 12 --samples 300000 --epochs 10
"""
from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

import torch  # noqa: E402

from envs.rubiks_search import train_value_net  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--scramble-moves", type=int, default=10)
    ap.add_argument("--max-depth", type=int, default=12)
    ap.add_argument("--samples", type=int, default=300_000)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--beam-width", type=int, default=256)
    ap.add_argument("--beam-max-steps", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.set_num_threads(4)
    os.makedirs(args.out, exist_ok=True)
    model = train_value_net(
        max_depth=args.max_depth,
        n_samples=args.samples,
        epochs=args.epochs,
        seed=args.seed,
        log=print,
    )
    torch.save(model.state_dict(), os.path.join(args.out, "value_net.pt"))
    cfg = {
        "algorithm": "BEAM",
        "env_id": "RubiksCube-v0",
        "env_kwargs": {"scramble_moves": args.scramble_moves, "max_steps": 100},
        "trainer_type": "autodidactic_value",
        "eval_search": "beam",
        "beam_width": args.beam_width,
        "beam_max_steps": args.beam_max_steps,
    }
    with open(os.path.join(args.out, "train_config.json"), "w") as f:
        json.dump(cfg, f)
    print(f"wrote {args.out}/value_net.pt and train_config.json", flush=True)


if __name__ == "__main__":
    main()
