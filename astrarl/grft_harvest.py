"""Live frozen-generator G-RFT harvest → verified SFT JSONL for AstraTune.

Uses ``astrarl.rollout`` backends (``mlx`` | ``openai``) as the frozen policy
and ``astradata.grft.GRFTHarvester`` for graph-guided prefix continuation.
Deterministic ``default_extract_facts`` is the default; pass
``--fact-extractor llm`` to enable an optional LLM semantic aligner hook.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

from astradata.grft import (
    GRFTHarvester,
    FactExtractor,
    default_extract_facts,
    make_agent_gym_prefix_runner,
)
from astradata.trajectories import (
    Trajectory,
    TrajectoryStep,
    export_verified_sft_jsonl,
)


_TOOL_JSON_RE = re.compile(r"\{[^{}]*\"tool\"[^{}]*\}", re.DOTALL)


def _extract_tool_json(text: str) -> str:
    m = _TOOL_JSON_RE.search(text or "")
    if m:
        return m.group(0).strip()
    raw = (text or "").strip()
    return raw if raw else '{"tool": "finish_task"}'


def make_llm_fact_extractor(
    rollout: Any,
    *,
    temperature: float = 0.0,
    max_tokens: int = 64,
) -> FactExtractor:
    """Optional LLM semantic fact-extractor for unstructured observations.

    Falls back to ``default_extract_facts`` when the model returns nothing
    parseable. Kept opt-in so Mini smokes stay deterministic/offline.
    """

    def _extract(action: str, observation: str) -> Sequence[str]:
        base = default_extract_facts(action, observation)
        obs = (observation or "").strip()
        if not obs or len(obs) < 40:
            return base
        prompt = (
            "Extract up to 4 short factual state keys from this tool observation. "
            "Return a JSON list of strings. No prose.\n"
            f"Action: {action}\nObservation: {obs[:500]}\nFacts:"
        )
        try:
            texts = rollout.generate(
                prompt, n=1, temperature=temperature, max_tokens=max_tokens,
            )
            raw = (texts[0] if texts else "").strip()
            start = raw.find("[")
            end = raw.rfind("]")
            if start >= 0 and end > start:
                parsed = json.loads(raw[start : end + 1])
                if isinstance(parsed, list):
                    facts = [str(x).strip().lower()[:120] for x in parsed if str(x).strip()]
                    if facts:
                        return tuple(dict.fromkeys([*base, *facts]))
        except Exception:
            pass
        return base

    return _extract


def make_frozen_rollout_policy(
    rollout: Any,
    *,
    temperature: float = 0.8,
    max_tokens: int = 64,
) -> Callable[[str, tuple[TrajectoryStep, ...], frozenset[str], int], str]:
    """Policy_fn for ``make_agent_gym_prefix_runner`` backed by a RolloutBackend."""

    def _policy(
        obs: str,
        steps: tuple[TrajectoryStep, ...],
        avoid_actions: frozenset[str],
        turn_i: int,
    ) -> str:
        history = "\n".join(
            f"Turn {s.turn}: {s.action_text or s.action}\nObs: {s.observation[:200]}"
            for s in steps[-4:]
        )
        avoid = ", ".join(sorted(avoid_actions)) if avoid_actions else "(none)"
        prompt = (
            "You are a tool-using agent. Reply with a single JSON object "
            '{"tool": "<name>", ...}. Prefer tools not in the avoid list.\n'
            f"Avoid actions: {avoid}\n"
            f"History:\n{history}\n"
            f"Observation:\n{obs}\n"
            "Action JSON:"
        )
        texts = rollout.generate(
            prompt, n=1, temperature=temperature, max_tokens=max_tokens,
        )
        raw = (texts[0] if texts else "").strip()
        return _extract_tool_json(raw)

    return _policy


def load_harvest_tasks(path: Path, *, max_tasks: int = 8) -> list[dict[str, Any]]:
    """Load AgentGym scenario tasks from JSONL or synthesize scenario indices."""
    if path.is_file():
        rows: list[dict[str, Any]] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if isinstance(obj, dict):
                if "scenario_idx" not in obj and "id" in obj:
                    # Allow id like scenario_3
                    m = re.search(r"(\d+)$", str(obj["id"]))
                    if m:
                        obj = {**obj, "scenario_idx": int(m.group(1))}
                if "scenario_idx" in obj:
                    rows.append(obj)
            if len(rows) >= max_tasks:
                break
        if rows:
            return rows
    # Default: first N AgentGym scenarios.
    try:
        from envs.agent_gym import SCENARIOS
        n = min(max_tasks, len(SCENARIOS))
    except Exception:
        n = max_tasks
    return [
        {"id": f"scenario_{i}", "scenario_idx": i, "query": f"scenario {i}"}
        for i in range(n)
    ]


def run_grft_harvest(args: argparse.Namespace) -> dict[str, Any]:
    """Execute live G-RFT harvest and write verified SFT JSONL."""
    from astrarl.rollout import make_rollout_backend

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model = None
    tokenizer = None
    kind = str(getattr(args, "rollout_backend", "mlx") or "mlx").lower()
    if kind in ("mlx", "local"):
        from mlx_lm import load as mlx_load

        print(f"Loading frozen generator: {args.model}")
        model, tokenizer = mlx_load(args.model)

    rollout = make_rollout_backend(
        kind,
        model=model,
        tokenizer=tokenizer,
        base_url=getattr(args, "rollout_base_url", "") or "",
        api_key=getattr(args, "rollout_api_key", "") or "",
        openai_model=getattr(args, "rollout_model", "") or "default",
    )

    fact_extractor: Optional[FactExtractor] = None
    if str(getattr(args, "fact_extractor", "deterministic") or "deterministic").lower() in (
        "llm", "openai", "semantic",
    ):
        fact_extractor = make_llm_fact_extractor(rollout)
        print("Fact extractor: optional LLM semantic aligner")
    else:
        print("Fact extractor: deterministic default_extract_facts")

    policy = make_frozen_rollout_policy(
        rollout,
        temperature=float(getattr(args, "temp", 0.8) or 0.8),
        max_tokens=int(getattr(args, "max_tokens", 64) or 64),
    )
    runner = make_agent_gym_prefix_runner(
        policy,
        max_steps=int(getattr(args, "max_turns", 8) or 8),
        tool_failure_prob=float(getattr(args, "tool_failure_prob", 0.0) or 0.0),
    )
    harvester = GRFTHarvester(runner, fact_extractor=fact_extractor)

    tasks_path = Path(getattr(args, "tasks", "") or "")
    tasks = load_harvest_tasks(
        tasks_path,
        max_tasks=int(getattr(args, "max_tasks", 4) or 4),
    )
    print(
        f"G-RFT harvest: tasks={len(tasks)} seed={args.seed_rollouts} "
        f"evo_rounds={args.evolution_rounds} branches={args.branches_per_round}"
    )
    verified, graph, stats = harvester.harvest(
        tasks,
        seed_rollouts_per_task=int(args.seed_rollouts),
        evolution_rounds=int(args.evolution_rounds),
        branches_per_round=int(args.branches_per_round),
    )
    sft_meta = export_verified_sft_jsonl(
        verified,
        out_dir,
        system_prompt=getattr(args, "system_prompt", None),
        val_ratio=float(getattr(args, "val_ratio", 0.1) or 0.1),
        seed=int(getattr(args, "seed", 42) or 42),
    )
    raw_path = out_dir / "trajectories.jsonl"
    from astradata.trajectories import export_trajectories_jsonl

    export_trajectories_jsonl(verified, raw_path)
    summary = {
        "out_dir": str(out_dir),
        "train_path": sft_meta["train_path"],
        "valid_path": sft_meta["valid_path"],
        "trajectories_path": str(raw_path),
        "stats": {
            "total_rollouts": stats.total_rollouts,
            "seed_verified": stats.seed_verified,
            "evolved_verified": stats.evolved_verified,
            "unique_verified": stats.unique_verified,
            "yield_multiplier": stats.yield_multiplier,
            "graph_nodes": stats.graph_nodes,
        },
        "graph_nodes": graph.num_nodes,
    }
    (out_dir / "harvest_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8",
    )
    print(
        f"G-RFT done: verified={stats.unique_verified} "
        f"yield×{stats.yield_multiplier} → {sft_meta['train_path']}"
    )
    return summary


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Live G-RFT harvest (frozen generator → SFT JSONL)")
    p.add_argument("--model", default="mlx-community/gemma-3-1b-it-4bit")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--tasks", default="", help="Optional JSONL of {id, scenario_idx, query}")
    p.add_argument("--max-tasks", type=int, default=4)
    p.add_argument("--seed-rollouts", type=int, default=2)
    p.add_argument("--evolution-rounds", type=int, default=1)
    p.add_argument("--branches-per-round", type=int, default=1)
    p.add_argument("--max-turns", type=int, default=8)
    p.add_argument("--max-tokens", type=int, default=64)
    p.add_argument("--temp", type=float, default=0.8)
    p.add_argument("--tool-failure-prob", type=float, default=0.0)
    p.add_argument("--rollout-backend", default="mlx", choices=("mlx", "openai", "local"))
    p.add_argument("--rollout-base-url", default="")
    p.add_argument("--rollout-api-key", default="")
    p.add_argument("--rollout-model", default="default")
    p.add_argument(
        "--fact-extractor",
        default="deterministic",
        choices=("deterministic", "llm"),
        help="deterministic (default) or optional LLM semantic aligner",
    )
    p.add_argument("--system-prompt", default=None)
    p.add_argument("--val-ratio", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    return p


def main(argv: Optional[list[str]] = None) -> None:
    args = build_argparser().parse_args(argv)
    run_grft_harvest(args)


if __name__ == "__main__":
    main()
