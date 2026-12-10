"""G-RFT: Graph-based Rejection Sampling Fine-Tuning (arXiv:2612.14636).

Implements the cross-trajectory fact graph, advantage-weighted action entropy
branch selector, and iterative frozen-generator prefix-continuation harvester
that turns both successful and failed multi-turn rollouts into verified SFT
datasets for ``AstraTune`` (no token logprobs required).
"""
from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Optional, Sequence

from astradata.trajectories import (
    Trajectory,
    TrajectoryStep,
    deduplicate_verified_trajectories,
)

FactExtractor = Callable[[str, str], Sequence[str]]
PrefixRunner = Callable[[dict[str, Any], tuple[TrajectoryStep, ...], frozenset[str]], Trajectory]

_WHITESPACE_RE = re.compile(r"\s+")
_FAIL_MARKERS = ("invalid", "out of order", "failed", "error", "premature")


def default_extract_facts(action: str, observation: str) -> tuple[str, ...]:
    """Deterministic, zero-LLM fact extractor for structured tool observations.

    Failed/invalid tool observations contribute no new positive state facts so
    dead-end tool calls do not fragment equivalent information states.
    """
    obs = _WHITESPACE_RE.sub(" ", (observation or "").strip())
    act = (action or "").strip().lower()
    if not obs:
        return ()
    low = obs.lower()
    if any(m in low for m in _FAIL_MARKERS):
        return ()
    # Extract the concise tool-result clause (skip dynamic step-budget counters).
    clauses = [c.strip() for c in re.split(r"[\n|;]+", obs) if c.strip()]
    facts: list[str] = []
    for clause in clauses:
        cl = clause.lower()
        if cl.startswith(("steps left:", "step ", "progress:", "remaining", "query:")):
            continue
        if cl.startswith("last tool result:"):
            clause = clause.split(":", 1)[1].strip()
            cl = clause.lower()
            if not clause or any(m in cl for m in _FAIL_MARKERS):
                continue
        facts.append(f"{act}:{cl[:120]}")
    if not facts and act:
        facts.append(f"{act}:ok")
    return tuple(dict.fromkeys(facts))


def canonical_state_key(task_id: str, facts: Iterable[str]) -> str:
    """Hash ``(task_id, sorted unique facts)`` so semantically equivalent states merge."""
    ordered = sorted({f.strip().lower() for f in facts if f and f.strip()})
    h = hashlib.sha256()
    h.update(str(task_id).encode("utf-8"))
    for f in ordered:
        h.update(b"\x1f")
        h.update(f.encode("utf-8"))
    return h.hexdigest()[:16]


@dataclass
class _EdgeStats:
    action: str
    returns: list[float] = field(default_factory=list)
    child_states: set[str] = field(default_factory=set)

    @property
    def count(self) -> int:
        return len(self.returns)

    @property
    def mean_return(self) -> float:
        return sum(self.returns) / len(self.returns) if self.returns else 0.0


@dataclass
class _StateNode:
    state_key: str
    task_id: str
    facts: frozenset[str]
    edges: dict[str, _EdgeStats] = field(default_factory=dict)
    # List of (trajectory_id, prefix_len, parent_success, parent_reward) arriving here.
    arrivals: list[tuple[str, int, bool, float]] = field(default_factory=list)

    @property
    def total_visits(self) -> int:
        return sum(e.count for e in self.edges.values())


@dataclass(frozen=True)
class BranchPoint:
    """High-leverage continuation point selected from the cross-trajectory graph."""

    task_id: str
    state_key: str
    trajectory_id: str
    branch_turn: int  # number of prefix steps to retain (0..len(steps))
    score: float
    tried_actions: frozenset[str]
    known_facts: frozenset[str]


class FactGraph:
    """Cross-trajectory information graph for G-RFT prefix-continuation selection."""

    def __init__(
        self,
        *,
        fact_extractor: Optional[FactExtractor] = None,
        info_gain_weight: float = 0.25,
    ) -> None:
        self._fact_extractor: FactExtractor = fact_extractor or default_extract_facts
        self._info_gain_weight = float(info_gain_weight)
        self._nodes: dict[str, _StateNode] = {}
        self._trajectories: dict[str, Trajectory] = {}
        self._merge_events: int = 0

    @property
    def num_nodes(self) -> int:
        return len(self._nodes)

    @property
    def num_merges(self) -> int:
        return self._merge_events

    @property
    def trajectories(self) -> list[Trajectory]:
        return list(self._trajectories.values())

    def get_trajectory(self, trajectory_id: str) -> Optional[Trajectory]:
        return self._trajectories.get(trajectory_id)

    def add_trajectory(self, traj: Trajectory) -> None:
        """Insert a trajectory (successful or failed) into the cross-trajectory graph."""
        if traj.trajectory_id in self._trajectories:
            return
        self._trajectories[traj.trajectory_id] = traj

        # Compute cumulative facts per turn (turn 0 = empty pre-action state).
        step_fact_sets: list[frozenset[str]] = [frozenset()]
        running: set[str] = set()
        for step in traj.steps:
            extracted = step.facts if step.facts else tuple(self._fact_extractor(step.action, step.observation))
            running.update(f.strip().lower() for f in extracted if f and f.strip())
            step_fact_sets.append(frozenset(running))

        final_fact_count = max(1, len(step_fact_sets[-1]))

        for idx, step in enumerate(traj.steps):
            facts_before = step_fact_sets[idx]
            facts_after = step_fact_sets[idx + 1]
            s_key = canonical_state_key(traj.task_id, facts_before)
            next_key = canonical_state_key(traj.task_id, facts_after)

            node = self._nodes.get(s_key)
            if node is None:
                node = _StateNode(
                    state_key=s_key,
                    task_id=traj.task_id,
                    facts=facts_before,
                )
                self._nodes[s_key] = node
            elif node.arrivals and all(a[0] != traj.trajectory_id for a in node.arrivals):
                self._merge_events += 1

            node.arrivals.append((traj.trajectory_id, idx, traj.success, float(traj.outcome_reward)))

            # Observed return combines downstream outcome + normalized new facts gained after this turn.
            downstream_gain = max(0, len(step_fact_sets[-1] - facts_before)) / float(final_fact_count)
            observed_return = float(traj.outcome_reward) + self._info_gain_weight * downstream_gain

            act_key = (step.action or "").strip().lower()
            edge = node.edges.get(act_key)
            if edge is None:
                edge = _EdgeStats(action=act_key)
                node.edges[act_key] = edge
            edge.returns.append(observed_return)
            edge.child_states.add(next_key)

    def advantage_weighted_action_entropy(self, state_key: str) -> float:
        """Compute advantage-weighted action entropy at ``state_key``.

        Combines semantic action entropy with mean |advantage| across outgoing
        actions so nodes where actions diverge in *both* semantics and return
        rank highest. Failed partial-progress states with a single tried action
        still receive a positive exploration score proportional to accumulated
        facts so G-RFT continues from partial evidence instead of discarding it.
        """
        node = self._nodes.get(state_key)
        if node is None or not node.edges:
            return 0.0
        total = node.total_visits
        if total <= 0:
            return 0.0

        edges = list(node.edges.values())
        probs = [e.count / float(total) for e in edges]
        mean_returns = [e.mean_return for e in edges]
        node_baseline = sum(p * r for p, r in zip(probs, mean_returns))

        # All outgoing rollouts already succeeded cleanly and uniformly -> saturated.
        all_arrivals_succeeded = bool(node.arrivals) and all(a[2] for a in node.arrivals)
        if all_arrivals_succeeded and len(edges) == 1:
            return 0.0

        if len(edges) == 1:
            # Single tried action on a failed/mixed partial state: prioritize
            # deeper fact-rich prefixes where continuing an alternative suffix
            # can rescue the trajectory.
            has_failure = any(not a[2] for a in node.arrivals)
            if not has_failure:
                return 0.0
            fact_bonus = 0.25 + 0.20 * len(node.facts)
            return fact_bonus / math.sqrt(float(total))

        # Multi-action divergence: advantage-weighted Shannon entropy.
        raw_weights = [
            p * (abs(r - node_baseline) + 0.1)
            for p, r in zip(probs, mean_returns)
        ]
        w_sum = sum(raw_weights)
        if w_sum <= 0.0:
            return 0.0
        norm_w = [w / w_sum for w in raw_weights]
        entropy = -sum(w * math.log(w) for w in norm_w if w > 0.0)
        mean_abs_adv = sum(p * abs(r - node_baseline) for p, r in zip(probs, mean_returns))
        # Reward states that carry verified intermediate facts + return divergence.
        fact_scale = 1.0 + 0.15 * len(node.facts)
        return entropy * (1.0 + mean_abs_adv) * fact_scale

    def select_branch_points(
        self,
        task_id: str,
        *,
        top_k: int = 2,
    ) -> list[BranchPoint]:
        """Rank top-K continuation points for ``task_id`` across all trajectories."""
        candidates: list[BranchPoint] = []
        for s_key, node in self._nodes.items():
            if node.task_id != task_id or not node.arrivals:
                continue
            score = self.advantage_weighted_action_entropy(s_key)
            if score <= 0.0:
                continue
            # Prefer a prefix with fewest turns (concise parent prefix) and highest reward.
            best_arrival = min(
                node.arrivals,
                key=lambda a: (a[1], -a[3], a[0]),
            )
            traj_id, branch_turn, _, _ = best_arrival
            candidates.append(
                BranchPoint(
                    task_id=task_id,
                    state_key=s_key,
                    trajectory_id=traj_id,
                    branch_turn=branch_turn,
                    score=score,
                    tried_actions=frozenset(node.edges.keys()),
                    known_facts=node.facts,
                )
            )
        candidates.sort(key=lambda bp: (-bp.score, -len(bp.known_facts), bp.branch_turn, bp.state_key))
        return candidates[: max(0, int(top_k))]


@dataclass(frozen=True)
class HarvestStats:
    total_rollouts: int
    seed_rollouts: int
    evolved_rollouts: int
    seed_verified: int
    evolved_verified: int
    unique_verified: int
    graph_nodes: int
    graph_merges: int

    @property
    def yield_multiplier(self) -> float:
        if self.seed_verified <= 0:
            return float(self.unique_verified)
        return round(self.unique_verified / float(self.seed_verified), 3)


class GRFTHarvester:
    """Iterative G-RFT trajectory synthesizer using a frozen generator + verifier."""

    def __init__(
        self,
        runner: PrefixRunner,
        *,
        fact_extractor: Optional[FactExtractor] = None,
        info_gain_weight: float = 0.25,
    ) -> None:
        self._runner = runner
        self._fact_extractor = fact_extractor
        self._info_gain_weight = float(info_gain_weight)

    def harvest(
        self,
        tasks: Sequence[dict[str, Any]],
        *,
        seed_rollouts_per_task: int = 2,
        evolution_rounds: int = 2,
        branches_per_round: int = 2,
    ) -> tuple[list[Trajectory], FactGraph, HarvestStats]:
        """Run seed rollouts + graph-guided prefix continuations; return verified SFT set."""
        graph = FactGraph(
            fact_extractor=self._fact_extractor,
            info_gain_weight=self._info_gain_weight,
        )
        all_trajs: list[Trajectory] = []
        seed_trajs: list[Trajectory] = []
        evolved_trajs: list[Trajectory] = []

        # Round 0: independent seed rollouts (both successes and failures enter the graph).
        for task in tasks:
            for _ in range(max(1, int(seed_rollouts_per_task))):
                traj = self._runner(task, (), frozenset())
                graph.add_trajectory(traj)
                all_trajs.append(traj)
                seed_trajs.append(traj)

        # Rounds 1..R: select high-entropy / high-advantage branch points and continue suffixes.
        for _round in range(max(0, int(evolution_rounds))):
            for task in tasks:
                task_id = str(task.get("id") or task.get("task_id") or "")
                branch_points = graph.select_branch_points(
                    task_id, top_k=max(1, int(branches_per_round)),
                )
                for bp in branch_points:
                    parent = graph.get_trajectory(bp.trajectory_id)
                    if parent is None:
                        continue
                    prefix = parent.steps[: bp.branch_turn]
                    child = self._runner(task, prefix, bp.tried_actions)
                    # Stamp lineage metadata when runner left it empty.
                    if child.parent_trajectory_id is None:
                        child = Trajectory(
                            task_id=child.task_id,
                            prompt=child.prompt,
                            steps=child.steps,
                            outcome_reward=child.outcome_reward,
                            success=child.success,
                            parent_trajectory_id=parent.trajectory_id,
                            branch_turn=bp.branch_turn,
                            metadata={
                                **dict(child.metadata or {}),
                                "branch_state_key": bp.state_key,
                                "branch_score": round(bp.score, 4),
                            },
                        )
                    graph.add_trajectory(child)
                    all_trajs.append(child)
                    evolved_trajs.append(child)

        seed_verified = len(deduplicate_verified_trajectories(seed_trajs))
        verified = deduplicate_verified_trajectories(all_trajs)
        evolved_verified = max(0, len(verified) - seed_verified)
        stats = HarvestStats(
            total_rollouts=len(all_trajs),
            seed_rollouts=len(seed_trajs),
            evolved_rollouts=len(evolved_trajs),
            seed_verified=seed_verified,
            evolved_verified=evolved_verified,
            unique_verified=len(verified),
            graph_nodes=graph.num_nodes,
            graph_merges=graph.num_merges,
        )
        return verified, graph, stats


def make_agent_gym_prefix_runner(
    policy_fn: Callable[[str, tuple[TrajectoryStep, ...], frozenset[str], int], str],
    *,
    max_steps: int = 8,
    tool_failure_prob: float = 0.0,
) -> PrefixRunner:
    """Build a ``PrefixRunner`` backed by Astra's ``MultiTurnAgentGym-v0`` (text mode).

    Deterministically replays ``prefix_steps`` into a fresh ``AgentToolGym``
    configured with ``task["scenario_idx"]``, then invokes ``policy_fn`` for
    each remaining suffix turn. At the branch turn (first suffix step), passes
    ``avoid_actions`` from the ``FactGraph`` so the frozen generator explores
    untried alternatives instead of repeating a failed action.
    """
    from envs.agent_gym import AgentToolGym

    def _run(
        task: dict[str, Any],
        prefix_steps: tuple[TrajectoryStep, ...],
        avoid_actions: frozenset[str],
    ) -> Trajectory:
        scenario_idx = int(task["scenario_idx"])
        task_id = str(task.get("id") or f"scenario_{scenario_idx}")
        env = AgentToolGym(
            max_steps=max_steps,
            obs_mode="text",
            scenario_idx=scenario_idx,
            tool_failure_prob=tool_failure_prob,
        )
        obs, info = env.reset()
        prompt = str(info.get("dialogue", {}).get("query") or task.get("query") or obs)
        steps: list[TrajectoryStep] = []
        terminated = False
        truncated = False

        # 1. Deterministic prefix replay.
        for turn_i, pstep in enumerate(prefix_steps):
            obs, reward, terminated, truncated, info = env.step(pstep.action)
            res_text = str(info.get("last_tool_result") or obs)
            act_name = str(info.get("last_action_name") or pstep.action)
            steps.append(
                TrajectoryStep(
                    turn=turn_i,
                    action=act_name,
                    action_text=pstep.action_text or act_name,
                    observation=res_text,
                    facts=default_extract_facts(act_name, res_text),
                    step_reward=float(reward),
                )
            )
            if terminated or truncated:
                break

        # 2. Suffix continuation from frozen policy.
        branch_turn = len(steps)
        while not (terminated or truncated) and len(steps) < max_steps:
            turn_i = len(steps)
            avoid_here = avoid_actions if turn_i == branch_turn else frozenset()
            action_text = str(policy_fn(str(obs), tuple(steps), avoid_here, turn_i)).strip()
            obs, reward, terminated, truncated, info = env.step(action_text)
            res_text = str(info.get("last_tool_result") or obs)
            act_name = str(info.get("last_action_name") or action_text)
            steps.append(
                TrajectoryStep(
                    turn=turn_i,
                    action=act_name,
                    action_text=action_text,
                    observation=res_text,
                    facts=default_extract_facts(act_name, res_text),
                    step_reward=float(reward),
                )
            )

        success = bool(float(info.get("task_success", 0.0)) >= 1.0)
        outcome_reward = 1.0 if success else 0.0
        env.close()
        return Trajectory(
            task_id=task_id,
            prompt=prompt,
            steps=tuple(steps),
            outcome_reward=outcome_reward,
            success=success,
            metadata={"scenario_idx": scenario_idx},
        )

    return _run
