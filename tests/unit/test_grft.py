"""Unit tests for AstraData multi-turn trajectories and G-RFT (arXiv:2612.14636)."""
from __future__ import annotations

import json
import random
from pathlib import Path

from astradata.grft import (
    FactGraph,
    GRFTHarvester,
    canonical_state_key,
    default_extract_facts,
    make_agent_gym_prefix_runner,
)
from astradata.traj_convert import agrpo_dict_to_trajectory, turn_token_credits
from astradata.trajectories import (
    Trajectory,
    TrajectoryStep,
    export_trajectories_jsonl,
    export_verified_sft_jsonl,
    load_trajectories_jsonl,
)


def _step(turn: int, action: str, obs: str, reward: float = 0.0) -> TrajectoryStep:
    return TrajectoryStep(
        turn=turn,
        action=action,
        action_text=action,
        observation=obs,
        facts=default_extract_facts(action, obs),
        step_reward=reward,
    )


def test_trajectory_jsonl_roundtrip_and_sft_export(tmp_path: Path):
    t1 = Trajectory(
        task_id="order_delay_notify",
        prompt="Check order #8492 and email if delayed.",
        steps=(
            _step(0, "query_database", "Database result: order delayed", 0.5),
            _step(1, "send_email", "Email sent successfully", 0.5),
            _step(2, "finish_task", "Task marked complete", 2.0),
        ),
        outcome_reward=1.0,
        success=True,
    )
    t1_dup = Trajectory(
        task_id="order_delay_notify",
        prompt="Check order #8492 and email if delayed.",
        steps=t1.steps,
        outcome_reward=0.8,
        success=True,
        trajectory_id="dup-lower",
    )
    t2_fail = Trajectory(
        task_id="order_delay_notify",
        prompt="Check order #8492 and email if delayed.",
        steps=(_step(0, "finish_task", "Premature finish: incomplete", -1.0),),
        outcome_reward=0.0,
        success=False,
    )
    t3 = Trajectory(
        task_id="kb_refund_calc",
        prompt="Look up return policy and calculate 80% refund.",
        steps=(
            _step(0, "search_kb", "Knowledge base hit: 30-day policy", 0.5),
            _step(1, "calculate", "Calculation complete: $120", 0.5),
            _step(2, "finish_task", "Task marked complete", 2.0),
        ),
        outcome_reward=1.0,
        success=True,
    )

    raw_path = tmp_path / "trajs.jsonl"
    assert export_trajectories_jsonl([t1, t1_dup, t2_fail, t3], raw_path) == 4
    loaded = load_trajectories_jsonl(raw_path)
    assert len(loaded) == 4
    assert loaded[0].action_signature == ("query_database", "send_email", "finish_task")

    sft_dir = tmp_path / "sft"
    res = export_verified_sft_jsonl(
        loaded, sft_dir, system_prompt="You are a tool agent.", val_ratio=0.5, seed=0,
    )
    assert res["n_total"] == 2  # deduped t1 + t3; t2_fail dropped
    assert res["n_train"] == 1
    assert res["n_valid"] == 1

    row = json.loads((sft_dir / "train.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert row["messages"][0]["role"] == "system"
    assert row["messages"][1]["role"] == "user"
    assert row["messages"][2]["role"] == "assistant"
    assert row["messages"][3]["content"].startswith("Observation:")


def test_fact_graph_aligns_semantically_equivalent_states_across_orders():
    # Two rollouts discover facts A and B in opposite orders -> identical canonical state key.
    k1 = canonical_state_key("t1", ["search_kb:policy_a", "query_database:order_b"])
    k2 = canonical_state_key("t1", ["query_database:order_b", "search_kb:policy_a"])
    assert k1 == k2

    g = FactGraph()
    traj_ab = Trajectory(
        task_id="t1",
        prompt="p",
        steps=(
            _step(0, "search_kb", "policy_a"),
            _step(1, "query_database", "order_b"),
            _step(2, "finish_task", "done"),
        ),
        outcome_reward=1.0,
        success=True,
    )
    traj_ba = Trajectory(
        task_id="t1",
        prompt="p",
        steps=(
            _step(0, "query_database", "order_b"),
            _step(1, "search_kb", "policy_a"),
            _step(2, "send_email", "wrong_branch"),
        ),
        outcome_reward=0.0,
        success=False,
    )
    g.add_trajectory(traj_ab)
    g.add_trajectory(traj_ba)

    # Both root state (empty facts) and merged {policy_a, order_b} state align across trajectories.
    assert g.num_merges >= 2
    bps = g.select_branch_points("t1", top_k=5)
    assert bps
    # The merged state with both facts + divergent returns (1.0 vs 0.0) ranks above root.
    assert bps[0].state_key == k1
    assert bps[0].tried_actions == frozenset({"finish_task", "send_email"})


def test_advantage_weighted_entropy_prioritizes_divergent_and_partial_failed_states():
    g = FactGraph()
    # Saturated success-only task: score should be 0.
    sat = Trajectory(
        task_id="sat",
        prompt="p",
        steps=(_step(0, "finish_task", "done"),),
        outcome_reward=1.0,
        success=True,
    )
    g.add_trajectory(sat)
    assert g.select_branch_points("sat", top_k=2) == []

    # Task with a failed trajectory that already gathered a valid fact at step 0,
    # then failed at step 1 -> step 1 (branch_turn=1) should outrank empty root (branch_turn=0).
    partial_fail = Trajectory(
        task_id="rescue",
        prompt="p",
        steps=(
            _step(0, "query_database", "Database result: order delayed"),
            _step(1, "calculate", "Tool calculate was invalid or out of order."),
        ),
        outcome_reward=0.0,
        success=False,
    )
    g.add_trajectory(partial_fail)
    bps = g.select_branch_points("rescue", top_k=2)
    assert len(bps) == 2
    assert bps[0].branch_turn == 1
    assert bps[0].tried_actions == frozenset({"calculate"})
    assert len(bps[0].known_facts) >= 1


def test_grft_harvester_rescues_failed_prefixes_on_agent_gym(tmp_path: Path):
    """End-to-end G-RFT on MultiTurnAgentGym-v0 rescues failed prefixes into verified SFT."""
    from envs.agent_gym import ACTION_NAMES, SCENARIOS

    # Frozen imperfect generator:
    # - On turn 0, gets the right first tool with high probability.
    # - On turn 1+, makes a wrong tool choice unless that wrong action is in `avoid_actions`
    #   from the FactGraph (modeling G-RFT's branch-guided suffix exploration).
    rng = random.Random(7)
    tasks = [
        {"id": SCENARIOS[i]["id"], "scenario_idx": i, "query": SCENARIOS[i]["query"]}
        for i in range(4)
    ]
    req_by_id = {
        SCENARIOS[i]["id"]: [ACTION_NAMES[a] for a in SCENARIOS[i]["required_sequence"]]
        for i in range(4)
    }

    def frozen_policy(obs_text, prefix_steps, avoid_actions, turn_i):
        # Identify active scenario from query substring in obs_text.
        active_id = next(s["id"] for s in SCENARIOS if s["query"] in obs_text)
        seq = req_by_id[active_id]
        progress = 0
        for st in prefix_steps:
            if progress < len(seq) and st.action == seq[progress]:
                progress += 1
        target = seq[min(progress, len(seq) - 1)]

        # Without branch guidance on turn 1+, the frozen generator deterministically
        # picks a distracting wrong tool ("clarify_query"), failing seed rollouts.
        distractor = "clarify_query" if target != "clarify_query" else "retry_tool"
        if progress == 0:
            return target
        if distractor not in avoid_actions and progress == 1:
            return distractor
        # Once FactGraph marks `distractor` as already tried at this prefix state,
        # the frozen generator explores the correct continuation.
        if rng.random() < 0.95:
            return target
        return distractor

    runner = make_agent_gym_prefix_runner(frozen_policy, max_steps=6)
    harvester = GRFTHarvester(runner)
    verified, graph, stats = harvester.harvest(
        tasks,
        seed_rollouts_per_task=1,
        evolution_rounds=2,
        branches_per_round=2,
    )

    # Seed round fails all 4 tasks (wrong turn-1 tool), while G-RFT prefix continuation rescues them.
    assert stats.seed_verified == 0
    assert stats.evolved_verified >= 3
    assert stats.unique_verified == len(verified)
    assert all(t.success for t in verified)
    assert all(t.parent_trajectory_id is not None and t.branch_turn == 1 for t in verified)
    assert graph.num_nodes > 0

    sft_meta = export_verified_sft_jsonl(verified, tmp_path / "grft_sft")
    assert sft_meta["n_total"] == len(verified)
    assert sft_meta["n_train"] >= 1


def test_agrpo_dict_to_trajectory_and_token_turn_credit(tmp_path: Path):
    traj = {
        "case": {"id": "scenario_0", "query": "book a flight"},
        "episode_return": 2.0,
        "task_success": 1.0,
        "messages": [
            {"role": "assistant", "content": '{"tool":"search"}'},
            {"role": "user", "content": "Tool result:\nfound 2 flights"},
            {"role": "assistant", "content": '{"tool":"finish_task"}'},
        ],
        "tool_log": [{"tool": "search"}, {"tool": "finish_task"}],
        "turns": [
            {"prompt_ids": [1, 2], "comp_ids": [3, 4, 5, 6], "raw": '{"tool":"search"}'},
            {"prompt_ids": [1, 2, 3], "comp_ids": [7, 8], "raw": '{"tool":"finish_task"}'},
        ],
    }
    canon = agrpo_dict_to_trajectory(traj, outcome_reward=1.0)
    assert canon.task_id == "scenario_0"
    assert canon.success is True
    assert len(canon.steps) == 2
    assert canon.steps[0].observation == "Tool result:\nfound 2 flights"
    assert "_n_tokens" not in traj["turns"][0]
    assert canon.metadata["turn_token_counts"] == [4, 2]
    assert canon.metadata["total_comp_tokens"] == 6
    path = tmp_path / "traj.jsonl"
    assert export_trajectories_jsonl([canon], path) == 1
    loaded = load_trajectories_jsonl(path)
    assert loaded[0].steps[0].action == "search"

    # Leading user query in messages must NOT shift turn 0 observation off by one.
    traj_with_initial_user = {
        **traj,
        "messages": [
            {"role": "user", "content": "Initial query: book a flight"},
            {"role": "assistant", "content": '{"tool":"search"}'},
            {"role": "user", "content": "Tool result:\nfound 2 flights"},
            {"role": "assistant", "content": '{"tool":"finish_task"}'},
            {"role": "user", "content": "Tool result:\nbooked"},
        ],
    }
    canon2 = agrpo_dict_to_trajectory(traj_with_initial_user, outcome_reward=1.0)
    assert canon2.steps[0].observation == "Tool result:\nfound 2 flights"
    assert canon2.steps[1].observation == "Tool result:\nbooked"

    credits = turn_token_credits([1.0], [traj])
    assert len(credits) == 1 and len(credits[0]) == 2
    assert abs(credits[0][0] - (4 / 6)) < 1e-9
    assert abs(credits[0][1] - (2 / 6)) < 1e-9


def test_grft_harvest_policy_extracts_tool_json():
    from astrarl.grft_harvest import _extract_tool_json, make_frozen_rollout_policy

    assert '"tool"' in _extract_tool_json('Sure. {"tool": "search_flights", "q": "SFO"} ok')

    class _Stub:
        def generate(self, prompt, *, n, temperature, max_tokens):
            return ['{"tool": "lookup_order"}']

    policy = make_frozen_rollout_policy(_Stub(), temperature=0.0, max_tokens=16)
    out = policy("obs", (), frozenset({"bad_tool"}), 0)
    assert "lookup_order" in out
