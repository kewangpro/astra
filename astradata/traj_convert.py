"""Convert Agent-GRPO rollout dicts → canonical ``Trajectory`` rows."""
from __future__ import annotations

from typing import Any, Optional

from astradata.grft import default_extract_facts
from astradata.trajectories import Trajectory, TrajectoryStep


def agrpo_dict_to_trajectory(
    traj: dict[str, Any],
    *,
    outcome_reward: Optional[float] = None,
    fact_extractor=None,
) -> Trajectory:
    """Map an ``agrpo`` rollout dict (turns/messages/tool_log/case) to ``Trajectory``.

    Token counts from ``comp_ids`` are stamped into step metadata so trainers can
    apply token-accurate turn credit without re-tokenizing.
    """
    extract = fact_extractor or default_extract_facts
    case = traj.get("case") or {}
    task_id = str(case.get("id") or case.get("task_id") or "unknown")
    prompt = str(case.get("query") or case.get("prompt") or "")
    tool_log = list(traj.get("tool_log") or [])
    turns = list(traj.get("turns") or [])
    messages = list(traj.get("messages") or [])

    steps: list[TrajectoryStep] = []
    token_counts: list[int] = []
    asst_indices = [idx for idx, m in enumerate(messages) if m.get("role") == "assistant"]
    msg_users = [m for m in messages if m.get("role") in ("user", "tool")]

    for i, turn in enumerate(turns):
        action_text = str(turn.get("raw") or turn.get("action_json") or turn.get("action") or "")
        action = ""
        if i < len(tool_log):
            action = str(tool_log[i].get("tool") or tool_log[i].get("name") or "")
        if not action:
            action = str(turn.get("action_json") or turn.get("action") or action_text)[:80]

        observation = ""
        if isinstance(turn.get("observation"), str) and turn["observation"]:
            observation = turn["observation"]
        elif i < len(asst_indices):
            nxt = asst_indices[i] + 1
            if nxt < len(messages) and messages[nxt].get("role") in ("user", "tool"):
                observation = str(messages[nxt].get("content") or "")
        elif not asst_indices and i < len(msg_users):
            observation = str(msg_users[i].get("content") or "")

        comp_ids = turn.get("comp_ids") or []
        n_tokens = len(comp_ids) if isinstance(comp_ids, (list, tuple)) else 0
        token_counts.append(n_tokens)
        facts = tuple(extract(action, observation))
        steps.append(
            TrajectoryStep(
                turn=i,
                action=action,
                action_text=action_text,
                observation=observation,
                facts=facts,
                step_reward=float(turn.get("step_reward") or 0.0),
            )
        )

    success = bool(float(traj.get("task_success") or 0.0) >= 1.0)
    if outcome_reward is None:
        outcome_reward = 1.0 if success else float(traj.get("episode_return") or 0.0)

    return Trajectory(
        task_id=task_id,
        prompt=prompt,
        steps=tuple(steps),
        outcome_reward=float(outcome_reward),
        success=success,
        metadata={
            "source": "agrpo",
            "episode_return": float(traj.get("episode_return") or 0.0),
            "turn_token_counts": token_counts,
            "total_comp_tokens": int(sum(token_counts)),
        },
    )


def turn_token_credits(
    advantages: list[float],
    trajectories: list[dict[str, Any]],
) -> list[list[float]]:
    """Token-accurate per-turn credit: ``adv * (n_tokens_t / sum_t n_tokens)``.

    Falls back to uniform per-turn credit when a trajectory has zero tokens.
    """
    out: list[list[float]] = []
    for adv, traj in zip(advantages, trajectories):
        turns = list(traj.get("turns") or [])
        counts = [max(0, len(t.get("comp_ids") or [])) for t in turns]
        total = sum(counts)
        if total <= 0 or not counts:
            out.append([float(adv)] * len(turns))
            continue
        out.append([float(adv) * (c / total) for c in counts])
    return out
