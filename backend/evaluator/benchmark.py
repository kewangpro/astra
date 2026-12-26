"""
Gym player loaders, seeded suite rollouts, and tournament matching.

Authoritative mission gates live in AstraEval (``GymSuite`` / HSTU / routing).
This module owns checkpoint → player loading shared by suite eval, arena, and play.
"""
from __future__ import annotations

import gc
import os
import sys
from typing import Any, Optional

from backend.logging_config import get_logger

logger = get_logger(__name__)

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))


def _release_gpu_memory() -> None:
    """Free GPU-backed tensors from a failed/discarded model load. Best-effort —
    torch may not be importable or MPS may not be the active backend."""
    gc.collect()
    try:
        import torch
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
    except Exception:
        pass


def _load_env_kwargs(checkpoint_path: str) -> dict:
    """Read env_kwargs from train_config.json next to the checkpoint.

    Ensures the eval env matches the obs_type (and other kwargs) the
    model was actually trained with — e.g. obs_type='features' for Snake.
    """
    import json
    config_path = os.path.join(os.path.dirname(checkpoint_path), "train_config.json")
    if os.path.exists(config_path):
        try:
            with open(config_path) as f:
                return json.load(f).get("env_kwargs") or {}
        except Exception:
            pass
    return {}


def _tournament_env_kwargs(
    checkpoint_path: str,
    env_id: str,
    overlay: Optional[dict] = None,
) -> dict:
    """Per-checkpoint env, matching the model player.

    A shared tournament env used the first checkpoint's table for everyone.
    Pac-Man `9b49aa78` (pellet_reward=10) then lost to `ea4abb36` on the
    default 1-point dots while play — which loads this file — showed ~500.
    """
    kw = dict(_load_env_kwargs(checkpoint_path))
    if not kw and env_id == "Snake-v0":
        kw = {"obs_type": "features", "max_steps": 2000}
    if overlay:
        kw = {**kw, **overlay}
    if env_id == "Tetris-v0":
        kw["max_steps"] = min(int(kw.get("max_steps", 500)), 500)
    return kw


# Shared Rubik's Cube tournament task (solve rate on the same scrambles).
RUBIKS_TOURNAMENT_ENV_KWARGS = {"scramble_moves": 10, "max_steps": 100}

_LOOKAHEAD_TRAINER_TYPES = {"actor_critic", "lookahead_dqn", "lookahead_ppo", "lookahead_a2c"}
_AUTODIDACTIC_TRAINER_TYPE = "autodidactic_value"
# Rate metrics must use mean aggregation (solve_rate was incorrectly max'd).
_RATE_METRICS = frozenset({"task_success", "pass_rate", "success_rate", "solve_rate"})


def _is_autodidactic(checkpoint_path: str) -> bool:
    """True for a stage-2 value-net checkpoint (trainer_type.txt == autodidactic_value).

    These are played by beam search over value_net.pt, not by a policy, so they
    must not go through SB3 or the actor-critic loader.
    """
    tt_path = os.path.join(os.path.dirname(checkpoint_path), "trainer_type.txt")
    return os.path.exists(tt_path) and open(tt_path).read().strip() == _AUTODIDACTIC_TRAINER_TYPE


def _autodidactic_cfg(ckpt_dir: str) -> dict:
    import json

    path = os.path.join(ckpt_dir, "train_config.json")
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return json.load(f)


def _rubiks_tournament_eligible(checkpoint_path: str) -> bool:
    """True if this checkpoint belongs on the shared depth-10 Rubik arena.

    Policy models trained at scramble_moves < 10 score 0 forever on the fair
    arena and clutter the leaderboard. Beam value-net checkpoints are always
    eligible; policy checkpoints need train depth >= tournament depth.
    """
    if _is_autodidactic(checkpoint_path):
        return True
    cfg = _autodidactic_cfg(os.path.dirname(checkpoint_path))
    try:
        trained = int((cfg.get("env_kwargs") or {}).get("scramble_moves") or 0)
    except (TypeError, ValueError):
        trained = 0
    return trained >= int(RUBIKS_TOURNAMENT_ENV_KWARGS["scramble_moves"])


def _load_autodidactic_player(checkpoint_path: str):
    """BeamPlayer over value_net.pt, or None if the net file is missing."""
    import torch

    if _PROJECT_ROOT not in sys.path:
        sys.path.insert(0, _PROJECT_ROOT)
    from envs.rubiks_search import BeamPlayer, make_value_net

    ckpt_dir = os.path.dirname(checkpoint_path)
    vn_path = os.path.join(ckpt_dir, "value_net.pt")
    if not os.path.exists(vn_path):
        return None
    net = make_value_net()
    net.load_state_dict(torch.load(vn_path, map_location="cpu"))
    net.eval()
    cfg = _autodidactic_cfg(ckpt_dir)
    return BeamPlayer.from_net(
        net,
        beam_width=int(cfg.get("beam_width", 256)),
        max_steps=int(cfg.get("beam_max_steps", 12)),
    )


def _is_actor_critic(checkpoint_path: str) -> bool:
    """Return True if the checkpoint was saved by a custom PyTorch lookahead
    trainer (actor_critic, or one of the lookahead_dqn/ppo/a2c variants — all
    share the same ActorCriticNet checkpoint shape and get_next_states()-based
    rollout procedure, just trained differently)."""
    ckpt_dir = os.path.dirname(checkpoint_path)
    tt_path = os.path.join(ckpt_dir, "trainer_type.txt")
    if os.path.exists(tt_path):
        return open(tt_path).read().strip() in _LOOKAHEAD_TRAINER_TYPES
    # Also detect by file extension — .pth = PyTorch, .zip = SB3
    return checkpoint_path.endswith(".pth")


def _resolve_actor_critic_path(checkpoint_path: str) -> Optional[str]:
    pth = checkpoint_path.replace(".zip", ".pth") if checkpoint_path.endswith(".zip") else checkpoint_path
    if not pth.endswith(".pth"):
        pth = checkpoint_path
    return pth if os.path.exists(pth) else None


def load_player(checkpoint_path: str, *, env: Any = None) -> tuple[Any, str]:
    """Load a Gym policy / search player from a checkpoint.

    Returns ``(model, kind)`` where ``kind`` is ``"beam"``, ``"actor_critic"``,
    ``"sb3"``, or ``"none"``. Pass ``env`` for SB3 ``.load(..., env=env)`` (play);
    suite / tournament omit it.
    """
    if _PROJECT_ROOT not in sys.path:
        sys.path.insert(0, _PROJECT_ROOT)

    if _is_autodidactic(checkpoint_path):
        model = _load_autodidactic_player(checkpoint_path)
        return (model, "beam") if model is not None else (None, "none")

    if _is_actor_critic(checkpoint_path):
        pth = _resolve_actor_critic_path(checkpoint_path)
        if pth:
            import torch
            from envs.actor_critic_net import ActorCriticNet, Game2048ValueNet
            sys.modules["__main__"].ActorCriticNet = ActorCriticNet
            sys.modules["__main__"].Game2048ValueNet = Game2048ValueNet
            try:
                model = torch.load(pth, weights_only=False)
                model.eval()
                return model, "actor_critic"
            except Exception as exc:
                logger.warning("load_player: AC load failed %s: %s", pth, exc)

    from stable_baselines3 import PPO, SAC, A2C, DQN, TD3
    for cls in (PPO, DQN, SAC, A2C, TD3):
        try:
            model = cls.load(checkpoint_path, env=env) if env is not None else cls.load(checkpoint_path)
            return model, "sb3"
        except Exception:
            _release_gpu_memory()
            continue
    return None, "none"


def seeded_metric_rollout(
    checkpoint_path: str,
    env_id: str,
    *,
    seeds: list,
    primary_metric: str,
    env_kwargs: Optional[dict] = None,
) -> list:
    """Per-seed primary metric for AstraEval GymSuite.

    Wraps ``load_player`` (SB3, actor-critic, BeamPlayer) and resets with
    explicit seeds so suite eval stays reproducible and off the tournament
    ``2000+ep`` population.
    """
    import numpy as np
    import gymnasium as gym

    if _PROJECT_ROOT not in sys.path:
        sys.path.insert(0, _PROJECT_ROOT)
    from envs.register import register_for_env_id
    from envs.rubiks_search import BeamPlayer

    register_for_env_id(env_id)
    kw = dict(env_kwargs or _load_env_kwargs(checkpoint_path))
    model, kind = load_player(checkpoint_path)
    is_ac = kind == "actor_critic"

    scores: list = []
    is_rubiks = str(env_id).startswith("RubiksCube")
    for seed in seeds:
        if model is None:
            scores.append(0.0)
            continue
        env = gym.make(env_id, **kw)
        base = env.unwrapped
        obs, _ = env.reset(seed=int(seed))
        if isinstance(model, BeamPlayer):
            model.reset()
        done = truncated = False
        ep_info: dict = {}
        ep_reward = 0.0
        while not done and not truncated:
            if isinstance(model, BeamPlayer):
                action = int(model.next_action(base._cube))
            elif is_ac:
                import torch
                next_states = base.get_next_states() if hasattr(base, "get_next_states") else None
                if next_states:
                    acts = list(next_states.keys())
                    states = list(next_states.values())
                    with torch.no_grad():
                        st_t = torch.as_tensor(np.array(states), dtype=torch.float32)
                        val = model(st_t)
                        if isinstance(val, tuple):
                            val = val[1]
                        v = np.atleast_1d(val.squeeze().cpu().numpy())
                        action = acts[int(np.argmax(v))] if acts else 0
                else:
                    action = 0
            else:
                action, _ = model.predict(obs, deterministic=True)
            obs, r, done, truncated, info = env.step(action)
            ep_reward += float(r)
            if done or truncated:
                ep_info = info or {}
        env.close()

        if primary_metric == "solve_rate" or (
            is_rubiks and primary_metric in ("solve_rate", "solved")
        ):
            from envs.rubiks_cube_env import solved_cube
            scores.append(float(np.array_equal(base._cube, solved_cube())))
        elif primary_metric in ep_info:
            try:
                scores.append(float(ep_info[primary_metric]))
            except (TypeError, ValueError):
                scores.append(0.0)
        elif primary_metric == "lines_cleared" and hasattr(base, "_lines_cleared_episode"):
            scores.append(float(base._lines_cleared_episode))
        elif primary_metric == "food_eaten" and hasattr(base, "_food_eaten"):
            scores.append(float(base._food_eaten))
        elif primary_metric == "score" and hasattr(base, "_score"):
            scores.append(float(base._score))
        else:
            scores.append(float(ep_reward))
    return scores


def _nlp_loss_eval(checkpoint_path: str) -> dict:
    if not os.path.exists(checkpoint_path):
        return {"eval_loss": 999.0, "perplexity": 999.0}
    logger.info("nlp_loss_eval: reading loss for %s", checkpoint_path)
    meta_candidates = []
    if os.path.isdir(checkpoint_path):
        meta_candidates.append(os.path.join(checkpoint_path, "checkpoint_metadata.json"))
        meta_candidates.append(os.path.join(checkpoint_path, "best", "checkpoint_metadata.json"))
    parent_dir = os.path.dirname(checkpoint_path)
    meta_candidates.extend([
        os.path.join(parent_dir, "checkpoint_metadata.json"),
        os.path.join(parent_dir, "best", "checkpoint_metadata.json"),
        os.path.join(parent_dir, "..", "checkpoints", "best", "checkpoint_metadata.json"),
    ])

    for meta_path in meta_candidates:
        if os.path.isfile(meta_path):
            try:
                import json as _json, math as _math
                with open(meta_path, "r") as f:
                    meta = _json.load(f)
                raw_el = meta.get("eval_loss") or meta.get("loss") or meta.get("dpo_loss")
                if raw_el is not None:
                    el = float(raw_el)
                    perp = float(meta.get("perplexity", _math.exp(el) if el < 100 else 999.0))
                    return {"eval_loss": el, "perplexity": perp}
            except Exception:
                pass

    # Fallback to reading eval_loss/loss from telemetry.jsonl in mission dir
    tel_candidates = [
        os.path.join(parent_dir, "telemetry.jsonl"),
        os.path.join(parent_dir, "..", "telemetry.jsonl"),
        os.path.join(os.path.dirname(os.path.abspath(checkpoint_path)), "..", "telemetry.jsonl"),
    ]
    for tel_path in tel_candidates:
        if os.path.isfile(tel_path):
            try:
                import json as _json, math as _math
                best_el = None
                with open(tel_path, "r") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        evt = _json.loads(line)
                        if (evt.get("type") == "metric" or "name" in evt) and evt.get("name") in ("eval_loss", "loss", "dpo_loss"):
                            val = float(evt.get("value", 999.0))
                            if val < 900.0:
                                if best_el is None or val < best_el:
                                    best_el = val
                if best_el is not None:
                    perp = float(_math.exp(best_el) if best_el < 100 else 999.0)
                    return {"eval_loss": best_el, "perplexity": perp}
            except Exception:
                pass

    return {"eval_loss": 999.0, "perplexity": 999.0}


_PASS_RATE_METRICS = frozenset({
    "pass_rate",
    "model_routed_pass_rate",
    "static_pass_rate",
    "pass_rate_model_routed",
    "pass_rate_static",
    "pass_rate_blended",
})
_RPT_REWARD_METRICS = frozenset({"reward_rate", "rpt_reward_rate"})
_HSTU_METRICS = frozenset({"hr_at_10", "hr@10"})
_LSTM_METRICS = frozenset({"mae", "mae_ratio"})
_LOSS_METRICS = frozenset({"eval_loss", "loss", "dpo_loss", "train_loss"})
_CALIB_METRICS = frozenset({"brier", "ece", "nll"})

_METRIC_RANKED_DOMAINS = frozenset({
    "routing",
    "star",
    "nlp",
    "language",
    "text",
    "llm",
    "rlcd",
    "agrpo",
    "cpt",
    "rpt",
    "hstu",
    "lstm",
    "embed",
    "rerank",
    "ml",
    "prompt",
})


def is_lm_tournament_env(env_id: str) -> bool:
    """True for non-Gym metric-ranked arenas (routing / NLP / STaR / RLCD / CPT / RPT / HSTU / ...)."""
    d = (env_id or "").lower().strip()
    if not d:
        return False
    if d in _METRIC_RANKED_DOMAINS:
        return True
    if d.startswith("nlp"):
        return True
    if "routing" in d:
        return True
    return False


def lm_metric_to_score(
    metric_name: Optional[str],
    metric_value: Optional[float],
    *,
    checkpoint_path: str = "",
) -> tuple[float, str]:
    """Map a registry metric to a tournament score (higher is better).

    Returns ``(score, suite_id)``. Pass-rate / rate metrics → ×100; loss →
    ``100/(1+loss)``. Falls back to on-disk ``_nlp_loss_eval`` when needed.
    """
    name = (metric_name or "").strip().lower()
    if metric_value is not None and name in _RPT_REWARD_METRICS:
        return round(float(metric_value) * 100.0, 2), "rpt_prefix"
    if metric_value is not None and name in _HSTU_METRICS:
        return round(float(metric_value) * 100.0, 2), "hstu_hr10"
    if metric_value is not None and name in _LSTM_METRICS:
        mae = float(metric_value)
        return round(max(0.0, 100.0 / (1.0 + mae)), 2), "spy_return_mae"
    if metric_value is not None and name in _PASS_RATE_METRICS:
        return round(float(metric_value) * 100.0, 2), "routing_bare"
    if metric_value is not None and name in _LOSS_METRICS:
        el = float(metric_value)
        return round(max(0.0, 100.0 / (1.0 + el)), 2), "nlp_loss"
    if metric_value is not None and name in _CALIB_METRICS:
        # Lower Brier / ECE / NLL ranks higher. Do not treat Brier as a pass rate.
        cal = float(metric_value)
        return round(max(0.0, 100.0 / (1.0 + cal)), 2), "decision_calib"
    # Prefer pass_rate-shaped values in [0, 1] when name unknown but value set.
    if metric_value is not None and name and 0.0 <= float(metric_value) <= 1.0:
        return round(float(metric_value) * 100.0, 2), "routing_bare"
    eval_res = _nlp_loss_eval(checkpoint_path) if checkpoint_path else {"eval_loss": 999.0}
    el = float(eval_res.get("eval_loss", 999.0))
    return round(max(0.0, 100.0 / (1.0 + el)), 2), "nlp_loss"


def run_tournament_match(
    checkpoint_entries: list[dict],
    env_id: str = "Snake-v0",
    n_episodes: int = 10,
    env_kwargs: Optional[dict] = None,
) -> dict:
    """
    Run side-by-side tournament across multiple model checkpoints on fixed seeds.
    checkpoint_entries: list of {"id": str, "name": str, "path": str}
    """
    import numpy as np
    import gymnasium as gym

    suite_id = "rl_tournament"
    suite_rev = 1
    try:
        from astraeval.suites.gym import suite_id_for_env as _suite_id_for_env
        _mapped = _suite_id_for_env(env_id)
        if _mapped:
            suite_id = _mapped
    except Exception:
        pass
    if isinstance(env_kwargs, dict):
        suite_id = str(env_kwargs.get("suite_id") or suite_id)
        suite_rev = int(env_kwargs.get("suite_rev") or suite_rev)

    if is_lm_tournament_env(env_id):
        # LM arenas: rank from registered suite metrics (pass_rate / eval_loss).
        # One synthetic "episode" — live Mini bare_eval is too slow for the arena button.
        n_episodes = 1
        loaded_models = []
        suite_votes: list[str] = []
        for entry in checkpoint_entries:
            path = entry["path"]
            score, sid = lm_metric_to_score(
                entry.get("metric_name"),
                entry.get("metric_value"),
                checkpoint_path=path,
            )
            suite_votes.append(sid)
            loaded_models.append({
                "id": entry["id"],
                "name": entry.get("name", entry["id"]),
                "path": path,
                "is_ac": False,
                "model": None,
                "scores": [score],
            })
        if suite_votes:
            # Prefer routing_bare when any entry used pass_rate.
            suite_id = "routing_bare" if "routing_bare" in suite_votes else suite_votes[0]
    else:
        # Register custom environments
        from envs.register import register_for_env_id
        register_for_env_id(env_id)
        from envs.rubiks_search import BeamPlayer

        overlay = dict(env_kwargs) if env_kwargs else {}
        is_rubiks = env_id.startswith("RubiksCube")
        if is_rubiks:
            # One shared task for everyone: each checkpoint's own train_config
            # depth (3 for a DQN, 10 for a value net) made the leaderboard
            # compare different puzzles. Callers may still override via overlay.
            overlay = {**RUBIKS_TOURNAMENT_ENV_KWARGS, **overlay}

        loaded_models = []
        for entry in checkpoint_entries:
            path = entry["path"]
            if _is_actor_critic(path) and not path.endswith(".pth"):
                pth_cand = path.replace(".zip", ".pth")
                if os.path.exists(pth_cand):
                    path = pth_cand

            if is_rubiks and not _rubiks_tournament_eligible(path):
                logger.info(
                    "Tournament: skip Rubik checkpoint %s (train scramble < %s and not autodidactic)",
                    path, RUBIKS_TOURNAMENT_ENV_KWARGS["scramble_moves"],
                )
                continue

            m_obj, kind = load_player(path)
            if kind == "none":
                if _is_autodidactic(path):
                    logger.warning("Tournament: no value_net.pt beside %s; entry skipped", path)
                else:
                    logger.warning("Tournament: failed to load checkpoint %s", path)

            loaded_models.append({
                "id": entry["id"],
                "name": entry.get("name", entry["id"]),
                "path": path,
                "is_ac": kind == "actor_critic",
                "model": m_obj,
                "env_kwargs": _tournament_env_kwargs(path, env_id, overlay),
                "scores": [],
            })

        # Suite-owned tournament seeds (AstraEval); record suite_rev for champions.
        try:
            from astraeval.registry import tournament_seed as _suite_tournament_seed
        except Exception:  # pragma: no cover
            def _suite_tournament_seed(ep, suite_id="rl_tournament", suite_rev=1):
                return 2000 + ep

        for ep in range(n_episodes):
            seed = _suite_tournament_seed(ep, suite_id=suite_id, suite_rev=suite_rev)
            for m in loaded_models:
                if m["model"] is None:
                    m["scores"].append(0.0)
                    continue
                env = gym.make(env_id, **m["env_kwargs"])
                base_env = env.unwrapped
                obs, _ = env.reset(seed=seed)
                if isinstance(m["model"], BeamPlayer):
                    m["model"].reset()
                done, truncated = False, False
                ep_score = 0.0
                ep_reward = 0.0
                while not done and not truncated:
                    if isinstance(m["model"], BeamPlayer):
                        action = int(m["model"].next_action(base_env._cube))
                    elif m["is_ac"]:
                        import torch
                        next_states = base_env.get_next_states() if hasattr(base_env, "get_next_states") else None
                        if next_states:
                            acts = list(next_states.keys())
                            states = list(next_states.values())
                            with torch.no_grad():
                                st_t = torch.as_tensor(np.array(states), dtype=torch.float32)
                                val = m["model"](st_t)
                                if isinstance(val, tuple):
                                    val = val[1]
                                v = np.atleast_1d(val.squeeze().cpu().numpy())
                                action = acts[int(np.argmax(v))] if len(acts) > 0 else 0
                        else:
                            action = 0
                    else:
                        action, _ = m["model"].predict(obs, deterministic=True)

                    obs, r, done, truncated, info = env.step(action)
                    ep_reward += float(r)
                    if done or truncated:
                        if is_rubiks:
                            # Solved-or-not for every model: shaped reward is
                            # not comparable with a beam player's 0/1 outcome.
                            from envs.rubiks_cube_env import solved_cube
                            ep_score = float(np.array_equal(base_env._cube, solved_cube()))
                        elif hasattr(base_env, "_lines_cleared_episode"):
                            ep_score = float(base_env._lines_cleared_episode)
                        elif hasattr(base_env, "_food_eaten"):
                            ep_score = float(base_env._food_eaten)
                        elif hasattr(base_env, "_score"):
                            ep_score = float(base_env._score)
                        elif "score" in info:
                            ep_score = float(info["score"])
                        else:
                            ep_score = float(ep_reward)

                m["scores"].append(ep_score)
                env.close()

    # Calculate win rates & rankings
    wins = {m["id"]: 0.0 for m in loaded_models}
    for ep in range(n_episodes):
        ep_scores = [m["scores"][ep] for m in loaded_models]
        max_s = max(ep_scores) if ep_scores else 0.0
        winners = [m["id"] for m in loaded_models if m["scores"][ep] == max_s]
        if winners:
            share = 1.0 / len(winners)
            for w in winners:
                wins[w] += share

    leaderboard = []
    for m in loaded_models:
        scores = m["scores"]
        mean_s = float(np.mean(scores)) if scores else 0.0
        std_s = float(np.std(scores)) if scores else 0.0
        min_s = float(np.min(scores)) if scores else 0.0
        max_s = float(np.max(scores)) if scores else 0.0
        win_rate = round(float(wins[m["id"]] / max(1, n_episodes)), 3)
        leaderboard.append({
            "model_id": m["id"],
            "name": m["name"],
            "checkpoint_path": m["path"],
            "mean_score": round(mean_s, 2),
            "std_score": round(std_s, 2),
            "min_score": round(min_s, 2),
            "max_score": round(max_s, 2),
            "win_rate": win_rate,
            "scores": scores,
            "env_kwargs": m.get("env_kwargs") or {},
        })

    leaderboard.sort(key=lambda x: (x["mean_score"], x["win_rate"]), reverse=True)
    # Competition ranking: identical (mean, win_rate) share a rank; next rank skips.
    for idx, entry in enumerate(leaderboard):
        if idx > 0:
            prev = leaderboard[idx - 1]
            if (
                entry["mean_score"] == prev["mean_score"]
                and entry["win_rate"] == prev["win_rate"]
            ):
                entry["rank"] = prev["rank"]
                continue
        entry["rank"] = idx + 1

    # No champion on a full tie for first (same mean + win_rate). Real incident:
    # three Rubik beam nets all scored 1.0 / 33% and the stable sort crowned
    # whichever entry happened to be first in discovery order.
    champion_id = None
    if leaderboard:
        top = leaderboard[0]
        tied = [
            row for row in leaderboard
            if row["mean_score"] == top["mean_score"] and row["win_rate"] == top["win_rate"]
        ]
        if len(tied) == 1:
            champion_id = top["model_id"]

    return {
        "env_id": env_id,
        "episodes": n_episodes,
        "leaderboard": leaderboard,
        "champion_id": champion_id,
        "suite_id": suite_id,
        "suite_rev": suite_rev,
    }
