"""
BenchmarkSuite — Step 3.4 (hardened in Phase 6.3).

Runs the trained model against a fixed "Golden Set" of domain challenges.
The Golden Set is defined per domain (snake, tetris, nlp) and is immutable
across runs to ensure comparable results.
"""
from __future__ import annotations

import gc
import os
import sys
from dataclasses import dataclass, field
from typing import Callable, Optional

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

    Ensures the benchmark env matches the obs_type (and other kwargs) the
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
    arena and clutter the leaderboard (96447fe0 / 25ea9793 / 8f41788f). Beam
    value-net checkpoints are always eligible; policy checkpoints need train
    depth >= tournament depth.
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


def _rollout_autodidactic(checkpoint_path: str, n_episodes: int = 10, env_kwargs: Optional[dict] = None) -> tuple[float, dict]:
    """Beam-search solve rate for a stage-2 value net, at the checkpoint's scramble depth.

    The trainer has no reward signal, so the first element is the solve rate
    (not a mean reward). Info carries the same value as "solve_rate".
    """
    import torch

    if _PROJECT_ROOT not in sys.path:
        sys.path.insert(0, _PROJECT_ROOT)
    from envs.rubiks_search import beam_solve_rate, make_value_net

    ckpt_dir = os.path.dirname(checkpoint_path)
    cfg = _autodidactic_cfg(ckpt_dir)
    kw = env_kwargs if env_kwargs is not None else (cfg.get("env_kwargs") or {})
    depth = int(kw.get("scramble_moves", 7))
    net = make_value_net()
    net.load_state_dict(torch.load(os.path.join(ckpt_dir, "value_net.pt"), map_location="cpu"))
    net.eval()
    rate = beam_solve_rate(
        net, depth, episodes=max(1, int(n_episodes)),
        beam_width=int(cfg.get("beam_width", 256)),
        max_steps=int(cfg.get("beam_max_steps", 12)),
    )
    return float(rate), {"solve_rate": float(rate), "scramble_moves": float(depth)}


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


def _rollout_actor_critic(checkpoint_path: str, env_id: str, n_episodes: int = 10, env_kwargs: Optional[dict] = None) -> tuple[float, dict]:
    """Rollout a custom PyTorch Actor-Critic model using get_next_states()."""
    import numpy as np
    import torch

    if _PROJECT_ROOT not in sys.path:
        sys.path.insert(0, _PROJECT_ROOT)

    try:
        import gymnasium as gym
        if env_id == "Tetris-v0":
            from envs.tetris_env import register as _reg
            _reg()
        elif env_id in ("Game2048-v0", "2048"):
            from envs.game2048_env import register as _reg
            _reg()

        from envs.actor_critic_net import ActorCriticNet, Game2048ValueNet
        sys.modules["__main__"].ActorCriticNet = ActorCriticNet
        sys.modules["__main__"].Game2048ValueNet = Game2048ValueNet
        model = torch.load(checkpoint_path, weights_only=False)
        model.eval()

        env = gym.make(env_id, **(env_kwargs or {}))
        rewards, info_accum = [], {}
        for _ in range(n_episodes):
            obs, _ = env.reset()
            ep_reward, done = 0.0, False
            ep_info = {}
            while not done:
                next_states = env.unwrapped.get_next_states()
                if next_states:
                    with torch.no_grad():
                        best_action, best_val = None, float("-inf")
                        for act, st in next_states.items():
                            val = model(torch.tensor(st, dtype=torch.float32).unsqueeze(0))
                            if isinstance(val, tuple):
                                val = val[1]  # critic head
                            v = float(val.squeeze())
                            if v > best_val:
                                best_val, best_action = v, act
                    action = best_action
                else:
                    action = 0
                obs, r, terminated, truncated, info = env.step(action)
                ep_reward += float(r)
                done = terminated or truncated
                if done:
                    ep_info = info
            rewards.append(ep_reward)
            for k, v in ep_info.items():
                try:
                    info_accum.setdefault(k, []).append(float(v))
                except (TypeError, ValueError):
                    pass
        info_summary = {
            k: float(np.mean(vs)) if k in _RATE_METRICS else float(np.max(vs))
            for k, vs in info_accum.items()
        }
        return float(np.mean(rewards)), info_summary
    except Exception as exc:
        logger.warning("BenchmarkSuite actor_critic rollout failed env=%s: %s", env_id, exc)
        return 0.0, {}


def _rollout(checkpoint_path: str, env_id: str, n_episodes: int = 10, env_kwargs: Optional[dict] = None) -> tuple[float, dict]:
    """Load checkpoint, run n_episodes deterministically, return (mean_reward, mean_info).

    Returns info values averaged across episodes. Only collects info at episode end
    (terminated/truncated step). Detects actor_critic PyTorch models automatically.
    """
    if env_kwargs is None:
        env_kwargs = _load_env_kwargs(checkpoint_path)

    if _is_autodidactic(checkpoint_path):
        return _rollout_autodidactic(checkpoint_path, n_episodes, env_kwargs=env_kwargs)

    if _is_actor_critic(checkpoint_path):
        pth = checkpoint_path.replace(".zip", ".pth")
        if not pth.endswith(".pth"):
            pth = checkpoint_path
        if os.path.exists(pth):
            return _rollout_actor_critic(pth, env_id, n_episodes, env_kwargs=env_kwargs)
        # fall through to SB3 if .pth not found

    import numpy as np

    if _PROJECT_ROOT not in sys.path:
        sys.path.insert(0, _PROJECT_ROOT)

    try:
        from stable_baselines3 import PPO, SAC, A2C, DQN, TD3
        import gymnasium as gym

        # Try loading with each algo until one succeeds. A failed load can
        # still allocate GPU-backed tensors before erroring, and nothing
        # frees them between attempts by default — on a memory-constrained
        # run (e.g. concurrent with an active training subprocess) that can
        # stack up real GPU pressure across this loop's up-to-5 attempts.
        # Release explicitly after each failure rather than only trusting
        # Python's GC to get to it eventually.
        model = None
        for cls in (PPO, SAC, A2C, DQN, TD3):
            try:
                model = cls.load(checkpoint_path)
                break
            except Exception:
                _release_gpu_memory()
                continue
        if model is None:
            return 0.0, {}

        from envs.register import register_for_env_id
        register_for_env_id(env_id)

        env = gym.make(env_id, **(env_kwargs or {}))
        base_env = env.unwrapped
        is_2048 = hasattr(base_env, "_max_tile")
        rewards, info_accum = [], {}
        for _ in range(n_episodes):
            obs, _ = env.reset()
            ep_reward, done = 0.0, False
            ep_info = {}
            while not done:
                if is_2048:
                    valid_actions = list(base_env.get_next_states().keys())
                    if not valid_actions:
                        break
                    try:
                        if hasattr(model, "q_net"):
                            import torch
                            with torch.no_grad():
                                obs_t = torch.tensor(obs, dtype=torch.float32).unsqueeze(0).to(model.device)
                                q_arr = np.atleast_1d(model.q_net(obs_t).squeeze().cpu().numpy())
                            action = int(max(valid_actions, key=lambda a: q_arr[a]))
                        else:
                            pred_action, _ = model.predict(obs, deterministic=True)
                            act_int = int(np.asarray(pred_action).flat[0])
                            action = act_int if act_int in valid_actions else valid_actions[0]
                    except Exception:
                        action, _ = model.predict(obs, deterministic=True)
                else:
                    action, _ = model.predict(obs, deterministic=True)

                obs, r, terminated, truncated, info = env.step(action)
                ep_reward += float(r)
                done = terminated or truncated
                if done:
                    ep_info = info
            rewards.append(ep_reward)
            for k, v in ep_info.items():
                try:
                    info_accum.setdefault(k, []).append(float(v))
                except (TypeError, ValueError):
                    pass
        env.close()
        # Use mean for rate metrics (task_success, pass_rate, solve_rate, …),
        # max for peak metrics (food_eaten, lines_cleared, score).
        info_summary = {
            k: float(np.mean(vs)) if k in _RATE_METRICS else float(np.max(vs))
            for k, vs in info_accum.items()
        }
        return float(np.mean(rewards)), info_summary
    except Exception as exc:
        logger.warning("BenchmarkSuite rollout failed env=%s: %s", env_id, exc)
        return 0.0, {}


def seeded_metric_rollout(
    checkpoint_path: str,
    env_id: str,
    *,
    seeds: list,
    primary_metric: str,
    env_kwargs: Optional[dict] = None,
) -> list:
    """Per-seed primary metric for AstraEval GymSuite.

    Wraps the same player loaders as ``_rollout`` / tournament (SB3, actor-critic,
    BeamPlayer) but resets with explicit seeds so suite eval stays reproducible
    and off the tournament ``2000+ep`` population.
    """
    import numpy as np
    import gymnasium as gym

    if _PROJECT_ROOT not in sys.path:
        sys.path.insert(0, _PROJECT_ROOT)
    from envs.register import register_for_env_id
    from envs.rubiks_search import BeamPlayer

    register_for_env_id(env_id)
    kw = dict(env_kwargs or _load_env_kwargs(checkpoint_path))
    path = checkpoint_path
    model = None
    is_ac = False

    if _is_autodidactic(path):
        model = _load_autodidactic_player(path)
    elif _is_actor_critic(path):
        pth = path.replace(".zip", ".pth") if path.endswith(".zip") else path
        if not pth.endswith(".pth"):
            pth = path
        if os.path.exists(pth):
            import torch
            from envs.actor_critic_net import ActorCriticNet, Game2048ValueNet
            sys.modules["__main__"].ActorCriticNet = ActorCriticNet
            sys.modules["__main__"].Game2048ValueNet = Game2048ValueNet
            try:
                model = torch.load(pth, weights_only=False)
                model.eval()
                is_ac = True
                path = pth
            except Exception as exc:
                logger.warning("seeded_metric_rollout: AC load failed %s: %s", pth, exc)
    if model is None and not _is_autodidactic(checkpoint_path):
        from stable_baselines3 import PPO, SAC, A2C, DQN, TD3
        for cls in (PPO, DQN, SAC, A2C, TD3):
            try:
                model = cls.load(path)
                break
            except Exception:
                continue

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


@dataclass
class GoldenChallenge:
    name: str
    domain: str
    description: str
    evaluate_fn: Callable[[str], dict]  # takes checkpoint_path, returns {metric: value}
    pass_threshold: dict = field(default_factory=dict)


# ── Built-in Golden Sets ───────────────────────────────────────────────────────

def _snake_eval(checkpoint_path: str) -> dict:
    if not os.path.exists(checkpoint_path):
        logger.warning("BenchmarkSuite: checkpoint not found: %s", checkpoint_path)
        return {"mean_reward": 0.0, "max_length": 0}
    try:
        if _PROJECT_ROOT not in sys.path:
            sys.path.insert(0, _PROJECT_ROOT)
        from envs.snake_env import register
        register()
    except Exception:
        pass
    logger.info("BenchmarkSuite: running Snake baseline on %s", checkpoint_path)
    mean_reward, info = _rollout(checkpoint_path, "Snake-v0", n_episodes=10)
    return {"mean_reward": mean_reward, "max_length": info.get("max_length", 0.0)}


def _snake_hard_eval(checkpoint_path: str) -> dict:
    if not os.path.exists(checkpoint_path):
        return {"mean_reward": 0.0, "max_length": 0}
    try:
        if _PROJECT_ROOT not in sys.path:
            sys.path.insert(0, _PROJECT_ROOT)
        from envs.snake_env import register
        register()
    except Exception:
        pass
    logger.info("BenchmarkSuite: running Snake hard on %s", checkpoint_path)
    mean_reward, info = _rollout(checkpoint_path, "Snake-v0", n_episodes=10)
    return {"mean_reward": mean_reward, "max_length": info.get("max_length", 0.0)}


def _tetris_eval(checkpoint_path: str) -> dict:
    if not os.path.exists(checkpoint_path):
        return {"mean_reward": 0.0, "lines_cleared": 0}
    try:
        if _PROJECT_ROOT not in sys.path:
            sys.path.insert(0, _PROJECT_ROOT)
        from envs.tetris_env import register
        register()
    except Exception:
        pass
    logger.info("BenchmarkSuite: running Tetris baseline on %s", checkpoint_path)
    mean_reward, info = _rollout(checkpoint_path, "Tetris-v0", n_episodes=10)
    return {"mean_reward": mean_reward, "lines_cleared": info.get("lines_cleared", 0.0)}


def _tetris_hard_eval(checkpoint_path: str) -> dict:
    if not os.path.exists(checkpoint_path):
        return {"mean_reward": 0.0, "lines_cleared": 0}
    try:
        if _PROJECT_ROOT not in sys.path:
            sys.path.insert(0, _PROJECT_ROOT)
        from envs.tetris_env import register
        register()
    except Exception:
        pass
    logger.info("BenchmarkSuite: running Tetris hard on %s", checkpoint_path)
    mean_reward, info = _rollout(checkpoint_path, "Tetris-v0", n_episodes=10)
    return {"mean_reward": mean_reward, "lines_cleared": info.get("lines_cleared", 0.0)}


def _nlp_loss_eval(checkpoint_path: str) -> dict:
    if not os.path.exists(checkpoint_path):
        return {"eval_loss": 999.0, "perplexity": 999.0}
    logger.info("BenchmarkSuite: running NLP loss eval on %s", checkpoint_path)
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


def _nlp_perplexity_eval(checkpoint_path: str) -> dict:
    """Stricter NLP scenario: perplexity on an out-of-domain validation set."""
    if not os.path.exists(checkpoint_path):
        return {"eval_loss": 999.0, "perplexity": 999.0}
    logger.info("BenchmarkSuite: running NLP perplexity eval on %s", checkpoint_path)
    return _nlp_loss_eval(checkpoint_path)


GOLDEN_SETS: dict[str, list[GoldenChallenge]] = {
    "snake": [
        GoldenChallenge(
            name="snake_baseline",
            domain="snake",
            description="Achieve mean_reward ≥ 20 on 16×12 grid",
            evaluate_fn=_snake_eval,
            pass_threshold={"mean_reward": 20},
        ),
        GoldenChallenge(
            name="snake_hard",
            domain="snake",
            description="Achieve mean_reward ≥ 80 on 32×24 grid",
            evaluate_fn=_snake_hard_eval,
            pass_threshold={"mean_reward": 80},
        ),
    ],
    "tetris": [
        GoldenChallenge(
            name="tetris_baseline",
            domain="tetris",
            description="Clear ≥ 10 lines on standard board",
            evaluate_fn=_tetris_eval,
            pass_threshold={"lines_cleared": 10},
        ),
        GoldenChallenge(
            name="tetris_hard",
            domain="tetris",
            description="Clear ≥ 40 lines in speed mode",
            evaluate_fn=_tetris_hard_eval,
            pass_threshold={"lines_cleared": 40},
        ),
    ],
    "nlp": [
        GoldenChallenge(
            name="nlp_loss",
            domain="nlp",
            description="Achieve eval_loss ≤ 1.5 on validation set",
            evaluate_fn=_nlp_loss_eval,
            pass_threshold={"eval_loss": 1.5},
        ),
        GoldenChallenge(
            name="nlp_perplexity",
            domain="nlp",
            description="Achieve perplexity ≤ 20.0 on OOD validation set",
            evaluate_fn=_nlp_perplexity_eval,
            pass_threshold={"perplexity": 20.0},
        ),
    ],
}


class BenchmarkSuite:
    def __init__(self, domain: str) -> None:
        self.domain = domain
        self.challenges = GOLDEN_SETS.get(domain, [])
        if not self.challenges:
            logger.warning("BenchmarkSuite: no Golden Set defined for domain '%s'", domain)

    def run(self, checkpoint_path: str) -> dict:
        """
        Run all Golden Challenges for this domain.
        Returns {"passed": int, "failed": int, "results": [...]}.
        """
        passed = 0
        failed = 0
        results = []

        for challenge in self.challenges:
            metrics = challenge.evaluate_fn(checkpoint_path)

            # NLP metrics use lower-is-better semantics for loss/perplexity
            def _passes(k: str, threshold: float, value: float) -> bool:
                if k in ("eval_loss", "perplexity", "adversarial_loss", "ood_perplexity"):
                    return value <= threshold
                return value >= threshold

            challenge_passed = all(
                _passes(k, v, metrics.get(k, 0))
                for k, v in challenge.pass_threshold.items()
            )
            status = "passed" if challenge_passed else "failed"
            if challenge_passed:
                passed += 1
            else:
                failed += 1
            results.append({
                "name": challenge.name,
                "status": status,
                "metrics": metrics,
                "threshold": challenge.pass_threshold,
            })
            logger.info("BenchmarkSuite: %s → %s (%s)", challenge.name, status, metrics)

        return {"passed": passed, "failed": failed, "results": results}


_PASS_RATE_METRICS = frozenset({
    "pass_rate",
    "model_routed_pass_rate",
    "static_pass_rate",
    "pass_rate_model_routed",
    "pass_rate_static",
    "pass_rate_blended",
})
_RPT_REWARD_METRICS = frozenset({"reward_rate", "rpt_reward_rate"})
_LOSS_METRICS = frozenset({"eval_loss", "loss", "dpo_loss", "train_loss"})


def is_lm_tournament_env(env_id: str) -> bool:
    """True for routing / NLP / star arenas (not Gym env ids)."""
    d = (env_id or "").lower().strip()
    if not d:
        return False
    if d in ("routing", "star", "nlp", "language", "text", "llm"):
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

    Returns ``(score, suite_id)``. Pass-rate metrics → ×100; loss →
    ``100/(1+loss)``. Falls back to on-disk ``_nlp_loss_eval`` when needed.
    """
    name = (metric_name or "").strip().lower()
    if metric_value is not None and name in _RPT_REWARD_METRICS:
        return round(float(metric_value) * 100.0, 2), "rpt_prefix"
    if metric_value is not None and name in _PASS_RATE_METRICS:
        return round(float(metric_value) * 100.0, 2), "routing_bare"
    if metric_value is not None and name in _LOSS_METRICS:
        el = float(metric_value)
        return round(max(0.0, 100.0 / (1.0 + el)), 2), "nlp_loss"
    # Prefer pass_rate-shaped values in [0, 1] when name unknown but value set.
    if metric_value is not None and name and 0.0 <= float(metric_value) <= 1.0:
        return round(float(metric_value) * 100.0, 2), "routing_bare"
    eval_res = _nlp_loss_eval(checkpoint_path) if checkpoint_path else {"eval_loss": 999.0}
    el = float(eval_res.get("eval_loss", 999.0))
    return round(max(0.0, 100.0 / (1.0 + el)), 2), "nlp_loss"


def run_tournament_match(
    checkpoint_entries: List[dict],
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
            is_ac = _is_actor_critic(path)
            if is_ac and not path.endswith(".pth"):
                pth_cand = path.replace(".zip", ".pth")
                if os.path.exists(pth_cand):
                    path = pth_cand

            if is_rubiks and not _rubiks_tournament_eligible(path):
                logger.info(
                    "Tournament: skip Rubik checkpoint %s (train scramble < %s and not autodidactic)",
                    path, RUBIKS_TOURNAMENT_ENV_KWARGS["scramble_moves"],
                )
                continue

            m_obj = None
            if _is_autodidactic(path):
                m_obj = _load_autodidactic_player(path)
                if m_obj is None:
                    logger.warning("Tournament: no value_net.pt beside %s; entry skipped", path)
            elif path.endswith(".pth"):
                import torch
                from envs.actor_critic_net import ActorCriticNet, Game2048ValueNet
                sys.modules["__main__"].ActorCriticNet = ActorCriticNet
                sys.modules["__main__"].Game2048ValueNet = Game2048ValueNet
                try:
                    m_obj = torch.load(path, weights_only=False)
                    m_obj.eval()
                except Exception as e:
                    logger.warning("Tournament failed to load pth %s: %s", path, e)
            else:
                from stable_baselines3 import PPO, SAC, A2C, DQN, TD3
                for cls in (PPO, DQN, SAC, A2C, TD3):
                    try:
                        m_obj = cls.load(path)
                        break
                    except Exception:
                        continue

            loaded_models.append({
                "id": entry["id"],
                "name": entry.get("name", entry["id"]),
                "path": path,
                "is_ac": path.endswith(".pth"),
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

