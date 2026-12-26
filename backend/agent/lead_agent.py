"""
LeadAgent — Step 3.1 orchestrator.

Wraps the inference provider with:
- System prompts for strategic goal decomposition
- Structured output parsing (JSON schema retry on parse error)
- Smart KV cache for context management
- Prefix caching for real-time log analysis
"""
from __future__ import annotations

import json
from typing import Optional

from backend.agent.inference.base import InferenceProvider, Message, GenerationConfig
from backend.agent.kv_cache import SmartKVCache
from backend.agent.task_catalog import format_task_pairs, task_type_enum
from backend.logging_config import get_logger

logger = get_logger(__name__)

_PLANNING_SYSTEM = """\
You are ASTRA's Lead Agent — an autonomous ML training strategist.
Your job is to decompose a high-level training goal into a concrete plan.

Always respond with valid JSON. Think step by step before committing to a plan.
Consider the task-algorithm pairs below, then hyperparameters, curriculum phases, and how you will measure success against the target metric.

Task is the objective. Algorithm is the update rule. task_type is the worker for that algorithm. Only Environment RL may switch among PPO, DQN, A2C, SAC, and TD3. Every other algorithm stays fixed for the mission. Rejection sampling is supervised fine-tuning. GRPO and DPO are reinforcement fine-tuning. Agent GRPO (agrpo) is agentic RL — multi-turn tool trajectories, not single-turn routing GRPO.
""" + format_task_pairs() + """

For ml tasks, always include "dataset_path" in hyperparameters. Use the sklearn dataset name
(e.g. "iris", "digits", "breast_cancer", "wine") for built-in datasets, or a file path for
custom datasets.

For mlx_lora tasks (Apple Silicon MLX fine-tuning), include "dataset" as a top-level field
with "train" and "valid" JSONL paths. Hyperparameters: base_model, lora_rank, lora_scale,
lora_dropout, num_layers, batch_size, learning_rate, iters, mask_prompt.

For hstu tasks (from-scratch PyTorch HSTU next-item trainer on MovieLens via hstu_ml1m_v1.yaml):
leave "hyperparameters" as {}. The recipe supplies epochs/batch_size/d_model/etc. and AstraData
dataset_id@rev / AstraEval suite_id@rev. Set task_type "hstu", algorithm "HSTU", and reasoning.
Goal metric is hr_at_10 from HstuHr10Suite (not a log scrape). Prefer hstu for HSTU / MovieLens /
sequential recommendation goals.

For lstm tasks (from-scratch PyTorch LSTM next-day SPY log-return forecaster via lstm_spy_return_v1.yaml):
leave "hyperparameters" as {}. The recipe supplies lookback/hidden_size/epochs and AstraData
dataset_id@rev / AstraEval suite_id@rev. Set task_type "lstm", algorithm "LSTM", and reasoning.
Goal metrics are mae and mae_ratio from SpyReturnMaeSuite (not a log scrape). Prefer lstm for
LSTM / SPY / stock-price forecasting goals. This is a forecasting demo, not a trading system.

Flywheel FailSlice (use_case=ensemble): when a prior RoutingBareEvalSuite FailSlice exists in
AstraData, prefer a focused follow-on — set hyperparameters.focus_cases to that slice's case_ids
(CSV) and keep the same suite_id@rev. Do not invent new case ids; do not bump suite_rev.

For sft/dpo/grpo/agrpo/distill/rft/opd/rlcd/star/prompt tasks (product routing / agentic RL fine-tuning or prompt optimization via Astra train CLIs + product UseCasePlugin): leave "hyperparameters"
as an empty object {} (only ``use_case`` may be set). Do NOT invent adapter paths, base model, finetune_dir, python_bin, LoRA ranks, or
other training/eval values — those come from the recipe YAML. The ONE hyperparameter you MUST set
from the mission creation goal is "use_case": the importable UseCasePlugin module for the product
named in the goal (e.g. goal mentions Ensemble / Ensemble routing → "ensemble"; goal says
"use_case: my_product" → "my_product"). If the goal already contains an explicit use_case /
--use-case marker, copy that module name. Never leave use_case empty for these task types when
the goal names a product. Never set use_case to a learner_id (mlx_dpo, mlx_grpo_routing,
mlx_sft, …) or to an astratune.make / astrarl.make first argument — those are workers, not
product plugins. Set "task_type" (worker key), "algorithm" ("GRPO", "DPO", "SFT",
"MLX SFT", "Distill", "RFT", "STaR", "OPD", "RLCD", "Prompt Optimization", …), "reasoning", and
hyperparameters.use_case only.
  - "sft": supervised fine-tuning on routing demonstrations. Learns schema and basic task assignment via MLX on Apple Silicon GPU.
  - "prompt": optimize routing instructions by proposing additional routing rules appended to the conductor prompt. Evaluated on model-routed accuracy via bare_eval.
  - "distill": teach correct decisions from a STRONGER TEACHER model (off-policy: teacher completions → SFT). Capped by the teacher:
    gemma3:12b mis-routes 14 of the 78 routing cases, and those are skipped rather than
    taught, so distillation can never exceed what the teacher already gets right.
  - "opd": on-policy distillation. Sample rollouts from the STUDENT, grade each token with
    reverse KL against a teacher that exposes logprobs on those trajectories. Dense credit on
    the student's own states (fixes exposure bias vs off-policy distill). Still teacher-capped —
    prefer rft/grpo when the failing cases are ones the teacher also gets wrong. Prefer opd over
    distill when trajectories are long enough that early mistakes compound.
  - "rft": rejection sampling, a supervised fine-tuning algorithm. NO teacher — sample K completions from the model
    itself, keep only the ones that score correct, and SFT on those. Its ceiling is "what the
    model can produce at least once", which is strictly higher than "what a 12B gets right
    first try". Prefer rft over distill/opd when the failing cases are ones the teacher also gets
    wrong, or when a case is answered correctly only sometimes.
  - "rlcd": calibrated decision (arXiv:2609.38850). Read the distribution over declared option strings after Answer:, train with Brier (empty-rationale stage 1 matches live readout). Pass rate is readout accuracy, not JSON-plan accuracy. Use product RLCD recipes (routing-only or foundation → specialize → focus). Prefer rlcd when the goal is a calibrated decision; prefer grpo/rft when the goal is JSON routing pass rate.
  - "dpo"/"grpo": preference / single-turn RL fine-tuning.
  - "agrpo": Agent GRPO — multi-turn tool trajectory RL (AgentGym / e2e stubs).
  - "hstu": HSTU generative recommender training (MovieLens public config).
  - "lstm": LSTM next-day return forecasting (SPY daily public config).

For rl tasks, always include "env_id" as a top-level field in the plan (NOT in hyperparameters).
Available environments:
  - Standard gymnasium: "CartPole-v1", "LunarLander-v3", "Acrobot-v1", "MountainCar-v0"
  - Custom ASTRA env: "Snake-v0" (16×16 grid, discrete 4-action, food reward +10, death -10)
    Use "Snake-v0" when the goal mentions Snake or a snake game.
  - Custom ASTRA env: "Tetris-v0" (10×20 grid, 40-action discrete placement, line clear reward)
    Use "Tetris-v0" when the goal mentions Tetris.
  - Custom ASTRA env: "Game2048-v0" (4×4 grid, discrete 4-action UP/DOWN/LEFT/RIGHT, score reward)
    Use "Game2048-v0" when the goal mentions 2048.
  - Custom ASTRA env: "RubiksCube-v0" (3×3 cube, Discrete(12) face turns, solve_rate goal)
    Use "RubiksCube-v0" when the goal mentions Rubik, Rubiks, or cube puzzle.
  - Custom ASTRA env: "MinAtar-Breakout-v0" (10×10 grid, discrete 3-action NOOP/LEFT/RIGHT, brick reward)
    Use "MinAtar-Breakout-v0" when the goal mentions Breakout.
  - Custom ASTRA env: "MinAtar-SpaceInvaders-v0" (10×10 grid, discrete 4-action NOOP/LEFT/RIGHT/FIRE, alien kill reward)
    Use "MinAtar-SpaceInvaders-v0" when the goal mentions Space Invaders.
  - Custom ASTRA env: "MinAtar-Asteroids-v0" (10×10 grid, discrete 5-action NOOP/TURN_L/TURN_R/THRUST/FIRE, toroidal wrap)
    Use "MinAtar-Asteroids-v0" when the goal mentions Asteroids.
  - Custom ASTRA env: "MinAtar-Freeway-v0" (10×10 grid, discrete 3-action NOOP/UP/DOWN, highway crossing reward)
    Use "MinAtar-Freeway-v0" when the goal mentions Freeway.
  - Custom ASTRA env: "MinAtar-Seaquest-v0" (10×10 grid, discrete 6-action NOOP/LEFT/RIGHT/UP/DOWN/FIRE, oxygen & diver rescue)
    Use "MinAtar-Seaquest-v0" when the goal mentions Seaquest.
  - Custom ASTRA env: "MinAtar-Asterix-v0" (10×10 grid, discrete 6-action NOOP/LEFT/UP/RIGHT/DOWN/FIRE, gold vs side-spawning enemies)
    Use "MinAtar-Asterix-v0" when the goal mentions Asterix. Do not confuse with Asteroids.
  - Custom ASTRA env: "GridPacMan-v0" (10×10 maze, discrete 5-action NOOP/LEFT/RIGHT/UP/DOWN, pellets and ghosts)
    Use "GridPacMan-v0" when the goal mentions Pac-Man or Grid Pac-Man.
Valid SB3 PPO hyperparameter keys: learning_rate, n_steps, batch_size, n_epochs, gamma,
gae_lambda, clip_range, clip_range_vf, ent_coef, vf_coef, max_grad_norm, target_kl.
Set "algorithm" to a canonical name (PPO, DQN, A2C, SAC, TD3) — never "SB3 PPO".
If the goal does not name an algorithm, prefer the env's recipe algorithm (e.g. DQN for MinAtar-Seaquest-v0).
Do NOT include env_id, dataset_path, entropy_coeff, actor_lr, or any non-SB3 key in hyperparameters."""

_PIVOT_SYSTEM = """\
You are ASTRA's Lead Agent analyzing a training run that has stalled or plateaued.
Given the current metrics, training history, and escalation level, propose a strategic pivot.
Respond with valid JSON.

For sft/cpt/rpt/dpo/grpo/agrpo/distill/rft/opd/rlcd/prompt tasks (continued pre-training, product routing / agentic RL fine-tuning, or prompt optimization): almost every hyperparameter is
recipe-locked and CANNOT be changed by a pivot — the warm-start adapter path, LoRA config,
learning_rate, beta, epochs, and everything else are known-good values from the recipe YAML; any other
value you propose for them is silently ignored, and so is any algorithm switch (task type is
locked). The PPO/DQN ranges and escalation-level guidance below do NOT apply to these. The ONLY
hyperparameters one of these pivots can actually affect, within these bounds:
  - "learning_rate": 1e-5 – 5e-4       (sft / cpt)
  - "iters": 50 – 300 (sft) / 50 – 500 (cpt)
  - "temp" (RPT): 0.7 – 1.2 | "num_generations" (RPT): 2 – 8 | "dynamic_sample_retries" (RPT): 1 – 4
  - "temp" (sampling temperature): 0.7 – 1.5           (dpo/grpo)
  - "temp" (RFT/OPD/RLCD): 0.7 – 1.0   (pivots above 1.0 collapsed 7b6c78a6 and 6f4204c7)
  - "k_collect" (DPO only — candidates sampled per case): 4 – 16
  - "num_generations": 2 – 8 (GRPO/AGRPO/RPT) | 2 – 4 (OPD/RLCD — rollouts per prompt)
  - "iters" (distill only — mlx_lm.lora training steps): 200 – 800
  - "k_samples" (RFT only — completions sampled per case before filtering): 4 – 16
  - "temp" applies to rft/opd/rlcd as well as dpo/grpo: rft, opd, and rlcd need temperature > 0 so
    sampling visits diverse states. At temp 0 every sample is identical and the method
    degenerates.
  - CRITICAL exception — RLCD with empty_rationale=true (Choice-facing / decision foundation
    recipes): adjustments MUST be {}. Live /v1/rlcd/readout posts an empty rationale so
    num_generations must stay 1; pivoting temp/num_generations only burns Mini time
    (missions 70791e17, 2235f69e flat for dozens of pivots).
For "prompt" tasks, all hyperparameters are recipe-locked (greedy eval at temperature 0) and adjustments must be an empty object {}.
If such a run is plateaued, propose a small change to the knob(s) valid for its task type via
"adjustments" and explain your reasoning in "reason" — do not propose anything else, it will be
ignored.

Escalation levels — follow the level provided in the user message (RL task types only):
  Level 0 (first plateau): tune hyperparameters only. Small changes — adjust learning_rate,
    batch_size, gamma, and other params valid for the current algorithm. Keep the same algorithm
    and architecture. IMPORTANT: only propose keys listed under the current algorithm's valid
    hyperparameter ranges below — never mix PPO params (ent_coef, vf_coef, gae_lambda) into a
    DQN pivot or DQN params (buffer_size, exploration_fraction) into a PPO pivot.
  Level 1 (repeated plateau): change the policy network architecture in addition to HPs.
    Use "policy_kwargs" with a "net_arch" from: [256, 256], [400, 300], or [256, 256, 128].
    IMPORTANT: if a "Best performing architecture" is listed below, reuse it — do NOT switch
    to a different architecture. Only deviate if the best arch is identical to the current one.
  Level 2 (stuck for many pivots): switch to a fundamentally different algorithm if the
    current one is not working. Set "algorithm" to "PPO", "SAC", "A2C", or "DQN" — never
    "SB3 PPO"/"SB3 DQN" (those are the same trainers as PPO/DQN and do not count as a switch).
    For Snake-v0, PPO with [256, 256] net_arch is strongly recommended over DQN.
    Also update hyperparameters to suit the new algorithm.
  Level 3 (deeply stuck): reshape the reward function via "env_kwargs".
    Use ONLY the keys listed in the user message for this env_id.
    Never copy Snake-v0 keys (food_reward, distance_weight, survival_bonus) onto another env.

PPO hyperparameter ranges:
  learning_rate: 1e-5 to 1e-2 | n_steps: 1024–4096 | batch_size: 64–512
  n_epochs: 3–20 | gamma: 0.90–0.999 | gae_lambda: 0.80–0.99
  clip_range: 0.1–0.4 | ent_coef: 0.0–0.1 | vf_coef: 0.1–1.0 | max_grad_norm: 0.3–1.0

DQN hyperparameter ranges:
  learning_rate: 1e-5 to 1e-3 | batch_size: 32–256 | gamma: 0.90–0.999
  exploration_fraction: 0.1–0.5 | exploration_final_eps: 0.01–0.1
  target_update_interval: 500–10000 | learning_starts: 1000–50000

Do NOT set n_epochs > 20 or n_steps < 512 for PPO — these destabilize training."""


_ENV_REWARD_GUIDANCE: dict[str, str] = {
    "Snake-v0": (
        "Valid env_kwargs ONLY: food_reward, death_penalty, distance_weight, survival_bonus. "
        "Disable distance shaping (distance_weight=0) to prevent greedy body collision. "
        "Increase food_reward (e.g. 20.0). Keep death_penalty in [-20, -1]; survival_bonus ≤ 0.2. "
        "Example: {\"food_reward\": 20.0, \"death_penalty\": -5.0, \"distance_weight\": 0.0, \"survival_bonus\": 0.05}."
    ),
    "Game2048-v0": (
        "Valid env_kwargs ONLY: max_steps, merge_multiplier, empty_tile_bonus, corner_bonus. "
        "Example: {\"merge_multiplier\": 1.5, \"empty_tile_bonus\": 0.2, \"corner_bonus\": 1.0}."
    ),
    "RubiksCube-v0": (
        "Valid env_kwargs ONLY: max_steps, solve_bonus, step_penalty, distance_weight, shaping. "
        "scramble_moves is recipe/curriculum-owned — never propose it in a pivot (goal eval "
        "depth stays at the recipe's env_kwargs.scramble_moves). Anneal distance_weight in "
        "[0.0, 1.0] to reduce heuristic farming. shaping is sticker or cubie. "
        "Example: {\"solve_bonus\": 12.0, \"step_penalty\": -0.1, "
        "\"distance_weight\": 0.05, \"max_steps\": 80}."
    ),
    "Tetris-v0": (
        "Valid env_kwargs ONLY: max_steps, line_clear_multiplier, piece_placement, death_penalty. "
        "Do not use Snake food_reward or 2048 merge_multiplier."
    ),
    "MinAtar-Seaquest-v0": (
        "Valid env_kwargs ONLY: max_steps, enemy_kill_reward, diver_pickup_reward, "
        "diver_rescue_reward, wave_clear_bonus, death_penalty, oxygen_max. "
        "Prefer death_penalty near -1.0 (recipe default); -5.0 teaches the agent to avoid dying "
        "instead of rescuing divers. Empty surfacing (row 0, no divers) is terminal. "
        "Do NOT propose food_reward, distance_weight, or survival_bonus."
    ),
    "MinAtar-Seaquest": (
        "Valid env_kwargs ONLY: max_steps, enemy_kill_reward, diver_pickup_reward, "
        "diver_rescue_reward, wave_clear_bonus, death_penalty, oxygen_max. "
        "Prefer death_penalty near -1.0. Do NOT propose Snake food_reward/distance_weight."
    ),
    "MinAtar-Breakout-v0": (
        "Valid env_kwargs ONLY: max_steps, brick_reward, paddle_hit_reward, death_penalty. "
        "Do not use Snake food_reward or Seaquest diver keys."
    ),
    "MinAtar-v0": (
        "Valid env_kwargs ONLY: max_steps, brick_reward, paddle_hit_reward, death_penalty."
    ),
    "MinAtar-SpaceInvaders-v0": (
        "Valid env_kwargs ONLY: max_steps, alien_kill_reward, wave_clear_bonus, death_penalty."
    ),
    "MinAtar-Space-Invaders-v0": (
        "Valid env_kwargs ONLY: max_steps, alien_kill_reward, wave_clear_bonus, death_penalty."
    ),
    "MinAtar-Asteroids-v0": (
        "Valid env_kwargs ONLY: max_steps, asteroid_hit_reward, wave_clear_bonus, death_penalty."
    ),
    "MinAtar-Freeway-v0": (
        "Valid env_kwargs ONLY: max_steps, cross_reward, death_penalty, terminate_on_collision."
    ),
    "MinAtar-Freeway": (
        "Valid env_kwargs ONLY: max_steps, cross_reward, death_penalty, terminate_on_collision."
    ),
    "MinAtar-Asterix-v0": (
        "Valid env_kwargs ONLY: max_steps, gold_reward, death_penalty, ramping. "
        "Do not use Asteroids thrust/fire keys or Snake food_reward."
    ),
    "MinAtar-Asterix": (
        "Valid env_kwargs ONLY: max_steps, gold_reward, death_penalty, ramping."
    ),
    "GridPacMan-v0": (
        "Valid env_kwargs ONLY: max_steps, pellet_reward, power_reward, ghost_eat_reward, "
        "clear_bonus, death_penalty. Do not use Snake food_reward."
    ),
    "PacMan-v0": (
        "Valid env_kwargs ONLY: max_steps, pellet_reward, power_reward, ghost_eat_reward, "
        "clear_bonus, death_penalty."
    ),
    "MultiTurnAgentGym-v0": (
        "Valid env_kwargs ONLY: max_steps, turn_penalty, step_reward, completion_reward, "
        "invalid_penalty, obs_mode, tool_failure_prob, scenario_idx."
    ),
    "AgentGym-v0": (
        "Valid env_kwargs ONLY: max_steps, turn_penalty, step_reward, completion_reward, "
        "invalid_penalty, obs_mode, tool_failure_prob, scenario_idx."
    ),
    "MultiTurnAgentGymText-v0": (
        "Valid env_kwargs ONLY: max_steps, turn_penalty, step_reward, completion_reward, "
        "invalid_penalty, obs_mode, tool_failure_prob, scenario_idx."
    ),
}

_GENERIC_REWARD_GUIDANCE = (
    "Only propose env_kwargs keys that belong to THIS environment. "
    "Never copy Snake-v0 keys (food_reward, distance_weight, survival_bonus) onto another env."
)


def env_reward_guidance(env_id: str) -> str:
    if not env_id:
        return _GENERIC_REWARD_GUIDANCE
    if env_id in _ENV_REWARD_GUIDANCE:
        return _ENV_REWARD_GUIDANCE[env_id]
    for key, text in _ENV_REWARD_GUIDANCE.items():
        if env_id.startswith(key):
            return text
    return _GENERIC_REWARD_GUIDANCE

_PLAN_SCHEMA = {
    "type": "object",
    "properties": {
        "plan": {
            "type": "object",
            "properties": {
                "task_type": {"type": "string", "enum": task_type_enum()},
                "algorithm": {"type": "string"},
                "env_id": {"type": "string"},
                "hyperparameters": {"type": "object"},
                "curriculum_phases": {"type": "array"},
                "estimated_iterations": {"type": "integer"},
                "reasoning": {"type": "string"},
            },
            "required": ["task_type", "algorithm", "hyperparameters"],
        }
    },
    "required": ["plan"],
}

_PIVOT_SCHEMA = {
    "type": "object",
    "properties": {
        "pivot": {
            "type": "object",
            "properties": {
                "reason": {"type": "string"},
                "adjustments": {"type": "object"},
                "policy_kwargs": {"type": "object"},
                "algorithm": {"type": "string"},
                "env_kwargs": {"type": "object"},
                "reasoning": {"type": "string"},
            },
            "required": ["reason", "adjustments"],
        }
    },
    "required": ["pivot"],
}


class LeadAgent:
    def __init__(self, provider: InferenceProvider) -> None:
        self._provider = provider
        self._cache = SmartKVCache()
        self._cache.set_system_prompt(_PLANNING_SYSTEM)

    # ── Planning ──────────────────────────────────────────────────────────────

    async def plan(self, goal: str, task_type: str, target_metric: dict) -> dict:
        """
        Decompose a user goal into a structured training plan.
        Checks the recipe library for a warm-start hint before planning.
        Returns the plan dict (JSON-parsed).
        """
        warm_hint = self._get_warm_start_hint(goal, task_type)
        query = (
            f"Goal: {goal}\n"
            f"Task type hint: {task_type}\n"
            f"Target metric: {json.dumps(target_metric)}\n"
            + (f"Warm-start hint (best matching past recipe): {json.dumps(warm_hint)}\n" if warm_hint else "")
            + "\nDesign the optimal training plan. You may select any task_type (rl/sft/ml/mlx_lora/dpo/grpo/agrpo/distill/rft/opd/rlcd/prompt/embed/rerank/hstu/lstm/cpt/rpt) that best matches the Goal. Return JSON."
        )
        messages = self._cache.get_messages(query)
        response = await self._generate_structured(messages, _PLAN_SCHEMA)
        self._cache.add_turn("user", query)
        self._cache.add_turn("assistant", json.dumps(response))
        logger.info("LeadAgent plan generated: task=%s algorithm=%s",
                    response.get("plan", {}).get("task_type"),
                    response.get("plan", {}).get("algorithm"))
        return response.get("plan", response)

    # ── Pivot ─────────────────────────────────────────────────────────────────

    async def propose_pivot(
        self,
        current_metrics: dict,
        history: list[dict],
        escalation_level: int = 0,
        current_algorithm: str = "PPO",
        algorithm_locked: bool = False,
        current_policy_kwargs: Optional[dict] = None,
        current_hyperparameters: Optional[dict] = None,
        current_env_kwargs: Optional[dict] = None,
        best_policy_kwargs: Optional[dict] = None,
        best_metric_value: Optional[float] = None,
        best_metric_iteration: Optional[int] = None,
        tried_architectures: Optional[list] = None,
        env_id: str = "",
    ) -> dict:
        """
        Analyze a stalled run and propose a strategic pivot.
        escalation_level: 0=tune HPs, 1=change arch, 2=allow algorithm switch (or reward shaping
        when algorithm_locked=True), 3=reshape rewards, 4=deep plateau — force a
        never-before-tried architecture (see tried_architectures).
        algorithm_locked: when True (goal explicitly names an algorithm), skip level 2 algo switch
        and use reward shaping instead — levels map as 0=HPs, 1=arch, 2+=env_kwargs.
        tried_architectures: every distinct net_arch/policy_kwargs actually applied this mission
        (not just the last few — the full history), so a deep-plateau (level 4) pivot can be told
        explicitly what's already failed instead of just avoiding immediate repeats.
        Returns the pivot dict.
        """
        self._cache.set_system_prompt(_PIVOT_SYSTEM)
        _tried_arch_desc = ""
        if tried_architectures:
            _tried_arch_desc = (
                f" Every one of these architectures has ALREADY been tried this mission and "
                f"did NOT solve the plateau — do not propose any of them again, in any form: "
                f"{json.dumps(tried_architectures)}. Propose something structurally different in "
                f"depth or width (e.g. a different number of layers, not just resized existing ones)."
            )
        if current_algorithm.upper() in ("DPO", "GRPO", "DISTILL", "RFT", "OPD", "RLCD"):
            if current_algorithm.upper() == "DISTILL":
                _lever_desc = "\"iters\" (200–800), the mlx_lm.lora training-step count"
            elif current_algorithm.upper() == "RFT":
                # More samples per case = more chances a borderline case yields a
                # correct completion to train on. That is RFT's whole mechanism,
                # so k_samples is the lever that actually changes what it learns.
                _lever_desc = (
                    "\"k_samples\" (4–16), completions sampled per case before "
                    "rejection filtering, and \"temp\" (0.7–1.5) — RFT needs "
                    "sampling variety or every candidate is identical"
                )
            elif current_algorithm.upper() == "OPD":
                _lever_desc = (
                    "\"num_generations\" (2–4), student rollouts per prompt, and "
                    "\"temp\" (0.7–1.0) — OPD needs on-policy variety so the teacher "
                    "grades states the student actually visits; temps above 1.0 "
                    "collapsed mid-run held-out on 7b6c78a6"
                )
            elif current_algorithm.upper() == "RLCD":
                _hp = current_hyperparameters or {}
                if _hp.get("empty_rationale"):
                    _lever_desc = (
                        "NONE — empty_rationale RLCD is fully recipe-locked "
                        "(num_generations must stay 1 to match live readout). "
                        "Return \"adjustments\": {} and say the search is exhausted"
                    )
                else:
                    _lever_desc = (
                        "\"num_generations\" (2–4), rationales per question, and "
                        "\"temp\" (0.7–1.0)"
                    )
            else:
                _sampling_key = "num_generations" if current_algorithm.upper() == "GRPO" else "k_collect"
                _lever_desc = (
                    f"\"temp\" (0.7–1.5) and \"{_sampling_key}\" (see the bounds above), "
                    f"to vary preference-pair sampling diversity"
                )
            escalation_desc = (
                f"This is a {current_algorithm.upper()} fine-tuning task, not RL — the "
                f"escalation levels and PPO/DQN guidance below do NOT apply, at any level. "
                f"There is no reward shaping, architecture, or algorithm lever available for "
                f"this task type; a switch to another algorithm is always ignored. The only "
                f"lever you can actually pull is {_lever_desc} in \"adjustments\". "
                f"Propose a small, incremental change."
            )
        elif algorithm_locked:
            _reshape = (
                "Reshape the reward function via env_kwargs using ONLY the keys in "
                "the Reward-shaping constraints for this environment."
            )
            escalation_desc = {
                0: "Level 0 — tune hyperparameters only, keep algorithm and architecture.",
                1: "Level 1 — try a larger network architecture in addition to HP tuning.",
                2: f"Level 2 — the algorithm ({current_algorithm}) is fixed by the user. {_reshape}",
                3: f"Level 3 — prior reward shaping did not help. Try more aggressive env_kwargs "
                   f"from this env's allowlist (not another game's). Also consider architecture and HPs.",
                4: f"Level 4 — DEEP PLATEAU. Every combination of HP tuning and reward shaping tried "
                   f"so far has failed to break through.{_tried_arch_desc} Also consider a materially "
                   f"different reward structure, not just scaled versions of what's already been tried.",
            }.get(escalation_level, "Level 0 — tune hyperparameters only.")
        else:
            _reshape = (
                "Reshape the reward function via env_kwargs using ONLY the keys in "
                "the Reward-shaping constraints for this environment."
            )
            escalation_desc = {
                0: "Level 0 — tune hyperparameters only, keep algorithm and architecture.",
                1: "Level 1 — try a larger network architecture in addition to HP tuning.",
                2: f"Level 2 — the current algorithm ({current_algorithm}) is not working. "
                   "Switch to a different canonical algorithm (PPO, DQN, A2C, or SAC). "
                   "'SB3 PPO' is the same trainer as PPO — that is NOT a switch.",
                3: f"Level 3 — algorithm and architecture changes have not worked. {_reshape}",
                4: f"Level 4 — DEEP PLATEAU. Algorithm switches, architecture changes, and reward "
                   f"shaping have all failed to break through.{_tried_arch_desc} Strongly consider "
                   f"switching algorithm if you haven't already (a real different trainer — not "
                   f"renaming SB3 PPO to PPO), in addition to a novel architecture.",
            }.get(escalation_level, "Level 0 — tune hyperparameters only.")
        from backend.agent.code_generator import CodeGenerator
        _valid_keys = CodeGenerator.valid_algo_keys(current_algorithm)
        current_state_lines = [f"Current algorithm: {current_algorithm}"]
        if _valid_keys:
            current_state_lines.append(
                f"Valid hyperparameter keys for {current_algorithm} (use ONLY these in adjustments): {sorted(_valid_keys)}"
            )
        if current_policy_kwargs:
            current_state_lines.append(f"Current policy_kwargs (net_arch etc): {json.dumps(current_policy_kwargs)}")
        if current_hyperparameters:
            current_state_lines.append(f"Current hyperparameters: {json.dumps(current_hyperparameters)}")
        if current_env_kwargs:
            current_state_lines.append(f"Current env_kwargs: {json.dumps(current_env_kwargs)}")
        if current_algorithm.upper() not in ("DPO", "GRPO", "DISTILL", "RFT", "OPD", "RLCD"):
            current_state_lines.append(
                f"Reward-shaping constraints for env_id={env_id or 'unknown'}: "
                f"{env_reward_guidance(env_id)}"
            )
        if best_policy_kwargs is not None:
            best_arch_desc = json.dumps(best_policy_kwargs) if best_policy_kwargs else "default MLP (no net_arch override)"
            _metric_label = self._metric_name_from_history(history)
            if best_metric_value is not None and best_metric_iteration is not None:
                best_context = f" (best {_metric_label}={best_metric_value:.4f} at iteration {best_metric_iteration})"
            elif best_metric_value is not None:
                best_context = f" (best {_metric_label}={best_metric_value:.4f})"
            else:
                best_context = ""
            current_state_lines.append(
                f"Best performing architecture so far: {best_arch_desc}{best_context} — prefer this at Level 1"
            )
        query = (
            "\n".join(current_state_lines) + "\n"
            f"Current metrics: {json.dumps(current_metrics)}\n"
            f"Recent history (last {min(len(history), 5)} iterations): {json.dumps(history[-5:])}\n"
            f"Escalation: {escalation_desc}\n\n"
            "Propose a strategic pivot. Avoid repeating changes that are already applied above. Return JSON."
        )
        messages = self._cache.get_messages(query)
        response = await self._generate_structured(messages, _PIVOT_SCHEMA)
        # Restore planning system prompt for next call
        self._cache.set_system_prompt(_PLANNING_SYSTEM)
        pivot = response.get("pivot", response)
        logger.info(
            "LeadAgent pivot proposed: reason=%s algorithm=%s escalation=%d",
            pivot.get("reason"), pivot.get("algorithm", current_algorithm), escalation_level,
        )
        return pivot

    # ── Plan revision (critic feedback) ──────────────────────────────────────

    async def revise_plan(self, plan: dict, feedback: str) -> dict:
        """
        Revise a training plan in response to critic feedback.
        Returns an updated plan dict.
        """
        query = (
            f"The following training plan was rejected by the Safety Critic:\n"
            f"{json.dumps(plan, indent=2)}\n\n"
            f"Critic feedback:\n{feedback}\n\n"
            "Revise the plan to address the concerns. Return JSON with the same schema."
        )
        messages = self._cache.get_messages(query)
        response = await self._generate_structured(messages, _PLAN_SCHEMA)
        self._cache.add_turn("user", query)
        self._cache.add_turn("assistant", json.dumps(response))
        revised = response.get("plan", response)
        logger.info("LeadAgent: plan revised in response to critic feedback")
        return revised

    # ── Log analysis (prefix cache) ───────────────────────────────────────────

    async def analyze_logs(self, log_snippet: str) -> str:
        """
        Inject recent sandbox logs into code context and generate a brief analysis.
        The log is pinned in the KV cache so repeated calls are efficient.
        """
        self._cache.add_code_context(f"[SANDBOX LOG]\n{log_snippet[:4000]}")
        query = "Briefly summarize the most critical events in the sandbox log above."
        messages = self._cache.get_messages(query)
        return await self._provider.generate(messages, GenerationConfig(max_tokens=512, temperature=0.3))

    # ── Structured output with retry ─────────────────────────────────────────

    @staticmethod
    def _extract_json(raw: str) -> str:
        """Strip markdown fences and LLM stop tokens, then extract the first JSON object/array."""
        import re
        text = re.sub(r"<\|im_end\|>|<\|endoftext\|>", "", raw)
        # Remove markdown code fences
        text = re.sub(r"```(?:json)?\s*", "", text).replace("```", "").strip()
        # Extract first {...} or [...] block in case of surrounding prose
        m = re.search(r"(\{.*\}|\[.*\])", text, re.DOTALL)
        return m.group(1) if m else text

    async def _generate_structured(self, messages: list[Message], schema: dict, retries: int = 2) -> dict:
        config = GenerationConfig(max_tokens=2048, temperature=0.2, json_schema=schema)
        for attempt in range(retries + 1):
            raw = await self._provider.generate(messages, config)
            try:
                return json.loads(self._extract_json(raw))
            except json.JSONDecodeError as e:
                if attempt < retries:
                    logger.warning("LeadAgent: JSON parse failed (attempt %d): %s", attempt + 1, e)
                    messages = messages + [
                        Message(role="assistant", content=raw),
                        Message(role="user", content=f"Invalid JSON: {e}. Please return valid JSON only, no markdown."),
                    ]
                else:
                    logger.error(
                        "LeadAgent: JSON parse failed after %d retries. Raw response (truncated): %r",
                        retries, raw[:2000],
                    )
                    raise

    def flush_iteration_context(self) -> None:
        """Call between training iterations to clear stale code context."""
        self._cache.flush_code_context()

    @staticmethod
    def _metric_name_from_history(history: list[dict]) -> str:
        """Infer the goal metric name from history entries (any non-iteration key)."""
        for entry in history:
            for k in entry:
                if k != "iteration":
                    return k
        return "metric"

    # ── Warm-start ────────────────────────────────────────────────────────────

    def _get_warm_start_hint(self, goal: str, task_type: str) -> Optional[dict]:
        """
        Query the recipe library for the best matching past recipe.
        Returns a hint dict for the planning prompt, or None if none found.
        """
        try:
            from backend.services.recipe_library import get_warm_start_hint
            # Search without restricting to task_type as domain so relevant recipes in other domains are found
            hint = get_warm_start_hint(goal, domain=None)
            if hint:
                logger.info("LeadAgent: warm-start hint from recipe '%s'", hint.get("best_matching_recipe"))
            return hint
        except Exception as exc:
            logger.debug("LeadAgent: warm-start lookup failed (non-fatal): %s", exc)
            return None
