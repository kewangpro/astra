# Recipes

A **recipe** is a versioned YAML file in `recipes/` that captures *how* to train something: the trainer, the
hyperparameters, the environment and reward design, the curriculum, and the default goal metric. Missions read
recipes at planning, codegen, and goal-eval time; the LLM planner proposes changes, but the recipe decides what
the baseline is.

This page covers (1) the schema, (2) how a recipe gets chosen and applied, (3) the lifecycle (hand-written,
crystallized, evolved, golden), and (4) every recipe shipped in `recipes/` with its key design choices.
Platform recipes live in `recipes/`. Product recipes (for example Ensemble's `ensemble_*`) live in product repos and
are loaded through `ASTRA_PRODUCT_RECIPES`; they are out of scope here (see [DESIGN.md](DESIGN.md) §2.5).

Every number below comes from the YAML in `recipes/` at the time of writing. If the two disagree, the YAML wins.

---

## 1. Recipe schema

Not every recipe uses every field.

| Field | Meaning |
|-------|---------|
| `name`, `version`, `created_at`, `description` | Identity. The description records design intent and incident history. |
| `task_type` | `rl`, `sft`, `mlx_lora`, `agrpo`, `star`, `cpt`, `rpt`, `hstu`, and so on. Selects the codegen and sandbox path. |
| `env_id` | Gym environment id (RL recipes), for example `Snake-v0`. |
| `algorithm` | `DQN`, `PPO`, `LOOKAHEAD_DQN`, and so on. A *named* recipe is only honoured when `env_id` and `algorithm` match the plan. |
| `trainer_type` | Selects a custom trainer: `actor_critic`, `lookahead_dqn`, `autodidactic_value`. `sb3` appears in some recipes as a label for the plain SB3 path; no code branches on it. |
| `learner_id`, `gym_id`, `domain` | Registry labels used for routing, lineage, and library search. |
| `hyperparameters` | Trainer settings. |
| `env_kwargs` | Environment constructor arguments (reward weights, `max_steps`, `scramble_moves`, and so on). |
| `reward_shaping` | Shaping weights, mirrored into the environment. |
| `curriculum.phases` | Ordered phases. Each phase carries env kwargs plus a `timesteps` budget. Phases may add `advance_when` (a metric gate) and `gate_window` (episodes in the rolling window). |
| `target_metric` | Default goal threshold. The mission completes when the goal-eval metric reaches it. |
| `metric_ceiling` | Upper bound used for normalization and the metric-gap display. |
| `eval_lookahead` | Optional. Greedy lookahead depth for goal eval and play; default 0 (policy only). |
| `autodidactic` | Optional. Settings block for `trainer_type: autodidactic_value` (§4.5). |
| `dataset_id`/`dataset_rev`, `eval_suite`/`suite_rev` | Pinned data and eval (AstraData / AstraEval), used by `hstu_ml1m_v1`. |
| `provenance` | Where the values came from, for example a mission id and its best score. |

---

## 2. How a recipe is chosen and applied

```mermaid
flowchart TD
    A["Mission plan<br/>env_id, algorithm, recipe?"] --> B{"plan.recipe set and<br/>env_id + algorithm match?"}
    B -- yes --> R["Use that recipe"]
    B -- no --> C["_ENV_RECIPE lookup<br/>env/algorithm → algorithm → env_id"]
    C -- hit --> F["find_recipe_file(stem)<br/>platform recipes/ first,<br/>then ASTRA_PRODUCT_RECIPES packs"]
    C -- miss --> D["bare stem: env_id, then algorithm"]
    D --> F
    F -- found --> R
    F -- not found --> E["No recipe: SB3 defaults / LLM plan only"]
    R --> G["Codegen + goal eval read:<br/>hyperparameters, env_kwargs, curriculum,<br/>trainer_type, eval_lookahead, metric_ceiling"]
```

**Lookup order** (`_load_recipe_for_env` in `backend/agent/code_generator.py`):

1. A named recipe (`plan.recipe`) if its `env_id` and `algorithm` match; otherwise the name is ignored.
2. `_ENV_RECIPE["{env_id}/{algorithm}"]`, then `_ENV_RECIPE[algorithm]`, then `_ENV_RECIPE[env_id]`.
3. A recipe file named after the `env_id` or the `algorithm`.

**Defaults by environment** (`_ENV_RECIPE`):

| Env / algorithm | Default recipe |
|-----------------|----------------|
| `Snake-v0` | `snake_ppo_v1` |
| `Snake-v0/DQN` | `snake_dqn_v1` |
| `Tetris-v0` | `tetris_actor_critic_v1` |
| `Game2048-v0` | `game2048_dqn_v1` |
| `Game2048-v0/LOOKAHEAD_DQN` | `game2048_lookahead_dqn_v1` |
| `RubiksCube-v0`, `RubiksCube-v0/DQN` | `rubiks_dqn_v1` |
| `RubiksCube-v0/PPO` | `rubiks_ppo_v1` |
| `MinAtar-*-v0` | The matching `minatar_*_dqn_v1` (`MinAtar-v0` maps to Breakout) |
| `GridPacMan-v0`, `PacMan-v0` | `grid_pacman_dqn_v1` |
| `MultiTurnAgentGym-v0` (and aliases) | `agent_gym_ppo_v1` |
| `agrpo` | `agent_gym_agrpo_v1` |
| `hstu` | `hstu_ml1m_v1` |
| `mlx_lora` | `mlx_lora_v1` |
| `rpt`, `cpt` | `rpt_smoke_v1`, `cpt_smoke_v1` |

Recipes **without** a default mapping are reached by name: `rubiks_ppo_deep_v1`, `rubiks_ppo_gated_v1`,
`rubiks_autodidactic_v1`, `reasoning_star_v1`, `reasoning_star_smoke_v1`, `sft_llama_lora_v1`, and
`agent_gym_agrpo_smoke_v1` (the last is also in the map by its own stem). Dispatch one with
`POST /recipes/{name}/dispatch`, which accepts `goal`, `target_metric`, and `use_case` and creates an auto-started mission.

**Precedence when a recipe and a plan disagree:**

| Layer | Rule |
|-------|------|
| `env_kwargs` | Plan values win. Recipe values fill keys the plan did not set. |
| RL `hyperparameters` | Recipe values fill keys the plan did not set, but only when the recipe's `algorithm` matches the plan. A mismatch falls back to SB3 defaults. |
| `trainer_type` | The plan's value wins. If the plan has none, the recipe's value is injected by the state machine. |
| LM task types (`dpo`, `grpo`, `agrpo`, `distill`, `rft`, `opd`, `rlcd`, `prompt`, `star`, `rpt`, `cpt`, `embed`, `rerank`, `hstu`) | The recipe is **authoritative**. Only a small sampling-diversity safelist can be overridden. |
| `sft`, `mlx_lora` | Recipe values act as defaults; the plan can override them. |

---

## 3. Lifecycle: hand-written, crystallized, evolved, golden

- **Hand-written (generation 0).** Every file in `recipes/` today.
- **Crystallized (generation 1).** `RecipeCrystallizer` distills a finished mission into `{domain}_{task_type}_v{n}.yaml`,
  records it in the DB, and indexes it for semantic search (`GET /recipes/search`).
  - It runs automatically only when `auto_crystallize` is enabled. **That setting defaults to off**, so by default
    nothing is written unless you call `POST /recipes/crystallize/{mission_id}`.
  - It is skipped for task types that dispatch from a fixed recipe: `dpo`, `grpo`, `agrpo`, `distill`, `rft`, `opd`,
    `rlcd`, `prompt`, `sft`, `post-training`, `star`, `rpt`, `cpt`, `embed`, `rerank`, `hstu`.
  - The output carries hyperparameters, curriculum, `trainer_type`, `env_id`, target metric, lessons, and provenance. It does
    **not** copy `env_kwargs`, `reward_shaping`, or an `autodidactic:` block. The hand-written recipes remain the
    canonical source for those.
- **Evolved.** `POST /recipes/{id}/evolve` creates a child (`{parent}_evo_{version}`) with every numeric
  hyperparameter perturbed by up to ±15%, clamped to bounds for common keys. A child replaces its parent only if its
  score beats the parent's by more than 1%.
- **Golden.** After 3 consecutive wins a recipe is promoted to Golden, provided a regression check passes (its score
  must be at least 99% of the best existing Golden in the same domain). Lineage: `GET /recipes/{id}/lineage`.

Only auto-crystallized records can be deleted from the library. Hand-written YAML cannot.

---

## 4. The recipes

27 platform recipes in five families.

| Family | Recipes |
|--------|---------|
| [Snake](#41-snake) | `snake_ppo_v1`, `snake_dqn_v1` |
| [Tetris, 2048, MinAtar, Grid Pac-Man](#42-tetris-2048-minatar-grid-pac-man) | `tetris_actor_critic_v1`, `game2048_dqn_v1`, `game2048_lookahead_dqn_v1`, six MinAtar DQN recipes, `grid_pacman_dqn_v1` |
| [Rubik's Cube](#43-rubiks-cube) | `rubiks_dqn_v1`, `rubiks_ppo_v1`, `rubiks_ppo_deep_v1`, `rubiks_ppo_gated_v1`, `rubiks_autodidactic_v1` |
| [Agentic](#44-agentic) | `agent_gym_ppo_v1`, `agent_gym_agrpo_v1`, `agent_gym_agrpo_smoke_v1` |
| [Language-model, pretraining, retrieval](#45-language-model-pretraining-recommender) | `mlx_lora_v1`, `sft_llama_lora_v1`, `reasoning_star_v1`, `reasoning_star_smoke_v1`, `cpt_smoke_v1`, `rpt_smoke_v1`, `hstu_ml1m_v1` |

### 4.1 Snake

Both recipes share the same environment design and curriculum; they differ in the learner.

| | `snake_ppo_v1` (v2.0.0) | `snake_dqn_v1` (v1.2.0) |
|--|--|--|
| Used when | `Snake-v0` (default) | `Snake-v0` with algorithm `DQN` |
| Steps | 3,000,000 | 3,000,000 |
| Learner | SB3 PPO, net [256, 256], lr 3e-4 linear, `n_steps` 2048 | SB3 DQN, net [256, 256], lr 1e-4, buffer 50k, `train_freq` 8, `learning_starts` 10k |
| Exploration | n/a (`ent_coef` 0.01) | `exploration_fraction` 0.6, final epsilon 0.1 |
| Goal | `food_eaten` ≥ 100 | `food_eaten` ≥ 100 |

**Key designs**

- **Feature observation** (`obs_type: features`): a compact 28-dimensional vector (immediate danger, 5-step path
  clearance, food direction and distance, wall distances, spatial features) plus a BFS flood-fill of the space
  reachable after each candidate move. The flood-fill was added after a live DQN mission plateaued at
  `food_eaten` ≈ 50–57 for 480+ iterations: the older local features could not detect the snake boxing itself in.
  An MLP does much better on these features than on the flat 256-cell grid.
- **Why two learners:** DQN reuses past experience through a replay buffer, so it suits the sparse food reward and
  needs fewer environment steps. PPO is the default for `Snake-v0`. Both use the same observation and `env_kwargs`.
- **Reward shaping** (`env_kwargs`): `food_reward` 20, `death_penalty` −10, `distance_weight` 0.3 (progress toward food),
  `survival_bonus` 0.01. `max_steps` is 2000.
- **Grid curriculum:** 8×8 (food target 15, 300k steps), then 12×12 (target 40, 700k), then 16×16 (target 100, 2M). The
  agent learns the mechanics on a small board and then scales up.
- **DQN exploration across phases:** the curriculum calls `.learn()` once per phase without resetting the timestep
  counter, so SB3 decays epsilon against the whole 3M-step run, not per phase. With `exploration_fraction` 0.3 epsilon
  hit its floor around 900k cumulative steps (inside phase 2), leaving almost no exploration for the 16×16 target phase.
  v1.1.0 raised the fraction (now 0.6) for that reason.

### 4.2 Tetris, 2048, MinAtar, Grid Pac-Man

| Recipe | Env | Trainer | Goal (ceiling) | Key design |
|--------|-----|---------|----------------|------------|
| `tetris_actor_critic_v1` (v3.0.0) | `Tetris-v0` | `actor_critic` | `lines_cleared` ≥ 200 | One-ply lookahead over placements; value learned over resulting boards (below) |
| `game2048_dqn_v1` | `Game2048-v0` | SB3 DQN | `score` ≥ 2048 | Log-scaled board observation; merge, empty-tile, and corner shaping |
| `game2048_lookahead_dqn_v1` | `Game2048-v0` | `lookahead_dqn` | `score` ≥ 4096 (32768) | One-step successor evaluation per move via `get_next_states()` |
| `minatar_breakout_dqn_v1` | `MinAtar-Breakout-v0` | SB3 DQN | `score` ≥ 15 | Only MinAtar recipe with its own reward shaping |
| `minatar_asterix_dqn_v1` | `MinAtar-Asterix-v0` | SB3 DQN (`sb3`) | `score` ≥ 12 (80) | Stock DQN baseline |
| `minatar_asteroids_dqn_v1`, `minatar_freeway_dqn_v1`, `minatar_seaquest_dqn_v1`, `minatar_space_invaders_dqn_v1` | MinAtar | SB3 DQN (`sb3`) | `score` ≥ 15 (100) | Stock DQN baseline |
| `grid_pacman_dqn_v1` | `GridPacMan-v0` | SB3 DQN (`sb3`) | `score` ≥ 30 (200) | Stock DQN baseline |

**Tetris (`actor_critic`).** The trainer is custom, not PPO, and `trainer_type` is authoritative. The environment's
`get_next_states()` simulates the board for each of the 40 (rotation, column) placements of the current piece, and the
agent picks the placement whose resulting board the critic scores highest: an implicit one-ply, piece-aware lookahead.
The critic's observation is a 4-feature board-quality vector `[lines_cleared_last, holes, bumpiness, sum_height]`,
normalized to [0, 1]; it needs no piece identity because `get_next_states()` already knows the piece. The design came
from a failure: stock DQN, PPO, and A2C see only the raw board with no piece identity and stayed at
`lines_cleared` ≈ 0 across dozens of pivots. Shaping:
`line_clear_multiplier` 10, `piece_placement` 1, `death_penalty` −2. The curriculum caps the lines target at
50, 100, then 200 with iteration budgets of 10k, 20k, and 30k. Hyperparameters: lr 5e-4, `gamma` 0.995, replay
buffer 10k, epsilon floor 0.01 with decay 0.9995. The recipe merges the earlier `tetris_ppo_v1` and `tetris_rl_v1`
and records mission `8ee2a37b` (best score 394) as provenance. There is no separate recipe for explicit DQN, PPO, or A2C Tetris goals: the
state machine routes those to the `lookahead_*` trainers.

**2048.**
- `game2048_dqn_v1` feeds a 16-element log₂-scaled board to DQN (lr 5e-4, buffer 50k, 300k steps, `max_steps` 2000).
  Shaping is `merge_multiplier` 1.0, `empty_tile_bonus` 0.1, `corner_bonus` 0.5, which rewards keeping space free and
  the biggest tile in a corner.
- `game2048_lookahead_dqn_v1` is selected by algorithm `LOOKAHEAD_DQN`. It evaluates the one-step successor state for
  each move through `get_next_states()`, the same idea as Tetris, and is aimed at the 4096+ tile. Hyperparameters: lr 3e-4, 500k steps, replay buffer 50k,
  epsilon floor 0.02, decay 0.9997.

**MinAtar.** All five non-Breakout recipes and Grid Pac-Man use the same stock DQN settings: lr 2.5e-4, buffer 100k,
batch 32, `train_freq` 4, target update 1000, `exploration_fraction` 0.15, final epsilon 0.02, 300k steps.
Grid Pac-Man is a 10×10 maze with pellets, a power pellet, and four ghosts.
Breakout observes four flattened 10×10 binary channels (paddle, ball, bricks, velocity direction; 400 features) and
controls the paddle with NOOP, LEFT, RIGHT. It is the exception: lr 3e-4, buffer 50k, batch 64, `exploration_fraction` 0.2, `max_steps` 1500, and shaping
`brick_reward` 1.0, `paddle_hit_reward` 0.1, `death_penalty` −1.0.

### 4.3 Rubik's Cube

All five share `RubiksCube-v0` and the metric `solve_rate` (the fraction of scrambled cubes solved). Difficulty is
set by `scramble_moves`. Shared reward weights for the three SB3 recipes: `solve_bonus` 10, `step_penalty` −0.1,
`distance_weight` 0.1.

| Recipe | Used when | Learner | Curriculum (scramble moves) | Goal |
|--------|-----------|---------|-----------------------------|------|
| `rubiks_dqn_v1` | `RubiksCube-v0` default or `/DQN` | DQN, lr 5e-4, 300k steps, net [256, 256] | 1, 3, 5 (50k, 100k, 150k steps) | 0.3 |
| `rubiks_ppo_v1` | `RubiksCube-v0/PPO` | PPO, `ent_coef` 0.01, 500k steps | 1, 3, 5 (80k, 160k, 260k) | 0.3 |
| `rubiks_ppo_deep_v1` | By name | PPO, `ent_coef` 0.02, 1.0M steps, `max_steps` 100 | 3, 5, 7 (200k, 300k, 500k) | 0.5 |
| `rubiks_ppo_gated_v1` (v1.1.0) | By name | PPO, `ent_coef` 0.02, 1.5M steps | 1 to 7 one step at a time, **gated** | 0.5 |
| `rubiks_autodidactic_v1` | By name | Value net + beam search | n/a | 0.5 |

`rubiks_dqn_v1`, `rubiks_ppo_v1`, and `rubiks_ppo_deep_v1` were authored against the engine before the Phase 133
fix and have not been re-run since.

**Gated curriculum (`rubiks_ppo_gated_v1`).** Fixed-length phases waste steps on easy levels and starve hard ones. Here,
each phase advances as soon as the rolling `solve_rate` over its last 50 *training* episodes reaches a gate, capped
by the phase's timestep budget. Gates and budgets:

| Scramble moves | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|----------------|---|---|---|---|---|---|---|
| Gate (`solve_rate`) | 0.8 | 0.7 | 0.6 | 0.5 | 0.5 | 0.5 | none (runs to its cap) |
| Step cap | 100k | 150k | 200k | 200k | 250k | 250k | 350k |

The recipe keeps sticker shaping (the environment default), `shaping: sticker`. Its description records the A/B
behind that choice on the fixed engine: with a 1 → 2 → 3 curriculum, sticker shaping reached `solve_rate` 0.33
at 3 moves versus 0.06 for the cubie heuristic, and starting directly at 3 moves reached at most 0.02 with either.
Goal eval uses the base `env_kwargs` (7 moves), policy only. The one live run of this recipe (mission `2413c410`) was
stopped at iteration 10 with `solve_rate` 0.0, so the target has not been met by the policy.

**Autodidactic value net + beam search (`rubiks_autodidactic_v1`).** A model-free policy struggles on this
environment, so this recipe uses `trainer_type: autodidactic_value`. It has no `hyperparameters`; the `autodidactic:`
block holds the settings:

- **Data:** backward scrambles from the solved cube; each state's label is its walk length from solved, up to
  `max_depth` 12 (300,000 samples).
- **Model:** a value network (324 → 512 → 256 → 1) trained with MSE for 10 epochs (seed 0). Training MSE is posted as
  `loss`.
- **Solve:** beam search over the simulator, width 256, depth 12 (`beam_width`, `beam_max_steps`), ranking states by
  predicted distance.
- **Eval and play:** `train_config.json` records `eval_search: beam`, so goal eval, play, and the benchmark route
  through `BeamPlayer`/`beam_solve`.
- **Result:** missions `2e0d8876` and `04a9e148` reached `solve_rate` 1.0 at 10 moves; a direct 100-scramble check also
  scored 1.000. This is search guided by a learned value, not a standalone policy.
- **Env:** `scramble_moves` 10, `max_steps` 100. `algorithm` is `PPO` only so the named-recipe match succeeds.

### 4.4 Agentic

| Recipe | Task | Learner | Goal | Key design |
|--------|------|---------|------|------------|
| `agent_gym_ppo_v1` | `rl`, `MultiTurnAgentGym-v0` | SB3 PPO (`agent_gym_vector`) | `task_success` ≥ 0.85 | 32-dimensional dialogue-state observation |
| `agent_gym_agrpo_v1` | `agrpo` | `mlx_grpo_traj` on `gemma-3-12b-it-4bit` | `pass_rate` ≥ 0.5 | Multi-turn trajectory GRPO; runs on the Mac Mini via SSH |
| `agent_gym_agrpo_smoke_v1` | `agrpo` | `mlx_grpo_traj` on `gemma-3-1b-it-4bit` | `pass_rate` ≥ 0.01 | 2-iteration wiring check |

- **`agent_gym_ppo_v1`:** a multi-turn tool-use environment (data retrieval, knowledge-base lookup, calculations,
  notifications) observed through a 32-dimensional dialogue-state vector. Episode design is in `env_kwargs`: `max_steps` 8,
  `step_reward` 0.5, `completion_reward` 2.0, `turn_penalty` 0.05, `invalid_penalty` 0.2. PPO uses net [256, 256], lr
  3e-4 linear, `n_steps` 512, 500k steps.
- **`agent_gym_agrpo_v1`:** Agent GRPO with `reward_mode: agent_gym`. 50 iterations, LoRA rank 8 over 8 layers,
  2 generations per prompt, `max_turns` 8, `max_tokens` 64, lr 1e-6, `clip_epsilon` 0.1. The pass rate is AgentGym
  `task_success` over its 8 scenarios, not a product routing suite. The recipe is authoritative for `agrpo`.
- **`agent_gym_agrpo_smoke_v1`:** same learner, 2 iterations, 4 LoRA layers, `max_turns` 6. It checks that the pipeline runs
  end to end; it does not measure quality.

### 4.5 Language-model, pretraining, recommender

| Recipe | Task | Model / data | Goal | Key design |
|--------|------|--------------|------|------------|
| `mlx_lora_v1` | `mlx_lora` (`mlx_sft`) | `gemma-3-12b-it-4bit`; prompt/completion JSONL | `eval_loss` ≤ 1.5 | Local LoRA via the MLX CLI |
| `sft_llama_lora_v1` | `sft` | `Llama-3.1-8B`; `train.jsonl` | `eval_loss` ≤ 1.2 | QLoRA with held-out validation and reasoning traces |
| `reasoning_star_v1` | `star` (`mlx_star`) | `gemma-3-1b-it-4bit`; exact-match cases | `pass_rate` ≥ 0.75 | STaR with rationalization |
| `reasoning_star_smoke_v1` | `star` | same, 2 iterations | `pass_rate` ≥ 0.01 | Wiring check |
| `cpt_smoke_v1` | `cpt` (`mlx_cpt`) | `gemma-3-1b-it-4bit`; `cpt_smoke.jsonl` | `eval_loss` ≤ 10 | Full-sequence cross-entropy on a handful of `{"text"}` documents (1 iteration) |
| `rpt_smoke_v1` | `rpt` (`mlx_rpt`) | `gemma-3-1b-it-4bit`; `rpt_smoke.jsonl` | `reward_rate` ≥ 0.01 | A handful of text prefixes, 2 generations each, short completions (1 iteration) |
| `hstu_ml1m_v1` (v1.2.0) | `hstu` | MovieLens-1M | `hr_at_10` ≥ 0.05 (0.35) | From-scratch HSTU next-item model |

- **`mlx_lora_v1`:** LoRA rank 8, scale 20, 16 layers, lr 1e-5, 600 iterations, batch 1, max sequence 2560,
  gradient checkpointing, `mask_prompt` on (loss only on the completion). Validation: 25 batches every 100 steps.
  `eval_loss` is lower-is-better, so the target is an upper bound.
- **`sft_llama_lora_v1`:** LoRA r=16, α=32, dropout 0.05, lr 2e-4, 3 epochs, batch 4, 10% validation split, max
  sequence 4096, `preserve_reasoning` on. It is dispatched by name; there is no env-map default for plain `sft`.
- **`reasoning_star_v1`:** Self-Taught Reasoner on exact-match arithmetic and logic JSONL cases. It samples
  `k_samples` 4 rationales per case (temperature 1.0); failed direct rollouts are retried with a hinted prompt
  (`rationalize_temp` 0.8, via `rationalize_hint`). 40 iterations. Bind
  `use_case=demo_reasoning` at mission creation; it is a platform demo, not a product routing recipe.
- **Smoke recipes** (`*_smoke_v1`): trivially low targets and 1 to 2 iterations on a 1B model. Use them to verify
  the pipeline, never to judge quality.
- **`hstu_ml1m_v1`:** HSTU (`d_model` 64, 2 layers, 2 heads, `max_len` 50, dropout 0.1) trained from scratch with
  a PyTorch loop (`backend/trainers/hstu_train.py`), 5 epochs, batch 256, lr 1e-3. Data is pinned by
  `dataset_id`@`dataset_rev` (`hstu_ml1m`@1, no silent re-download without a revision bump), and the goal metric
  comes from the AstraEval suite `hstu_hr10`@1 (HR@10). It runs in the local sandbox, not on the Mini's MLX stack. The
  recipe is authoritative.

---

## 5. Adding a recipe

1. Create `recipes/<name>.yaml` with the fields in §1. State the design intent and any incident history in `description`.
2. If it should be the default for an environment, add it to `_ENV_RECIPE` in `backend/agent/code_generator.py`.
   Otherwise it is reached by name.
3. For a custom trainer, set `trainer_type` and make sure the state machine and codegen have a branch for it. The
   Rubik's `autodidactic_value` path in `code_generator.py` and `state_machine.py` is a worked example.
4. Add a unit test that the recipe loads and that its `env_id` and `algorithm` resolve to it
   (see `tests/unit/test_rubiks_search.py` and `tests/unit/test_recipe_dispatch.py`).
5. Update the tables in this document.
