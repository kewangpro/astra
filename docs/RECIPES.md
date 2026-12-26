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
| `method`, `eval` | Optional. Human-readable training method and promote/eval contract for the Recipes UI (Summary / Method / Eval). When omitted, the UI derives both from `task_type` (same shape as `/docs`). YAML wins field-by-field when present. Not read by the training loop. |
| `task_type` | `rl`, `sft`, `mlx_lora`, `agrpo`, `star`, `cpt`, `rpt`, `hstu`, and so on. Selects the codegen and sandbox path. |
| `env_id` | Gym environment id (RL recipes), for example `Snake-v0`. |
| `algorithm` | `DQN`, `PPO`, `LOOKAHEAD_DQN`, and so on. A *named* recipe is only honoured when `env_id` and `algorithm` match the plan. |
| `trainer_type` | Selects a custom trainer: `actor_critic`, `lookahead_dqn`, `autodidactic_value`. `sb3` appears in some recipes as a label for the plain SB3 path; no code branches on it. |
| `learner_id`, `gym_id`, `domain` | Registry labels used for routing, lineage, and library search. |
| `hyperparameters` | Trainer settings. |
| `env_kwargs` | Environment constructor arguments (reward weights, `max_steps`, `scramble_moves`, and so on). |
| `reward_shaping` | Shaping weights, mirrored into the environment. |
| `curriculum.phases` | Ordered phases. Each phase carries env kwargs plus a `timesteps` budget. Phases may add `advance_when` (a metric gate) and `gate_window` (episodes in the rolling window). |
| `target_metric` | Default goal threshold. The mission completes when every declared key is met. Lower-is-better keys include `eval_loss`, `loss`, `perplexity`, `brier`, `ece`, `nll`, `mae`, and `mae_ratio`. |
| `metric_ceiling` | Create-time bound on the target. For higher-is-better keys it is the best allowed target. For lower-is-better keys it is the worst allowed target. Also used for normalization and the metric-gap display. |
| `capability_suite` | Optional AstraEval suite the loop runs after SFT / CPT / `mlx_lora` train. Platform recipes stamp `robustness_context`. Completion requires the capability score to be present and not worse than the run baseline. A declared `robustness_pass_rate: 0.0` is a presence floor; the baseline comparison is the survival gate. |
| `eval_lookahead` | Optional. Greedy lookahead depth for goal eval and play; default 0 (policy only). |
| `autodidactic` | Optional. Settings block for `trainer_type: autodidactic_value` (§4.5). |
| `dataset_id`/`dataset_rev`, `eval_suite`/`suite_rev` | Pinned data and eval (AstraData / AstraEval). HSTU / LSTM / CPT / RPT / RLCD use these; platform Gym recipes stamp per-env suites (`snake`, `tetris`, `game2048`, `rubiks_cube`, MinAtar / Pac-Man / `agent_gym`) so create-time ceilings and loop gates come from AstraEval. |
| `provenance` | Where the values came from, for example a mission id and its best score. |

---

## 2. How a recipe is chosen and applied

```mermaid
flowchart LR
    A["Mission plan: env_id, algorithm, recipe?"] --> B{"plan.recipe set and env_id + algorithm match?"}
    B -- yes --> R["Use that recipe"]
    B -- no --> C["_ENV_RECIPE lookup: env/algorithm → algorithm → env_id"]
    C -- hit --> F["find_recipe_file(stem): platform recipes/ first, then ASTRA_PRODUCT_RECIPES packs"]
    C -- miss --> D["bare stem: env_id, then algorithm"]
    D --> F
    F -- found --> R
    F -- not found --> E["No recipe: SB3 defaults / LLM plan only"]
    R --> G["Codegen + suite/goal eval read: hyperparameters, env_kwargs, curriculum, trainer_type, dataset_id, eval_suite, capability_suite, metric_ceiling"]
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
| `lstm` | `lstm_spy_return_v1` |
| `mlx_lora` | `mlx_lora_v1` |
| `rpt`, `cpt` | `rpt_smoke_v1`, `cpt_smoke_v1` |

Recipes **without** a default mapping are reached by name: `rubiks_ppo_deep_v1`, `rubiks_ppo_gated_v1`,
`rubiks_autodidactic_v1`, `reasoning_star_v1`, `reasoning_star_smoke_v1`, `sft_llama_lora_v1`,
`cpt_wikitext_v1`, `rpt_reasoning_v1`, and `agent_gym_agrpo_smoke_v1` (the last three are also in the map by their own stems). Dispatch one with
`POST /recipes/{name}/dispatch`, which accepts `goal`, `target_metric`, and `use_case` and creates an auto-started mission.

**Precedence when a recipe and a plan disagree:**

| Layer | Rule |
|-------|------|
| `env_kwargs` | Plan values win. Recipe values fill keys the plan did not set. |
| RL `hyperparameters` | Recipe values fill keys the plan did not set, but only when the recipe's `algorithm` matches the plan. A mismatch falls back to SB3 defaults. |
| `trainer_type` | The plan's value wins. If the plan has none, the recipe's value is injected by the state machine. |
| LM task types (`dpo`, `grpo`, `agrpo`, `distill`, `rft`, `opd`, `rlcd`, `prompt`, `star`, `rpt`, `cpt`, `embed`, `rerank`, `hstu`, `lstm`) | The recipe is **authoritative**. Recipe-dispatched single-stage finetunes seed YAML HPs + `learner_id`/`gym_id` at create and skip Lead Agent HP invention on iteration 0; pivots may only override a small per-task safelist (`_FINETUNE_PIVOT_RANGES_BY_TASK`), and values matching the recipe's own YAML (e.g. smoke `iters: 1`) are never clamped up to pivot floors. |
| `sft`, `mlx_lora` | Recipe values act as defaults; the plan can override them. |

---

## 3. Lifecycle: hand-written, crystallized, evolved, golden

- **Hand-written (generation 0).** Every file in `recipes/` today.
- **Crystallized (generation 1).** `RecipeCrystallizer` distills a finished mission into `{domain}_{task_type}_v{n}.yaml`,
  records it in the DB, and indexes it for semantic search (`GET /recipes/search`).
  - It runs automatically only when `auto_crystallize` is enabled. **That setting defaults to off**, so by default
    nothing is written unless you call `POST /recipes/crystallize/{mission_id}`.
  - It is skipped for task types that dispatch from a fixed recipe: `dpo`, `grpo`, `agrpo`, `distill`, `rft`, `opd`,
    `rlcd`, `prompt`, `sft`, `post-training`, `star`, `rpt`, `cpt`, `embed`, `rerank`, `hstu`, `lstm`.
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

36 platform recipes in five families. [§4.0](#40-environment-reference-rl-games) documents the action space,
observation, reward, and episode rules of every RL environment they train on.

| Family | Recipes |
|--------|---------|
| [Snake](#41-snake) | `snake_ppo_v1`, `snake_dqn_v1` |
| [Tetris, 2048, MinAtar, Grid Pac-Man](#42-tetris-2048-minatar-grid-pac-man) | `tetris_actor_critic_v1`, `game2048_dqn_v1`, `game2048_lookahead_dqn_v1`, six MinAtar DQN recipes, `grid_pacman_dqn_v1` |
| [Rubik's Cube](#43-rubiks-cube) | `rubiks_dqn_v1`, `rubiks_ppo_v1`, `rubiks_ppo_deep_v1`, `rubiks_ppo_gated_v1`, `rubiks_autodidactic_v1` |
| [Agentic](#44-agentic) | `agent_gym_ppo_v1`, `agent_gym_agrpo_v1`, `agent_gym_agrpo_smoke_v1` |
| [Language-model, pretraining, recommender](#45-language-model-pretraining-recommender) | `mlx_lora_v1`, `sft_llama_lora_v1`, `reasoning_star_v1`, `reasoning_star_smoke_v1`, `cpt_smoke_v1`, `cpt_wikitext_v1`, `rpt_smoke_v1`, `rpt_reasoning_v1`, `grpo_packed_async_smoke_v1`, `grft_harvest_smoke_v1`, `nemotron_rpt_math_v1`, `nemotron_cpt_code_v1`, `nemotron_rlvr_grpo_v1`, `nemotron_sft_replay_v1`, `hstu_ml1m_v1`, `lstm_spy_return_v1` |

### 4.0 Environment reference (RL games)

The RL recipes below train against the environments in `envs/`. This section lists each environment's action space,
observation, reward terms, episode end, and the settings a recipe overrides. Read it together with the recipe
tables, which only list the *overrides*. Values are the constructor defaults in `envs/*.py`.

**Settings precedence for an environment:** the constructor default is used unless the recipe's `env_kwargs` /
`reward_shaping` set it, and a mission plan's `env_kwargs` win over the recipe (§2). Curriculum phases then change
per-phase keys such as `grid_h` / `grid_w` or `scramble_moves` as training advances. The goal metric is read from the
`info` dict the environment returns.

#### At a glance

| Environment | Action space | Observation | Episode ends | Goal metric (`info` key) | `max_steps`: env default → recipe |
|-------------|--------------|-------------|--------------|--------------------------|-----------------------------------|
| `Snake-v0` | `Discrete(4)`: UP, RIGHT, DOWN, LEFT. A 180° reversal is ignored | `features`: `Box(28)` in [−1, 1]. `grid`: flattened H×W (empty 0, body 0.5, head 1, food −1) | Wall or self collision (terminated); `max_steps` (truncated) | `food_eaten` | 500 → 2000 |
| `Tetris-v0` | `Discrete(40)` = rotation (0–3) × 10 + column. One step places one piece. Rotation and column are clamped to what the piece allows | `Box(18)`: 4 board features + one-hot current piece (7) + one-hot next piece (7). The actor-critic critic uses only the 4 board features | No valid placement (terminated); `max_steps` pieces (truncated) | `lines_cleared` | 1000 → 1000 |
| `Game2048-v0` | `Discrete(4)`: UP, DOWN, LEFT, RIGHT | `Box(16)`: tile value → log₂(v) / 16, empty = 0 | No legal moves, or 10 consecutive invalid moves (terminated); `max_steps` (truncated) | `score` (also `max_tile`) | 2000 → 2000 (DQN recipe) |
| `MinAtar-Breakout-v0` | `Discrete(3)`: NOOP, LEFT, RIGHT | `Box(400)`: 4 × 10×10 planes: paddle, ball, bricks, ball direction | Ball missed (terminated); `max_steps` (truncated) | `score` | 1500 → 1500 |
| `MinAtar-Asterix-v0` | `Discrete(6)`: NOOP, LEFT, UP, RIGHT, DOWN, FIRE (FIRE unused) | `Box(400)`: player, enemy, trail, gold planes | Enemy contact (terminated); `max_steps` (truncated) | `score` | 1000 → not overridden |
| `MinAtar-Asteroids-v0` | `Discrete(5)`: NOOP, TURN_LEFT, TURN_RIGHT, THRUST, FIRE | `Box(400)`: ship, heading, asteroids, projectiles planes | Ship destroyed (terminated); `max_steps` (truncated) | `score` | 1500 → not overridden |
| `MinAtar-Freeway-v0` | `Discrete(3)`: NOOP, UP, DOWN | `Box(400)`: player, cars moving left, cars moving right, lane speeds and safe zones | `max_steps` only (collisions end the episode only if `terminate_on_collision`, default false) | `score` | 1500 → not overridden |
| `MinAtar-Seaquest-v0` | `Discrete(6)`: NOOP, LEFT, RIGHT, UP, DOWN, FIRE | `Box(400)`: submarine, enemies, divers (plus held-diver gauge), torpedoes (plus oxygen gauge) | Enemy or torpedo hit, oxygen exhausted, or surfacing with no divers (terminated); `max_steps` (truncated) | `score` | 1500 → not overridden |
| `MinAtar-SpaceInvaders-v0` | `Discrete(4)`: NOOP, LEFT, RIGHT, FIRE | `Box(400)`: cannon, aliens, bombs, laser and shields planes | Bomb hits the cannon, or aliens reach the cannon row (terminated); `max_steps` (truncated) | `score` | 1500 → not overridden |
| `GridPacMan-v0` | `Discrete(5)`: NOOP, LEFT, RIGHT, UP, DOWN | `Box(400)`: walls, player, pellets (power pellet = 1), ghosts (frightened = 0.5) | Touching a ghost while not powered (terminated); `max_steps` (truncated) | `score` | 800 → not overridden |
| `RubiksCube-v0` | `Discrete(12)` = 2 × face + direction (faces U, D, F, B, L, R; even clockwise, odd counter-clockwise) | `Box(54)`: sticker colors / 5 (faces ordered U, D, F, B, L, R) | Cube solved (terminated); `max_steps` (truncated) | `solve_rate` | 100 → 50 (DQN, PPO recipes), 100 (deep, gated, autodidactic) |
| `MultiTurnAgentGym-v0` | `Discrete(8)`: FINISH_TASK, QUERY_DATABASE, SEND_EMAIL, SEARCH_KB, CALCULATE, ESCALATE_HUMAN, RETRY_TOOL, CLARIFY_QUERY | `vector` mode (SB3): `Box(32)` dialogue state. `text` mode (Agent GRPO): query, last tool result, progress, remaining steps | Task finished (terminated); `max_steps` (truncated) | `task_success` | 8 → 8 |

#### Per-game detail

Each game below lists the **action space**, the **state** the agent observes, the **reward**, and how the episode
ends. Default values are the constructor defaults; "recipe" values are what the shipped recipe sets.

##### `Snake-v0`

- **Action space.** `Discrete(4)`, absolute directions: 0 UP, 1 RIGHT, 2 DOWN, 3 LEFT. The snake moves one cell per
  step. A command that reverses the current heading by 180° is ignored, so the snake keeps going straight. It starts
  with length 3 in the middle of the board, heading right.
- **State** (`obs_type: features`, the recipe setting): 28 floats, all relative to the snake's current heading.

  | Group | Size | Meaning |
  |-------|------|---------|
  | Immediate danger | 3 | 1 if the cell straight, right, or left of the head is a wall or body |
  | Path clearance | 3 | Free cells ahead in each of those directions, up to 5, divided by 5 |
  | Heading | 4 | One-hot: up, right, down, left |
  | Food direction | 4 | 1 if the food is above, right of, below, or left of the head |
  | Food offset | 2 | Row and column offset to the food, divided by grid height and width |
  | Spatial scalars | 3 | Manhattan distance to food (normalized), snake length / grid cells, fraction of the 8 neighbouring cells that are free |
  | Wall distances | 4 | Distance from the head to the top, bottom, left, and right walls, divided by grid size |
  | Advanced spatial | 2 | Fraction of the food's 4 neighbours that are free; Manhattan distance to the tail (normalized) |
  | Reachable space | 3 | BFS flood-fill from the cell after a straight, right, or left move: the fraction of the grid still reachable, with the tail cell counted as free |

  The default `obs_type: grid` is instead the flattened H×W board: empty 0, body 0.5, head 1.0, food −1.0.
- **Reward.** Per step: `survival_bonus` (default 0.1, recipe 0.01), plus ±`distance_weight` (default 1.0, recipe 0.3):
  plus if the head is now closer to the food by Manhattan distance, minus if not. Eating food adds `food_reward`
  (default 10, recipe 20). Dying returns `death_penalty` (−10) alone. With recipe values: a step toward food is
  +0.31, a step away is −0.29, and eating is 20 + 0.01 − 0.3 = +19.71 (the new food's distance becomes the baseline,
  so the distance term is negative on the eating step).
- **Episode.** Ends on a wall or self collision (terminated), or after `max_steps` (default 500, recipe 2000;
  truncated). Board defaults to 16×16; the recipe curriculum runs 8×8, 12×12, then 16×16.

##### `Tetris-v0`

- **Action space.** `Discrete(40)`: `action = rotation × 10 + column`, with rotation 0–3 and column 0–9. One step
  places one whole piece: it is dropped straight down at that column in that rotation. A rotation beyond what the piece
  has is clamped to its last one, and the column is clamped so the piece stays inside the board, so several actions can
  be the same placement.
- **State.** `Box(18)`, all values in [0, 1]:

  | Index | Feature |
  |-------|---------|
  | 0 | Lines cleared by the last placement ÷ 4 |
  | 1 | Holes ÷ 200 (empty cells below a filled cell in the same column) |
  | 2 | Bumpiness ÷ 180 (sum of height differences between adjacent columns) |
  | 3 | Sum of column heights ÷ 200 |
  | 4–10 | One-hot of the current piece (7 types) |
  | 11–17 | One-hot of the next piece (7 types) |

  The board is 20 rows × 10 columns. `get_next_states()` returns, for each valid placement of the current piece, the
  4-feature vector (indices 0–3) of the board after that placement. The `actor_critic` trainer scores those and picks
  the best, so it never needs the piece one-hots.
- **Reward.** Per piece placed: `piece_placement` (1.0) + `line_clear_multiplier` (10.0) × lines². So no line is +1,
  one line +11, two +41, three +91, four +161. A placement with no valid position returns `death_penalty` (−2.0).
  The recipe values equal the defaults.
- **Episode.** Game over when a piece cannot be placed (terminated), or after `max_steps` pieces (1000; truncated).
  The goal metric `lines_cleared` is the episode total.

##### `Game2048-v0`

- **Action space.** `Discrete(4)`: 0 UP, 1 DOWN, 2 LEFT, 3 RIGHT. All tiles slide in that direction and equal
  neighbours merge once per move. A move that changes nothing is *invalid*: no tile spawns and the reward is −1.
- **State.** `Box(16)`: the 4×4 board in row-major order. Each tile is `log2(value) / 16`, and an empty cell is 0. A 2
  is 0.0625, a 2048 is 11/16 = 0.6875, a 4096 is 0.75.
- **Reward.** On a valid move: merged points × `merge_multiplier` (1.0) + `empty_tile_bonus` × number of empty cells
  after the move (default 0, DQN recipe 0.1) + `corner_bonus` if the largest tile sits in a corner (default 0, DQN
  recipe 0.5). Merging two 8s scores 16 points. A new tile spawns after each valid move: a 2 with 90%, a 4 with 10%.
  `game2048_lookahead_dqn_v1` sets no shaping, so it trains on merge points only.
- **Episode.** Terminated when no move is possible (board full with no equal neighbours) or after
  `max_invalid_moves` (10) invalid moves in a row; truncated at `max_steps` (2000, counting invalid moves). The goal
  metric `score` is the cumulative merge points, without shaping. `get_next_states()` gives the deterministic board
  after each valid slide, before the random spawn, which is what the lookahead trainer evaluates.

##### `MinAtar-Breakout-v0`

- **Action space.** `Discrete(3)`: 0 NOOP, 1 LEFT, 2 RIGHT. The 2-cell-wide paddle moves one column per step along
  row 9.
- **State.** `Box(400)`: four flattened 10×10 planes. Plane 0 is the paddle (row 9). Plane 1 is the ball. Plane 2 is
  the bricks (rows 1–3, 30 bricks at the start). Plane 3 marks the ball's cell with 1.0 if it is moving down or 0.5 if
  moving up. Only the vertical direction is encoded; horizontal direction is not in the state.
- **Reward.** `brick_reward` (1.0) per brick; `paddle_hit_reward` (0.1) per paddle bounce; +10 for clearing every
  brick (the wall refills and play continues); `death_penalty` (−1.0) when the ball is missed. The ball bounces off
  the side and top walls; hitting the paddle's left cell sends it left, the right cell sends it right. The recipe
  values equal the defaults.
- **Episode.** Terminated when the ball is missed; truncated at `max_steps` (1500).

##### `MinAtar-Asterix-v0`

- **Action space.** `Discrete(6)`: 0 NOOP, 1 LEFT, 2 UP, 3 RIGHT, 4 DOWN, 5 FIRE (FIRE does nothing). The player
  moves one cell, within columns 0–9 and rows 1–8, starting at (5, 5).
- **State.** `Box(400)`, four planes: player; enemies; trail (the cell behind each moving entity, which shows its
  heading); gold.
- **Reward.** `gold_reward` (1.0) when the player reaches a gold item; `death_penalty` (−1.0) on touching an enemy.
  Each new entity enters at the left or right edge into one of 8 row slots and is gold with probability 1/3. With
  `ramping` on (default), spawning and movement speed up about every 100 steps.
- **Episode.** Terminated on enemy contact; truncated at `max_steps` (1000).

##### `MinAtar-Asteroids-v0`

- **Action space.** `Discrete(5)`: 0 NOOP, 1 TURN_LEFT, 2 TURN_RIGHT, 3 THRUST, 4 FIRE. The ship faces one of four
  cardinal directions. Turning rotates 90°. THRUST moves one cell forward and is the only way to move. FIRE launches a
  bullet in the facing direction (at most 4 in flight, each lasting 5 steps). The grid wraps around on every edge.
- **State.** `Box(400)`, four planes: ship position; the cell the ship is facing; asteroids (1.0 large, 0.5 small);
  bullets. The episode starts with 4 large asteroids near the corners; asteroids move every second step.
- **Reward.** `asteroid_hit_reward` × asteroid size per hit: a large asteroid is worth 2.0 and splits into two small
  ones worth 1.0 each. Clearing every asteroid gives `wave_clear_bonus` (5.0) and a new wave. A collision with an
  asteroid returns `death_penalty` (−1.0).
- **Episode.** Terminated on collision; truncated at `max_steps` (1500).

##### `MinAtar-Freeway-v0`

- **Action space.** `Discrete(3)`: 0 NOOP, 1 UP (toward row 0), 2 DOWN (toward row 9). The chicken starts at row 9,
  column 4.
- **State.** `Box(400)`, four planes: the chicken; cars moving left; cars moving right; and a lane plane in which
  the two sidewalk rows (0 and 9) are 1.0 and each of the 8 traffic lanes holds its speed as 1 / (steps per advance).
  Lanes advance every 1 to 3 steps, odd rows travel left and even rows right, with 1–2 cars per lane.
- **Reward.** `cross_reward` (1.0) each time the chicken reaches row 0, after which it returns to row 9. A collision
  costs `death_penalty` (−1.0) and sends the chicken back to row 9.
- **Episode.** Collisions end the episode only when `terminate_on_collision` is true (default false). By default it
  runs to `max_steps` (1500; truncated). The goal metric `score` counts crossings (× `cross_reward`); collision
  penalties affect the training reward but are not subtracted from `score`.

##### `MinAtar-Seaquest-v0`

- **Action space.** `Discrete(6)`: 0 NOOP, 1 LEFT, 2 RIGHT, 3 UP, 4 DOWN, 5 FIRE. LEFT and RIGHT also set the
  facing direction. The submarine moves between row 0 (surface) and row 8. FIRE shoots a torpedo in the facing
  direction (at most 2 in flight).
- **State.** `Box(400)`, four planes: the submarine (1.0, with its nozzle cell 0.5); enemies (sharks 0.7, enemy
  submarines 1.0); divers, plus row 9 filled for each diver held (0–6); torpedoes (yours 1.0, enemy 0.5), plus an
  oxygen gauge across row 0.
- **Reward.** `enemy_kill_reward` (1.0) per kill; `diver_pickup_reward` (0.5) per diver picked up; on reaching the
  surface with divers, `diver_rescue_reward` (2.0) for one diver, or, when holding all 6, 6 × 2.0 + `wave_clear_bonus`
  (5.0) = 17.0. Surfacing refills oxygen (`oxygen_max` 200, drained one per step while submerged). `death_penalty`
  (−1.0) on death. Sharks move every 2 steps; enemy submarines every 3 and sometimes fire when the player is ahead of
  them. Up to 4 enemies and 2 swimming divers are on screen.
- **Episode.** Terminated on an enemy or enemy-torpedo hit, running out of oxygen, or surfacing with no divers;
  truncated at `max_steps` (1500).

##### `MinAtar-SpaceInvaders-v0`

- **Action space.** `Discrete(4)`: 0 NOOP, 1 LEFT, 2 RIGHT, 3 FIRE. The cannon moves along row 9. FIRE launches a
  laser upward (at most 3 in flight).
- **State.** `Box(400)`, four planes: the cannon; aliens; alien bombs; and player lasers plus shields. Shield cells
  on row 8 hold hit points as 1.0 (2 left) or 0.5 (1 left). A wave is 12 aliens in rows 1–3, columns 1, 3, 5, 7.
  Shields sit in columns 2, 5, and 7 with 2 hit points each.
- **Reward.** `alien_kill_reward` (1.0) per alien; `wave_clear_bonus` (5.0) for clearing the wave, which respawns.
  `death_penalty` (−1.0) on death. Aliens step sideways every 4 steps and drop a row at the edge; on each alien step
  there is a 40% chance of a bomb (at most 3 in flight).
- **Episode.** Terminated when a bomb hits the cannon or aliens reach row 9; truncated at `max_steps` (1500).

##### `GridPacMan-v0`

- **Action space.** `Discrete(5)`: 0 NOOP, 1 LEFT, 2 RIGHT, 3 UP, 4 DOWN. Pac-Man moves one cell unless there is a wall.
- **State.** `Box(400)`, four planes: walls; Pac-Man; pellets (regular and power pellets both 1.0); ghosts (1.0
  normally, 0.5 while frightened). The 10×10 maze is fixed. Pac-Man starts at (7, 4) and the four ghosts at (1, 4),
  (1, 5), (3, 1), (3, 8).
- **Reward.** `pellet_reward` (1.0); `power_reward` (2.0, which also frightens the ghosts for 15 steps);
  `ghost_eat_reward` (5.0) for eating a frightened ghost, which sends it home; `clear_bonus` (10.0) for clearing every
  pellet, after which the maze refills; `death_penalty` (−1.0) on touching a ghost that is not frightened. Ghosts
  move every other step, avoid reversing direction, chase Pac-Man by Manhattan distance, and head for fixed corners
  while frightened.
- **Episode.** Terminated on a fatal ghost contact; truncated at `max_steps` (800).

##### `RubiksCube-v0`

- **Action space.** `Discrete(12)`: `action = 2 × face + direction`, with faces ordered U, D, F, B, L, R. Even
  actions are clockwise quarter turns and odd actions counter-clockwise, so `a ^ 1` undoes `a`. `ACTION_NAMES` in
  `envs/rubiks_cube_env.py` follows the same order (U, U', D, D', F, F', B, B', L, L', R, R') and labels moves in
  the play view.
- **State.** `Box(54)`: the 54 sticker colors as `color / 5`, six faces of nine stickers in the order U, D, F, B, L, R.
  The solved cube has every sticker equal to its face index. The move counter is not part of the state.
- **Reward.** Each turn: `step_penalty` (−0.1) + `distance_weight` (0.1) × (previous distance − new distance). The
  turn that solves the cube adds `solve_bonus` (10.0). Distance is the number of mismatched stickers
  (`shaping: sticker`, range 0–54, the default and the recipe setting) or of misplaced corners and edges
  (`shaping: cubie`, range 0–20). A turn that fixes 4 stickers pays −0.1 + 0.4 = +0.3.
- **Episode.** `reset()` applies `scramble_moves` random turns (default 5), never choosing the inverse of the previous
  turn. Terminated when solved; truncated at `max_steps` (default 100; DQN and PPO recipes 50). The `info` dict carries
  `solve_rate` (1.0 or 0.0), the remaining distance, and the move counts.

##### `MultiTurnAgentGym-v0`

- **Action space.** `Discrete(8)`, one tool call per step: 0 FINISH_TASK, 1 QUERY_DATABASE, 2 SEND_EMAIL,
  3 SEARCH_KB, 4 CALCULATE, 5 ESCALATE_HUMAN, 6 RETRY_TOOL, 7 CLARIFY_QUERY.
- **State** (`obs_mode: vector`, used by SB3): 32 floats in [0, 1].

  | Index | Feature |
  |-------|---------|
  | 0 | Turn count ÷ `max_steps` |
  | 1–8 | One-hot of the active scenario |
  | 9–16 | One-hot of the last tool called |
  | 17 | Last tool status (1 success, 0 error or none yet) |
  | 18 | Goal progress: completed milestones ÷ required milestones |
  | 19–26 | Bitmask of tools used so far |
  | 27 | 1 if the same tool was called twice in a row |
  | 28–31 | Scenario flags: requires email, requires calculation, is escalation, is blocked |

  With `obs_mode: text` (used by Agent GRPO) the state is a string with the query, the last tool result, progress,
  and the remaining step budget.
- **Reward.** `step_reward` (0.5) for a tool call that matches the scenario's next milestone; `invalid_penalty` (0.2)
  for a redundant or irrelevant call, with an extra −0.1 for repeating the same invalid tool; `turn_penalty` (0.05)
  every step; −1.0 for `FINISH_TASK` before the required milestones are done; `completion_reward` (2.0) when
  `FINISH_TASK` follows all verified milestones. `tool_failure_prob` (0) can inject transient tool errors.
- **Episode.** One of 8 fixed scenarios is picked per episode (or fixed with `scenario_idx`): order status and delay
  notification, refund policy search and calculation, system triage and team alert, billing query and tax
  calculation, security-breach escalation, ambiguous order clarification, database timeout and retry, and end-to-end
  customer-support triage. Each defines a required tool sequence ending in `FINISH_TASK`. `FINISH_TASK` ends the
  episode (success only if all milestones were met); otherwise it is truncated at `max_steps` (8).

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
Stamped `eval_suite: rubiks_cube` gates via `GymSuite` at final curriculum depth from `train_config.json` (policy
only; arena stays shared depth-10). The one live run of this recipe (mission `2413c410`) was stopped at iteration 10
with `solve_rate` 0.0, so the target has not been met by the policy.

**Autodidactic value net + beam search (`rubiks_autodidactic_v1`).** A model-free policy struggles on this
environment, so this recipe uses `trainer_type: autodidactic_value`. It has no `hyperparameters`; the `autodidactic:`
block holds the settings:

- **Data:** backward scrambles from the solved cube; each state's label is its walk length from solved, up to
  `max_depth` 12 (300,000 samples).
- **Model:** a value network (324 → 512 → 256 → 1) trained with MSE for 10 epochs (seed 0). Training MSE is posted as
  `loss`.
- **Solve:** beam search over the simulator, width 256, depth 12 (`beam_width`, `beam_max_steps`), ranking states by
  predicted distance.
- **Eval and play:** `train_config.json` records `eval_search: beam`. The recipe stamps `eval_suite: rubiks_cube`, so
  mission gate is `GymSuite` (seeds `1000 + ep`, FailSlice) at final curriculum depth; play and tournament load
  `BeamPlayer`/`beam_solve` (arena seeds `2000 + ep`, shared depth-10). The play inspector shows the value net's score
  for each of the 12 turns (minus the predicted moves-to-solve after the turn, with a softmax for the bars); the move
  played comes from the beam search.
- **Models page:** the trainer writes no reward, so the registry shows the mission's `solve_rate` as the best metric.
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
| `mlx_lora_v1` | `mlx_lora` (`mlx_sft`) | `gemma-3-12b-it-4bit`; prompt/completion JSONL | `eval_loss` ≤ 1.5 and `robustness_pass_rate` | Local LoRA via the SFT runner; `best/` is lowest Val loss; `save_every` matches `steps_per_eval` 100 |
| `sft_llama_lora_v1` | `sft` (`mlx_sft`) | `Meta-Llama-3.1-8B-Instruct-4bit`; `train.jsonl` | `eval_loss` ≤ 1.2 and `robustness_pass_rate` | MLX LoRA; `best/` lowest Val loss; complete only if `robustness_context` holds vs baseline |
| `reasoning_star_v1` | `star` (`mlx_star`) | `gemma-3-1b-it-4bit`; exact-match cases | `pass_rate` ≥ 0.75 | STaR with rationalization |
| `reasoning_star_smoke_v1` | `star` | same, 2 iterations | `pass_rate` ≥ 0.01 | Wiring check |
| `cpt_smoke_v1` | `cpt` (`mlx_cpt`) | `gemma-3-1b-it-4bit`; `cpt_smoke.jsonl` | `eval_loss` ≤ 10 and `robustness_pass_rate` | Full-sequence cross-entropy on a handful of `{"text"}` documents (1 iteration). Not `path_verify`; `robustness_context` must not drop vs baseline |
| `cpt_wikitext_v1` | `cpt` (`mlx_cpt`) | `gemma-3-1b-it-4bit`; `cpt_wikitext@1`; suite `cpt_perplexity` | `eval_loss` ≤ 2.5 and `robustness_pass_rate` | Full-sequence CE; lowest-`Val loss` `best/`; `robustness_context` must not drop vs baseline |
| `ensemble_decision_cpt_sft_v1` (product) | `post-training` | CPT WikiText → decision SFT → RLCD foundation | stage CPT `eval_loss` ≤ 3.5 → SFT ≤ 2.5; terminal `brier`/`ece`/`nll` | Precursor CPT/SFT then foundation RLCD; not standalone CPT promote ≤ 2.5 |
| `rpt_smoke_v1` | `rpt` (`mlx_rpt`) | `gemma-3-1b-it-4bit`; suite `rpt_prefix` | path_verify (v1.1.0) | A handful of text prefixes, 2 generations each, short completions (1 iteration); completes on clean train + checkpoint + `experiment_manifest` |
| `grpo_packed_async_smoke_v1` | `grpo` | `mlx_grpo_routing`; `prompts_per_step=2` | path_verify (v1.1.0) | Packed multi-prompt × K latency smoke; `report_window_steps` pinned to iters |
| `grft_harvest_smoke_v1` | `agrpo` / harvest | `astrarl.cli grft_harvest` | path_verify (v1.1.0) | Live G-RFT → verified SFT JSONL; Orchestrator completes without 0.01 metric bar |
| `nemotron_rpt_math_v1` | `rpt` | `nemotron_cc_math@1` | `reward_rate` ≥ 0.01 | Bounded Nemotron-CC-Math RPT |
| `nemotron_cpt_code_v1` | `cpt` | `nemotron_pretraining_code@1`; suite `cpt_perplexity` | `eval_loss` ≤ 20 and `robustness_pass_rate` | Bounded Nemotron code CPT; `robustness_context` must not drop vs baseline |
| `nemotron_rlvr_grpo_v1` | `grpo` | `mlx_grpo_generic` + `nemotron_rl_math@1` | `mean_reward` ≥ 0.01 | Bounded Nemotron RLVR; platform verifier, no product plugin |
| `nemotron_sft_replay_v1` | `sft` | `nemotron_post_training@1` | `eval_loss` ≤ 20 and `robustness_pass_rate` | Bounded post-training SFT replay; `best/` is lowest Val loss |
| `rpt_reasoning_v1` | `rpt` (`mlx_rpt`) | `DeepSeek-R1-Distill-Qwen-1.5B-4bit`; `rpt_gsm8k@1` | `reward_rate` ≥ 0.35 | Entropy-filtered prefix GRPO ($G=4$, `max_tokens=256`, DAPO clip-higher `[0.2, 0.28]`, 4 prefixes/step) |
| `hstu_ml1m_v1` (v1.2.0) | `hstu` | MovieLens-1M | `hr_at_10` ≥ 0.05 (0.35) | From-scratch HSTU next-item model |
| `lstm_spy_return_v1` | `lstm` | SPY daily (`spy_daily@1`) | `mae` ≤ 0.0075 and `mae_ratio` ≤ 1.0 | From-scratch LSTM next-day log-return forecast |

- **`mlx_lora_v1`:** LoRA rank 8, scale 20, 16 layers, lr 1e-5, 600 iterations, batch 1, max sequence 2560,
  gradient checkpointing, `mask_prompt` on (loss only on the completion). Validation: 25 batches every 100 steps.
  `save_every` is 100, matching `steps_per_eval`, so the lowest Val-loss snapshot can become `best/`.
  `eval_loss` is lower-is-better, so the target is an upper bound. Completion also requires `robustness_context` not to drop vs the run baseline.
- **`sft_llama_lora_v1`:** MLX LoRA on `Meta-Llama-3.1-8B-Instruct-4bit`: 16 layers, rank 16, scale 20.0,
  dropout 0.05, lr 5e-5, 300 iterations, batch 2 × grad accum 2, gradient checkpointing, 10% validation split
  (`save_every` = `steps_per_eval` = 50), max sequence 2048, `mask_prompt` and `preserve_reasoning` on. It is
  dispatched by name; there is no env-map default for plain `sft`.
- **`reasoning_star_v1`:** Self-Taught Reasoner on exact-match arithmetic and logic JSONL cases. It samples
  `k_samples` 4 rationales per case (temperature 1.0); failed direct rollouts are retried with a hinted prompt
  (`rationalize_temp` 0.8, via `rationalize_hint`). 40 iterations. Bind
  `use_case=demo_reasoning` at mission creation; it is a platform demo, not a product routing recipe.
- **`cpt_wikitext_v1`:** Continued pre-training on WikiText-2 raw articles pinned via AstraData
  (`dataset_id: cpt_wikitext`, `dataset_rev: 1`, `eval_suite: cpt_perplexity`,
  `capability_suite: robustness_context`).
  - **Method:** Full-sequence LoRA CE (`mask_prompt: false`) — every token is a next-token
    target, unlike SFT which masks the prompt and scores only the assistant completion.
    Overlapping `--pack-sequences` into `max_seq_length` 1024, `--grad-checkpoint`, 8 LoRA
    layers / rank 16 / lr `5e-5` / 50 iters on `gemma-3-1b-it-4bit`. `best/` is the lowest
    `Val loss` snapshot (`steps_per_eval` 10). Pivots may adjust `learning_rate` and `iters`.
  - **Eval:** (1) Trainer Val CE → `eval_loss` ≤ 2.5 (suite `cpt_perplexity`;
    `perplexity = exp(eval_loss)`). (2) `robustness_context` on `best/` must not drop vs the
    run baseline; `robustness_pass_rate: 0.0` is presence only. Routing `bare_eval` is not
    the CPT gate.
- **`ensemble_decision_cpt_sft_v1`:** Product `post-training` pipeline for decision models
  (Ensemble `astra_recipes/`, v1.0.1+). Three stages on `gemma-3-1b-it-4bit`:
  1. **CPT** — `cpt_wikitext@1` full-sequence CE; precursor gate **`eval_loss` ≤ 3.5**
     (not standalone `cpt_wikitext_v1` promote ≤ 2.5 — that bar stalled at best ~3.136).
  2. **SFT** — `foundation_sft.jsonl` (`decision_prompt` → `Answer: <label>`); gate
     **`eval_loss` ≤ 2.5** + `robustness_context` survival.
  3. **RLCD** — `ensemble_decision_foundation_v1` on `foundation_train.jsonl`; terminal
     mission gate is `decision_calib` post-T **brier / ece / nll**.
  Capability on CPT/SFT is `robustness_context` (not routing `bare_eval`). The loop’s
  `PivotEngine` tracks each **stage** bar (`eval_loss` on CPT/SFT), not terminal `brier`,
  until RLCD. Adapters are stage-scoped
  (`adapters/astra_<id>_stage1_cpt_iterN/best`, …`_stage2_sft_…`, …`_stage3_rlcd_…`).
  Do **not** promote the SFT tip alone to `:8082`. Dispatch with `use_case=ensemble`;
  sync `foundation_sft.jsonl` to Mini `finetune/data/decision/foundation/` before launch.
- **`rpt_reasoning_v1`:** Reinforcement Pre-Training (arXiv:2506.08007) on `DeepSeek-R1-Distill-Qwen-1.5B-4bit`.
  Fueled by AstraData `dataset_id: rpt_gsm8k`, `dataset_rev: 1` (frozen GSM8K math traces; no silent fallback to smoke
  data); stamps `eval_suite: rpt_prefix`. Filters corpus token positions via top-16 Shannon entropy
  (`proxy_model: self`, `entropy_threshold: 0.5`, up to 4 positions/doc), samples $G=4$ think-then-predict rollouts
  (`max_tokens: 256`, `temp: 0.8`, `dynamic_sample_retries: 2`), and updates 8 LoRA layers (`rank: 16`) with
  within-group GRPO advantages, DAPO clip-higher (`[0.2, 0.28]`), 4 prefixes/step gradient accumulation, and
  `max_grad_norm: 1.0`. Pivots may adjust `temp`, `num_generations`, and `dynamic_sample_retries`.
- **`grpo_packed_async_smoke_v1` / `grft_harvest_smoke_v1`:** Phase 149–152 path-verify recipes — packed
  `prompts_per_step×K` GRPO latency smoke (bind `use_case=ensemble` at dispatch), and AgentGym `agrpo` with
  `token_turn_credit` + canonical `trajectories.jsonl`. Standalone live G-RFT harvest is
  `python -m astrarl.cli grft_harvest` (not the agrpo mission). Serial Mini runner:
  [`scripts/smoke_phase149.sh`](../scripts/smoke_phase149.sh) (idle-gate; dispatch retries; one mission at a time).
- **`nemotron_*`:** Bounded Mini-safe Nemotron slices (`nemotron_cc_math` / `nemotron_pretraining_code` /
  `nemotron_rl_math` / `nemotron_post_training`) for RPT, CPT, `mlx_grpo_generic` RLVR, and AstraTune SFT replay.
- **`nemotron_rlvr_grpo_v1`:** Materialize `nemotron_rl_math@1` to
  `data/astradata/nemotron_rl_math/1/rlvr.jsonl` under the Mini `finetune_dir`. The slice comes
  from public `nvidia/Nemotron-RL-Math-v2` (`data/train.jsonl` when the rows API is unavailable).
  The source field `verifier_type` is not copied, so kept rows stamp `exact_match`.
  Dispatch with no `use_case`. `astrarl.cli grpo_generic` then loads platform RLVR hooks, scores
  `exact_match` / `exact` / `em` rows, and prints `Mean reward:` from that same verifier. The
  mission gates on live `mean_reward` ≥ 0.01. That bar is a wiring check, not a Nemotron
  benchmark score. `steps_per_eval` matches `iters` so the 2-step run prints a post-update mean
  reward. A bound product `use_case` still loads that plugin and does not use the platform scorer.
  Mini mission `b1a838a5` printed baseline and post-update `mean_reward` `0.0` and recorded that
  same number. The score stayed below `0.01`, so the mission stayed incomplete.
- **Smoke recipes** (`*_smoke_v1`): 1–2 iterations on a 1B model to verify wiring, never quality. Phase 152:
  `rpt_smoke_v1` / `grpo_packed_async_smoke_v1` / `grft_harvest_smoke_v1` set `path_verify: true` +
  `report_window_steps` so the Orchestrator **completes** on clean sandbox + checkpoint +
  `experiment_manifest.json` (criterion stamped; no unreachable 0.01 metric bar). Promote recipes keep
  real targets. Dispatch goal text for `path_verify` recipes ends with “Path verify: complete on
  sandbox + checkpoint + experiment_manifest” (no “to achieve 0.01 …” promote clause). Ensemble
  product smokes (`ensemble_*_smoke`, v1.1.0+) follow the same `path_verify` contract when loaded via
  `ASTRA_PRODUCT_RECIPES`. Run **one Mini mission at a time**; prefer `./scripts/smoke_phase149.sh`.
- **`hstu_ml1m_v1`:** HSTU (`d_model` 64, 2 layers, 2 heads, `max_len` 50, dropout 0.1) trained from scratch with
  a PyTorch loop (`backend/trainers/hstu_train.py`), 5 epochs, batch 256, lr 1e-3. Data is pinned by
  `dataset_id`@`dataset_rev` (`hstu_ml1m`@1, no silent re-download without a revision bump), and the goal metric
  comes from the AstraEval suite `hstu_hr10`@1 (HR@10). It runs in the local sandbox, not on the Mini's MLX stack. The
  recipe is authoritative.
- **`lstm_spy_return_v1`:** LSTM (`lookback` 32, `hidden_size` 64, 2 layers, dropout 0.1) trained from scratch
  with a PyTorch loop (`backend/trainers/lstm_train.py`), 20 epochs, batch 64, lr 1e-3. It predicts the next
  SPY daily log return. Data is pinned by `dataset_id`@`dataset_rev` (`spy_daily`@1, closes through 2026-12-24).
  The chronological split is train through 2019, val through 2022, then test. The goal metrics come from the
  AstraEval suite `spy_return_mae`@1: held-out `mae` and `mae_ratio` against the naive last-value baseline.
  Both are lower-is-better. It runs in the local sandbox, not on the Mini's MLX stack. The recipe is
  authoritative. This is a forecasting demo, not a trading system.

---

## 5. Adding a recipe

1. Create `recipes/<name>.yaml` with the fields in §1. State the design intent and any incident history in `description`. For promote recipes, add optional `method` / `eval` so the Recipes card matches `/docs` wording; otherwise the UI fills both from `task_type`.
2. If it should be the default for an environment, add it to `_ENV_RECIPE` in `backend/agent/code_generator.py`.
   Otherwise it is reached by name.
3. For a custom trainer, set `trainer_type` and make sure the state machine and codegen have a branch for it. The
   Rubik's `autodidactic_value` path in `code_generator.py` and `state_machine.py` is a worked example.
4. Add a unit test that the recipe loads and that its `env_id` and `algorithm` resolve to it
   (see `tests/unit/test_rubiks_search.py` and `tests/unit/test_recipe_dispatch.py`).
5. Update the tables in this document.
