# ASTRA: Product Requirements Document (PRD)

**Project Name:** ASTRA (**A**utonomous **S**trategic **Tr**aining **A**gent)  
**Status:** Complete flywheel (Epoch 11: AstraData + AstraEval) plus AstraPreTrain CPT and RPT (Epoch 13); see DESIGN § 2.4–2.6
**Target:** Autonomous Machine Learning Orchestration

---

## 1. Executive Summary
ASTRA is an autonomous agent designed to manage the end-to-end lifecycle of Reinforcement Learning (RL) and Machine Learning (ML) training. It leverages lessons from high-performance Snake, Tetris, 2048, Rubik's Cube, the MinAtar arcade suite (Breakout, Space Invaders, Asteroids, Asterix, Freeway, Seaquest), Grid Pac-Man, and MultiTurnAgentGym AI implementations to automate curriculum shifts, reward shaping, tournament evaluation, and competitive benchmarking.


## 2. Problem Statement
Manual ML training is repetitive and error-prone. Engineers often spend hours:
- Monitoring training logs for convergence or plateaus.
- Manually adjusting grid sizes or difficulty levels (Curriculum Learning).
- Comparing different algorithms (PPO vs DQN) across multiple seeds.
- Writing boilerplate code for model saving and performance plotting.

## 3. Goals & Objectives
- **Autonomy**: Reduce human intervention in the training loop by 80%.
- **Optimization**: Discover better hyperparameter and reward configurations through automated experimentation.
- **Observability**: Provide high-fidelity insights into *why* a model is performing via feature map analysis.
- **Portability**: Create a system that can be easily plugged into different environments (Snake, Tetris, 2048, Rubik's Cube, MinAtar arcade suite, Grid Pac-Man, MultiTurnAgentGym, Finance, etc.).

## 4. Key Features

### 4.1. Autonomous Curriculum Manager
- Automatically shifts training phases based on success metrics.
- Scales environment complexity (e.g., grid size) without manual restarts.

### 4.2. Multi-Agent Orchestrator
- Dispatches parallel training jobs for different algorithms (PPO, DQN, A2C).
- Implements "Survival of the Fittest" where underperforming experiments are pruned.

### 4.3. Dynamic Reward Evolver
- Tests variations of reward shaping automatically when structural pivots (HP tune, arch change, algo switch) are exhausted.
- Supported game environments expose configurable reward shaping parameters:
  - **Snake-v0**: `food_reward`, `death_penalty`, `survival_bonus`, `distance_weight`.
  - **Game2048-v0**: `merge_multiplier`, `empty_tile_bonus`, `corner_bonus`.
  - **RubiksCube-v0**: `max_steps`, `solve_bonus`, `step_penalty`, `distance_weight`, `shaping` (`sticker` or `cubie`; invalid values are dropped). `scramble_moves` (scramble depth) is owned by the recipe and its curriculum and is not a pivot knob; stamped `GymSuite` gates at final curriculum depth from `train_config.json` (arena stays shared depth-10). `eval_lookahead` (0/1/2) is recipe-owned and is not a pivot knob either. `trainer_type: autodidactic_value` (recipe `rubiks_autodidactic_v1`) trains the stage-2 value net on backward scrambles and solves by beam search; the recipe owns it and it is not a pivot knob.
  - **MinAtar Suite** (`MinAtar-Breakout-v0`, `MinAtar-SpaceInvaders-v0`, `MinAtar-Asteroids-v0`, `MinAtar-Asterix-v0`, `MinAtar-Freeway-v0`, `MinAtar-Seaquest-v0`): `brick_reward`, `alien_kill_reward`, `asteroid_hit_reward`, `gold_reward`, `cross_reward`, `enemy_kill_reward`, `diver_rescue_reward`, `death_penalty`.
  - **GridPacMan-v0**: `pellet_reward`, `power_reward`, `ghost_eat_reward`, `clear_bonus`, `death_penalty`.
  At escalation level 3 the pivot agent proposes `env_kwargs` overrides from the **current** env's allowlist (`env_reward_guidance(env_id)` — Seaquest uses diver/oxygen keys, not Snake `food_reward`). These flow through pivot → plan → code generator → `astragym.make()` automatically.
- **Algorithm-locked escalation**: when a mission goal explicitly names an algorithm (e.g. "Train a Snake-v0 DQN agent", including Phase 68 canonical recipe-dispatch goals), ASTRA never switches away from that trainer. Escalation level 2 remaps to reward shaping instead. Aliases count as the same trainer (`SB3 PPO` is PPO), so a PPO-titled run cannot slip the lock by renaming.
  - **Unnamed RL missions**: a goal that only says "RL agent" (no PPO/DQN/A2C/…) is unlocked. The first plan is seeded from the env recipe's `algorithm` and matching hyperparameters when present (Seaquest → DQN at `lr=2.5e-4`, not the PPO prior). At escalation level 2, a pivot that does not actually change trainer (`SB3 PPO` → `PPO`) is rewritten to a different discrete SB3 algorithm **once**; at level 3+ the next untried canonical trainer is forced (PPO → A2C). A real switch resets leftover `env_kwargs`, seeds matching-recipe or SB3-default HPs, restarts the stall clock, and does **not** revert to the previous algorithm's best checkpoint. Custom Tetris/2048 trainers are left alone.
- **Escalation persistence**: the consecutive-failed-pivot counter (`pivot_escalation_count`) is saved to the DB after every pivot and restored on server restart, so long-running missions correctly escalate even across process restarts or crashes. Reverting a regressed architecture restores the checkpoint but does not forgive the failed search attempt; the counter remains incremented so deep escalation and convergence remain reachable.
- **Convergence stop**: a mission that has maxed out escalation and still not set a new best for many evaluated iterations is recognized as converged below target — it is stopped and marked `stalled` (terminal) with `error_log` `converged_below_target:…` and its best checkpoint kept. Resume is not offered; start a new mission. User cancel, gate reject, max retries, and a `PATCH` that asks for `stalled` without that prefix are `failed` with a reason (Resume is still available). Process shutdown without a user-cancel flag stays `pending` so the mission can resume. Targets that exceed a recipe's declared empirical ceiling are rejected when the mission is created.

### 4.4. The Registry & Benchmark Suite
- Persistent storage for models, weights, and training metadata.
- Automated "Tournament Mode" to compare new models against the current "Champion."

### 4.5. Smart Visualizer
- Automatically captures video of "Breakthrough Moments."
- Generates CNN activation maps and feature plots.
- **Play / inference / inspect**: Live canvas on `/models/{id}` for Gym policies (Snake, Tetris, 2048, Rubik's Cube as a draggable 3D cube plus a flat six-face net, with camera-aim → pause → layer-turn sequencing and a short hold after solve, MinAtar suite, Grid Pac-Man, AgentGym). Non-game / routing LoRA champions use a prompt → completion panel backed by Mini SSH inference. HSTU, LSTM, retrieval, classical ML, and prompt-edit checkpoints open an inspect panel with held-out metrics, not a chat prompt. Missions train; models run the checkpoint.
- **Tournament**: Gym arenas stay fixed-seed rollouts. Routing / NLP arenas rank LoRA adapters from registered suite metrics and may crown a domain champion.

### 4.6. Autonomous Iteration Loop
- Continuous "Plan-Train-Evaluate-Refine" cycle.
- System autonomously restarts or pivots training strategies if goals are not met within predicted timelines.
- Learns from failed iterations to adjust future hyperparameters or curriculum steps.

### 4.7. Autonomous Code Implementation
- ASTRA can generate necessary training scripts across various paradigms:
  - **RL**: Environment wrappers, reward functions, and policy networks.
  - **SFT**: Tokenization logic, prompt templates, and supervised loss functions.
  - **ML**: Feature engineering, data loaders, and standard classification/regression architectures.
- Autonomously fixes bugs in training code by analyzing error logs and stack traces.

### 4.8. Secure Sandboxed Execution
- All generated code runs in an isolated sandbox to protect the host system. The sandbox type depends on the hardware target: **Docker/Podman** (cloud or CPU-only workloads) or a **restricted host subprocess** (Apple Silicon, where Metal GPU is not accessible inside Docker).
- Resource constraints (CPU/GPU/RAM) are enforced at the sandbox level to prevent runaway processes.

### 4.9. Training Recipes & Crystallization
- **Recipe Generation**: Upon achieving a goal, ASTRA can "crystallize" the successful strategy into a **Training Recipe** (`auto_crystallize` defaults to off; manual crystallization is available via `POST /recipes/crystallize/{mission_id}`). Fixed-recipe LM, pretraining, retrieval, recommender, and forecast task types (`dpo`, `grpo`, `agrpo`, `distill`, `rft`, `opd`, `rlcd`, `prompt`, `sft`, `post-training`, `star`, `rpt`, `cpt`, `embed`, `rerank`, `hstu`, `lstm`) are excluded — their dispatch loads canonical recipes, so per-mission crystallized copies would be orphaned dead weight.
- **Strategy Sharing**: Recipes are stored in a global library, allowing ASTRA to "warm-start" new, similar goals by retrieving and adapting existing recipes.
- **Recipe Evolution**: ASTRA can treat a recipe as a "DNA" strand, mutating and improving it across different training runs to discover universal "Golden Recipes" for specific domains (e.g., "The Golden Snake Recipe").

### 4.10. Predefined "Golden" Recipes
- ASTRA ships with a set of **Predefined Base Recipes** derived from proven, high-performance training runs (e.g., Snake, Tetris, 2048, Rubik's Cube, MinAtar arcade, and Grid Pac-Man).
- These recipes serve as the "Initial Knowledge" of the system, allowing users to achieve expert-level results on day one for common tasks.

### 4.11. Crash-Safe Mission Persistence
- **Stateful Resumption**: If the system is interrupted (crash, power loss, restart), ASTRA automatically recovers the state of all "In-Progress" missions.
- **Checkpoint-Aware Training**: All trainers are required to save frequent checkpoints (weights + optimizer state) to the **File Store** (`data/` volume) at regular intervals (target: every 2–5 minutes of wall-clock training time), ensuring no more than a few minutes of progress is lost. Checkpoint paths are registered as metadata in the Model Registry for discovery. Post-training / GRPO mid-saves also drive a plan **resume cursor** so an Astra restart warm-starts directly from the exact numbered `.safetensors` checkpoint over SSH (without clobbering `best/`), honors remaining `iters`, and offsets subsequent checkpoint numbering monotonically.
- **Atomic State Transitions**: Loop transitions (e.g., from Training to Eval) are logged as atomic events in the Mission Store to prevent duplicate or inconsistent execution upon resume.

### 4.12. Resilience & Rigor (Harness Principles)
- **Skeptical Peer Review**: Implements a GAN-like architecture where a "Safety Critic" must audit and approve plans before execution, driving higher quality through iterative internal critique.
- **Artifact-Driven Context**: Uses a structured Mission Manifest to maintain a "Single Source of Truth," allowing the agent to reset its context window and avoid the performance degradation associated with long conversation histories.
- **Multi-Dimensional Validation**: Evaluates success using a complex rubric (Validation Contract) rather than a single metric, ensuring model health and robustness.

### 4.13. Lookahead-Augmented DQN for 2048
- Equips DQN with 1-step successor state evaluation via `get_next_states()` on `Game2048-v0`, breaking past blind trial-and-error exploration limits to reach 4096+ tile values.
- Employs a specialized `Game2048ValueNet` architecture with target network stabilization.

### 4.14. Live Policy Audit & Explainability Inspector
- Streams real-time action probabilities, Q-values, and Shannon policy entropy over WebSockets to the model play page (`/models/{id}`). Search-based players (Rubik's Cube `autodidactic_value`) have no policy, so for each of the 12 turns they send a score (minus the value net's predicted moves-to-solve after that turn) as the Q-value and its softmax as the probability. The move actually played comes from the full beam search, so it is not always the top bar.
- Features confidence indicators and high certainty vs. high exploration categorization, providing immediate visibility into model decision dynamics.

### 4.15. MinAtar Arcade Benchmark Suite
- Six MinAtar games plus Grid Pac-Man, all 10×10 pure Python/NumPy (>50k steps/sec): **Breakout**, **Space Invaders**, **Asteroids**, **Asterix**, **Freeway**, **Seaquest**, and **GridPacMan-v0**.
- High-fidelity symbolic arcade physics, projectile/ghost collision, ramping spawn (Asterix), and dedicated HUD palettes. Grid Pac-Man's mouth rotates with `_player_dir` (0 right, 1 down, 2 left, 3 up) so the live player faces the direction he is walking. Leftover-pellet ghosts do not reverse when another tile is open, break Manhattan ties UP/LEFT/DOWN/RIGHT, and step every other tick so the endgame is a chase instead of a corridor slide.
- Grid Pac-Man is a discrete 5-action Gym env (PPO/DQN/A2C). The shipped recipe `grid_pacman_dqn_v1` still seeds unnamed goals as DQN. Named PPO: `ea4abb36` eval'd 270 against a 50 target; the 400-score follow-up `9b49aa78` (shaped `pellet_reward=10`) completed at 529 and plays ~530.

### 4.16. Model Registry & Tournament Leaderboard
- **Display names**: Gym auto-sync builds `{Algo} {EnvId} ({mission8})` (e.g. `PPO MinAtar-Asteroids-v0 (3e541012)`, `ActorCritic Tetris-v0 (8ee2a37b)`). The algo label prefers `checkpoints/best_model_algo.txt`, then `canonicalize_algorithm(train_config.algorithm)` so plan aliases (`SB3 PPO`, `custom_actor_critic`) never become the card title. Completed non-RL missions with checkpoints auto-sync via `_auto_sync_completed_missions` as `{recipe} ({mission8})` (deduped against manual `astra-…` rows by mission ID, 8-char adapter prefix, and checkpoint path, and honoring deletion markers).
- **Gym arenas**: head-to-head across fixed deterministic seeds (`2000 + ep`). The arena crowns only a **unique** top of the leaderboard (`update_champion`, sent true by the UI) — if two or more models tie on mean score and win rate, `champion_id` is null (no discovery-order crown; UI shows Tie — no champion). Tied rows share a competition rank. Rubik's Cube is the exception to per-checkpoint envs below: eligible models play the same 10-move scrambles and are scored solved or not. Eligibility: `autodidactic_value` beam checkpoints, or policy checkpoints whose train `scramble_moves >= 10` — shallow 3/7-move smokes are omitted so they do not fill the board at 0%. `scramble_moves` is recipe/curriculum-owned (pivots cannot change it). Otherwise each checkpoint is scored in its own `train_config` env — the same table the model player loads — not a shared env from the first zip. Reward-shaped Pac-Man (`pellet_reward=10`) therefore ranks near play (~530), not on default 1-point dots. Computes mean, std, min, max, per-seed scores, and tie-split win rates; leaderboard rows show `env_kwargs` when they differ from defaults. A value-net checkpoint (`autodidactic_value`) plays by beam search and scores 1 for a solved cube, 0 otherwise.
- **LoRA / metric-ranked arenas** (`routing`, `nlp`, `star`, `rlcd`, `agrpo`, `cpt`, `rpt`, `hstu`, `lstm`, `embed`, `rerank`, `ml`, `prompt`): rank registry models by registered suite metrics (`pass_rate`×100, `reward_rate`×100, `hr_at_10`×100, `100/(1+mae)`, `100/(1+eval_loss)`, or `100/(1+brier)` → `routing_bare` / `rpt_prefix` / `hstu_hr10` / `spy_return_mae` / `nlp_loss` / `decision_calib`, with checkpoint/telemetry fallback). Mini `adapters/…` paths are valid candidates; no live `bare_eval` on the arena button.
- **Models UI filter**: `/models` Target Environment defaults to **All Models**, dynamically lists every registered domain with counts (so `star`, `rlcd`, `agrpo`, `cpt`, `rpt`, `hstu`, `lstm`, etc. are never hidden), and selects the arena when a specific environment or domain is chosen.
- **Gym AstraEval suites**: platform recipes stamp `eval_suite` / `suite_rev: 1`; the loop gates on `GymSuite` (FailSlice seed ids) and create-time ceilings come from the suite. Mission gate depth for Rubik follows final curriculum `scramble_moves` in `train_config.json`; the arena stays on shared depth-10.
- Registry `best_metric_value` tracks mission scores / `checkpoints/best_score.txt` after insert. Models without a `best_score.txt` (the Rubik's value-net trainer, which has no reward) take the mission's goal metric instead (for example `solve_rate`). Deleting a model leaves a `<checkpoint>.registry_deleted` marker so the disk scan does not re-register it; a newer checkpoint from the same mission registers again. Crowning a model is exclusive per **domain** (`Snake-v0`, `routing`, `nlp`, …).

### 4.17. Recipe Library, Lineage DAG Visualizer & Unified Mission Dispatch
- Searchable gallery of canonical training blueprints across RL, Fine-tuning, and ML paradigms.
- **Platform vs product packs**: Astra `recipes/` is platform-only (env RL, AgentGym, hstu, lstm, local `mlx_lora`). Product knobs (e.g. Ensemble `ensemble_*.yaml`) live in the product repo and are listed/loaded via `ASTRA_PRODUCT_RECIPES=use_case:/path` after the platform dir ([DESIGN.md §2.5–§3](DESIGN.md)).
- **Source filters (UI)**: Recipes page checkboxes for Astra built-in vs each configured product (keys from `GET /recipes/packs` / recipe `source`+`product` metadata — not hardcoded brands), with per-source and filtered counts ([UX_SPEC.md §2.3](UX_SPEC.md)).
- Lineage tree DAG visualizer tracking genetic evolution, hyperparameter mutations, and generational wins.
- **Converged Mission Creation & Dispatch**: Unified pipeline (`POST /missions` and `POST /recipes/{name}/dispatch` → same `MissionCreate`). Goal prompt carries intent (+ optional `use_case:` marker); recipe seeds `task_type` / training HPs / ceilings (not the product plugin); `use_case` binds at create (field, goal marker, or Lead Agent from the product named in the goal — create/goal always wins; never `learner_id` as `use_case`). Canonical goals: promote missions use `Train a <env_id> <algo> agent to achieve <target_value> <metric_name>`; **`path_verify` smokes** use recipe description + a path-verify suffix (no fake “to achieve 0.01” bar in the displayed goal). Wiring: [DESIGN.md §3](DESIGN.md).

### 4.18. SFT Post-Training with Strict Held-Out Splitting & Reasoning Preservation
- End-to-end Supervised Fine-Tuning orchestrator via `SFTTrainer` supporting HuggingFace Transformers, PEFT (LoRA/QLoRA), and TRL.
- **Strict Held-Out Validation**: Enforces deterministic held-out dataset splitting (`val_split`, fixed seed 42) to eliminate in-sample evaluation overfitting and data leakage.
- **Chain-of-Thought (CoT) Preservation**: Automatically extracts, preserves, and formats `<think>...</think>` internal reasoning traces in multi-turn dialogues and completion records.
- **Comprehensive Telemetry & Checkpointing**: Emits live `train_loss`, `eval_loss`, and `perplexity` (`exp(eval_loss)`) metrics to the dashboard. `best/` is the lowest Val-loss snapshot. Mission complete requires `eval_loss` and a capability score that did not drop vs the run baseline.
- **AST-Guarded Code Generation & Self-Healing**: Resilient code generation and error analyzer self-healing that validate script syntax via Python's `ast` parser and fall back to canonical execution scripts against autoregressive coder degeneration. Gym-coupled RL scripts are post-patched so `astragym.make(gym_id)` / `env = _astra_gym.raw_env` cannot be omitted or swapped (legacy `gym.make` is rewritten; Pac-Man `9b49aa78` healed into Space Invaders after `NameError: env`).

### 4.19. Remote MLX Fine-Tune on Apple Silicon Cluster
- Apple Silicon Mac Mini compute offload for MLX workers (`sft` / `dpo` / `grpo` / `rpt` / …). Mini layout: product workspace (e.g. `~/finetune`, plugin on `PYTHONPATH`) + editable Astra packages at `~/astra-pkg` (`pip install -e`, train via `-m astrarl.cli` / `astratune.cli` / `astrapretrain.cli`) + `~/finetune-env` — not a full Orchestrator HUD/DB checkout.
- **Platform split (Epoch 9–13)**: gym-coupled RL → **AstraGym × AstraRL**; offline LM (SFT/DPO/distill/RFT/STAR/RLCD) → **AstraTune**; continued pre-training → **AstraPreTrain** (`mlx_cpt` offline CE, `mlx_rpt` online prefix GRPO); fuel/truth → **AstraData** + **AstraEval** (complete flywheel). Products plug in via `astra_plugin` (mission-create `use_case` / goal marker / Lead Agent; `ASTRA_USE_CASE` env is bare-CLI fallback only). Product recipe YAML is discovered via `ASTRA_PRODUCT_RECIPES`, not baked into Astra `recipes/`. Shared `lora_io` lives in AstraTune and is used by AstraRL and AstraPreTrain.
- **Facade dispatch**: canned `astratune.make` / `astrarl.make` / `astrapretrain.make(..., use_execv=True)` wrappers bake `finetune_dir` / `python_bin` / `astra_pkg_root` / `use_case` and replace the process image with `python -m astrarl.cli` / `astratune.cli` / `astrapretrain.cli`. RPT with an empty use-case uses the platform parser.
- **Zero-Orphan Process Execution**: `os.execv` keeps SSHSandbox PID tracking on the real trainer.
- **Dynamic Validation Batch-Clamping**: Automatically adjusts validation batch sizes so `effective_batch_size <= min(train_size, val_size)`, preventing MLX batch underflow exceptions on small datasets.
- **Live SSH Telemetry Tailing & Hard Preflight**: Real-time parsing of remote training logs over SSH, streaming `loss`, `pass_rate`, `reward_rate`, `brier`, `ece`, `nll`, and continuous `mean_reward` curves directly to the dashboard HUD. Reachable-host preflight failures on missing remote platform packages abort launch cleanly (`preflight_failed`) before burning sandbox retries, with `./scripts/sync_mini_pkg.sh` provided to sync `~/astra-pkg` and (when `ENSEMBLE_FINETUNE_SRC` is set) Ensemble facade scripts into `~/finetune`.
- **Batched MLX Rollouts**: `MLXRolloutBackend` prefills the shared prompt KV cache once (`make_prompt_cache`) and decodes all `K` group completions in one Metal pass via `mlx_lm.generate.batch_generate` (with automatic fallback to serial generation).

### 4.20. SFT-to-DPO Multi-Stage Pipeline Chaining & LoRA Auto-Detection
- Multi-stage post-training pipeline connecting SFT syntax learning directly to DPO preference alignment across discrete mission stages.
- **LoRA Auto-Detection**: Standalone trainers dynamically detect LoRA rank, scale, dropout, and layer count from `adapter_config.json` inside warm-start adapter checkpoints.
- **Accelerated Preference Optimization**: Support for `--load-pairs` to bypass redundant on-policy pair generation and directly optimize against verified contrastive datasets.
- **NLP / routing / RLCD Model Registry arenas**: metric leaderboards from registered `pass_rate` / `eval_loss` / `reward_rate` / `brier` (`routing_bare` / `nlp_loss` / `rpt_prefix` / `decision_calib`, with automatic champion crowning per domain), not live pairwise generation. Lower Brier ranks higher.

### 4.21. Pure Routing Post-Training & Recipe Hyperparameter Enforcement
- **Pure Routing Demonstrations**: Specialized dataset architecture (`data_routing`) standardizing on compact `conductor_min.md` prompt headers (~175 tokens) and verified routing schema plans, preventing prompt overflow and token truncation.
- **Strict Recipe Locking**: Hardened mission seeding, planning bypass, code generation, and hyperparameter resolution that stamp YAML `hyperparameters` + `learner_id`/`gym_id` at create time, skip Lead Agent HP invention on iteration 0 for recipe-dispatched single-stage finetunes, and lock hardware-/safety-critical settings (`no_auto_cases`, `kl_beta`, `ppo_epochs`, batch size, layer count, dataset path) to recipe specifications.
- **Lower-is-Better Metric Visualizations**: Comprehensive telemetry and dashboard support for loss minimization goals, displaying accurate remaining metric gaps and progress percentages toward convergence.

### 4.22. Completed Missions Archive & Row-Based Operational Board
- **Dedicated Completed Missions Archive (`/completed`)**: A dedicated historical repository modeled after the Recipe Library, featuring domain category filtering, full-text search, sortable metrics, and verifiable requirement manifests (`score >= target: PASSED`, `clean sandbox exit: PASSED`, `checkpoint saved: PASSED`).
- **Operational Board Row Layout**: The Command Center separates historical completed runs from active workflows, presenting operational tasks in full-width horizontal status rows (`Running / Active`, `Stalled / Paused`, `Failed`) with responsive mission cards, keeping operator focus strictly on in-flight and attention-needed tasks.

### 4.23. Continued pre-training (CPT and RPT)
- Task **Continued pre-training**, package **AstraPreTrain**. Workers: `cpt` / `mlx_cpt` and `rpt` / `mlx_rpt`.
- Fuel is raw `{"text"}` JSONL. Documents are tokenized with `add_special_tokens=False` and sliced strictly at token boundaries, with optional proxy top-$K$ Shannon entropy filtering (`entropy_filter.py`) to focus rollouts on high-uncertainty tokens. For each prefix, the trainer samples a group of `<think>...</think>` + `<prediction>...</prediction>` traces (preserving BPE leading spaces). Reward is 1 only when the predicted continuation is an exact byte-level token-boundary prefix of the ground-truth text; otherwise 0. Updates use within-group GRPO (`collect_group` with `baseline_mode="group_mean"` + `grpo_loss_single` + DAPO clip-higher), per-completion `nn.value_and_grad` accumulation, gradient clipping, and regression-safe `best/` checkpointing seeded from step-0 baseline eval. Flat groups are skipped.
- Goal metric is held-out **reward rate**, read from `Reward rate: p% (n/total)`, and scored in LM tournaments under `suite_id="rpt_prefix"`. Routing `bare_eval` and SFT `eval_loss` are not this worker's gate.
- Platform recipes: `recipes/rpt_smoke_v1.yaml` (two generations, 32-token completions, `path_verify: true` — completes on artifacts + `experiment_manifest`, not the decorative `reward_rate` 0.01 bar; packaged `astrapretrain/data/rpt_smoke.jsonl`) and `recipes/rpt_reasoning_v1.yaml` (entropy-filtered continued RPT on `DeepSeek-R1-Distill-Qwen-1.5B-4bit`, fueled by AstraData `rpt_gsm8k@1`, $G=4$, `max_tokens=256`, DAPO clip-higher `[0.2, 0.28]`). Corpus path resolution is strict (missing custom paths raise `FileNotFoundError` instead of silently falling back to smoke fixtures).
- CPT (`cpt` / `mlx_cpt`) is the offline sibling: full-sequence cross-entropy on the same `{"text"}` corpus shape with optional sequence chunking/packing (`--pack-sequences`) and lowest-`Val loss` checkpoint selection for `best/`. Mission complete requires held-out `eval_loss` and `robustness_context` that does not drop vs the run baseline. Platform recipes: `recipes/cpt_smoke_v1.yaml` and `recipes/cpt_wikitext_v1.yaml` (`cpt_wikitext@1`). Chat prompt/completion fitting stays on SFT.

## 5. User Experience & Autonomy Model


### 5.1. The "Goal-First" Interface
The user provides a high-level goal and a success threshold.
- **Example**: `{"task": "SFT", "base_model": "Llama-3.1-8B", "dataset": "customer_logs.jsonl", "target_metric": {"eval_loss": 0.05, "robustness_pass_rate": 0.0}}`
- **Example**: `{"task": "RL", "env": "Snake-v0", "target_metric": {"mean_reward": 150}}`

### 5.2. Fully Autonomous Execution
Once the goal is set, ASTRA enters a recursive loop:
1. **Plan**: LLM designs the training trajectory.
2. **Implement**: Generates scripts and configs.
3. **Execute**: Runs in sandbox.
4. **Evaluate**: Compares current metrics against the `target_metric`.
5. **Iterate**: If the goal isn't met, ASTRA self-corrects and repeats from Step 1.

### 5.3. Security & Approval Gates
To balance autonomy with safety, ASTRA implements a **Graduated Autonomy** model with one live gate today — **execute code** — across three autonomy modes (resource and deploy approval gates exist in the schema but are not enforced in the loop; see [DESIGN.md §4](DESIGN.md#4-security-and-autonomy)):
- **Guided**: Always requires a human decision (UI approve or explicit auto-approve click) before running generated scripts.
- **Supervised** (default): Static checks auto-approve localhost telemetry and block obvious danger; ambiguous scripts go to an LLM safety classifier, then escalate to a human if needed.
- **Full Autonomy**: No execute-code gate; scripts run automatically.

---

## 6. Epoch 11 — Complete flywheel (AstraData + AstraEval)

Shipped. Fuel → train → truth → FailSlice → fuel is closed in-platform; see [DESIGN.md § 2.4](DESIGN.md).

| Package | Contract | First vertical |
|---|---|---|
| `astradata/` | `dataset_id@rev` registry, hash freeze, FailSlice bank, pretrain + bounded Nemotron materializers, traj schema & live G-RFT harvest | `hstu_ml1m@1`, `spy_daily@1`, `rpt_gsm8k@1`, `cpt_wikitext@1`, `nemotron_*@1`, `pretrain_local`, `trajectories.py` / `grft.py` / `nemotron.py` |
| `astraeval/` | `suite.run(ckpt) → primary + case_ids`, ceilings, tournament seeds | `hstu_hr10@1`, `spy_return_mae@1`, `routing_bare@1`, Gym `GymSuite`, `cpt_perplexity@1`, `rpt_prefix@1`, `decision_calib@1`, `robustness_context@1` |

**Orchestrator wiring.** Missions stamp `dataset_*` / `suite_*` from recipes. Create rejects over-suite-ceiling targets. Post-train: HSTU, LSTM, routing, and stamped **Gym** recipes (`snake`, `tetris`, `game2048`, `rubiks_cube`, MinAtar / Pac-Man / `agent_gym`) use authoritative AstraEval suites; FailSlice lands in AstraData; Ensemble follow-ons inject `focus_cases` from the latest slice (same `suite_id@rev`). Gym suite eval uses seeds `1000 + ep`; **Gym** tournament seeds = `astraeval.tournament_seed` (`2000 + ep`) and stamp the env suite_id (not `rl_tournament`); champions record `suite_id` + `suite_rev`. **Metric-ranked** arenas stamp `suite_id` `routing_bare` / `nlp_loss` / `rpt_prefix` / `hstu_hr10` / `spy_return_mae` / `decision_calib` from registry-metric ranking (not live suite re-runs).

**Out of scope (kept).** Datasets as YAML blobs; Eval that trains; product `*_train.py` as platform entrypoint; relocating distill/rft/star CE ownership.

**Proof.** Hermetic registry / suite / FailSlice + flywheel E2E tests; live HSTU suite-gated mission (e.g. `a75a2ee0`, HR@10).

## 7. Epoch 13 — AstraPreTrain (CPT and RPT)

Shipped workers: **CPT** (`task_type: cpt`, `learner_id: mlx_cpt`) and **RPT** (`task_type: rpt`, `learner_id: mlx_rpt`). See §4.23 and [DESIGN.md §2.6](DESIGN.md).

| Piece | Contract |
|---|---|
| `astrapretrain/` | `python -m astrapretrain.cli` with command `cpt` or `rpt`; `make("mlx_cpt")` or `make("mlx_rpt")` with `use_execv=True` |
| CPT update | `mlx_lm.lora` on `{"text"}` with `mask_prompt` false, optional `--pack-sequences`, and lowest-`Val loss` `best/` selection |
| CPT goal | Held-out `eval_loss` from `Iter N: Val loss`, plus `robustness_context` that does not drop vs the run baseline (`suite_id="cpt_perplexity"` on `cpt_wikitext_v1`). Recipes: `recipes/cpt_smoke_v1.yaml`, `recipes/cpt_wikitext_v1.yaml`, `recipes/nemotron_cpt_code_v1.yaml` |
| RPT update | Token-boundary prefix slicing + optional top-$K$ entropy filtering (`entropy_filter.py`); `collect_group` (`baseline_mode="group_mean"`) + per-completion `nn.value_and_grad(model, grpo_loss_single)` + DAPO clip-higher + grad clipping; exact byte token-boundary reward; flat groups skipped; regression-safe `best/`; thinking-length collapse telemetry |
| RPT goal | Held-out `reward_rate` from `Reward rate: p% (n/total)` (`suite_id="rpt_prefix"`). Recipes: `recipes/rpt_smoke_v1.yaml`, `recipes/rpt_reasoning_v1.yaml`, `recipes/nemotron_rpt_math_v1.yaml` |

Chat prompt/completion fitting stays on SFT. Routing GRPO stays `mlx_grpo_routing`.

## 8. Calibrated decisions (RLCD)

RLCD (`rlcd` / AstraTune `mlx_rlcd`) trains a distribution over declared option strings after `Answer:`. `best/` is the lowest frozen-test Brier checkpoint. Splits are frozen by `source` + `primitive` (seed `20261215`); cal is unused until temperature fit. After training, temperature is fit by NLL on cal, and mission complete requires post-temperature test `brier`, `ece`, and `nll`. Readout `pass_rate` is diagnostic. Stress slices are eval-only diagnostics. Product `:8082` swap stays Choice A/B + hermetic 190/190. See [DESIGN.md](DESIGN.md) decision foundation.
