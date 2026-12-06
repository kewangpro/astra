# ASTRA

**A**utonomous **S**trategic **Tr**aining **A**gent

ASTRA is an AI agent system that orchestrates end-to-end ML/RL training autonomously. You set the goal; ASTRA plans, implements, sandboxes, trains, evaluates, and iterates until the target metric is reached.

## Feature Highlights

- **End-to-End Autonomous Loop** — Plan → Critique → Implement → Sandbox → Train → Evaluate → Refine. Integrates GAN-style plan critique, automatic error recovery, and convergence guards that prevent runaway compute.
- **Complete flywheel** — **Gym-coupled** RL is **AstraGym** × **AstraRL** (SB3 + MLX GRPO/OPD). **Offline LM** post-training is **AstraTune**. **Continued pre-training** is **AstraPreTrain** (CPT / `mlx_cpt`, RPT / `mlx_rpt`). **AstraData** (`dataset_id@rev`) and **AstraEval** (`suite_id@rev` + FailSlice) close fuel → train → truth → fuel. Products plug in via [`astra_plugin`](astra_plugin/). Packages: [`astragym/`](astragym/), [`astrarl/`](astrarl/), [`astratune/`](astratune/), [`astrapretrain/`](astrapretrain/), [`astradata/`](astradata/), [`astraeval/`](astraeval/). See [DESIGN.md § 2.4](docs/DESIGN.md).
- **Adaptive Escalating Pivots** — Stalled missions systematically escalate across hyperparameter tuning, network architecture mutations, algorithm switches, and environment reward shaping, with progress persisted across restarts. Goals that name a trainer stay on it; unnamed "RL agent" goals seed the env recipe algorithm and, once plateaued, switch to a *different* trainer (`SB3 PPO` → `PPO` is not a switch).
- **Model Registry & Tournament Arena** — Gym policies: head-to-head on identical deterministic seeds (`2000 + ep`), each in its own `train_config` env (same table as `/models/{id}` play), with score distributions and tie-split win rates. LoRA / routing / NLP: rank by registered suite metrics (`pass_rate` / `eval_loss`) with Mini `adapters/` paths as first-class candidates (one suite score per adapter). Crowning a champion is exclusive per domain.
- **Recipe Library & Lineage Evolution** — Reusable YAML training blueprints with genetic mutation tracking (Lineage DAG), "Golden" recipe distillation from successful runs, and unified mission creation & dispatch with automatic canonical goal formatting (`Train a <env_id> <algo> agent to achieve <target_value> <metric_name>`).
- **Dedicated Completed Missions Archive & Proof Verification** — Dedicated historical repository (`/completed`) with multi-domain category tabs, instant search, sortable metrics, and verifiable requirement manifests (`score >= target: PASSED`, `clean sandbox exit: PASSED`).
- **Live Mission HUD & Model Play** — Missions stay on training (telemetry, memory gauges, pivots). Play / inference is `/models/{id}`: Gym canvas players stream Q-values / action probs / entropy; routing and other LoRA cards open a Mini-backed prompt playground instead of an empty canvas.
- **High-Throughput Custom Envs** — Pure Python/NumPy environments (>50k steps/sec) for Snake, Tetris, 2048 (with 1-step lookahead evaluation), Rubik's Cube (`RubiksCube-v0`, Discrete(12) face turns), the MinAtar arcade suite (Breakout, Space Invaders, Asteroids, Asterix, Freeway, Seaquest), Grid Pac-Man, and MultiTurnAgentGym.
- **Multi-Paradigm Post-Training & Hybrid Compute** — Environment RL (PPO, DQN, A2C, SAC, TD3), reinforcement fine-tuning (GRPO, DPO), Agentic RL (Agent GRPO / multi-turn tool trajectories), supervised fine-tuning (SFT, distillation, rejection sampling, STaR), continued pre-training (RPT), on-policy distillation (OPD), calibrated decisions (RLCD), prompt edits, classical ML, retrieval, and generative recommendation (HSTU), across local Apple Silicon (Metal/MLX), local CUDA, and remote SSH compute nodes with real-time cluster memory visibility.


### Screenshots

| Command Center | Mission HUD |
|---|---|
| ![Command Center — operational board with priority status rows, active execution tracking, and cluster health](docs/screenshots/command_center.png) | ![Mission HUD — metric chart, log stream, pivot timeline](docs/screenshots/mission_hud.png) |

| Metric History (current vs. prior run) | Auto-Approve & Approval Panel |
|---|---|
| ![Metric History chart showing bright current run over muted prior runs](docs/screenshots/metric_history.png) | ![Approval panel with Auto-Approve button and safety verdict card](docs/screenshots/approval_panel.png) |

| Snake-v0 Live Viewer | Tetris-v0 Live Viewer |
|---|---|
| ![Snake-v0 agent playing live on the model page — grid canvas with head, body, and food rendered in real time](docs/screenshots/snake_viewer.png) | ![Tetris-v0 agent playing live on the model page — board canvas with piece colors and line-clear highlights](docs/screenshots/tetris_viewer.png) |

| Game2048-v0 Live Viewer | MinAtar-Breakout-v0 Live Viewer |
|---|---|
| ![Game2048-v0 agent playing live on the model page — 4x4 tile canvas with score and max tile tracking](docs/screenshots/game2048_viewer.png) | ![MinAtar Breakout on the model page — 10x10 arcade canvas; the same player also covers Space Invaders, Asteroids, Asterix, Freeway, Seaquest, and Grid Pac-Man](docs/screenshots/minatar_viewer.png) |

| Model Registry & Tournament Leaderboard | Recipe Library & Lineage Visualizer |
|---|---|
| ![Model Registry & Tournament Arena — Gym fixed-seed and LoRA metric arenas with champion podium](docs/screenshots/model_registry.png) | ![Recipe Library & Lineage — canonical recipe gallery and evolutionary lineage DAG](docs/screenshots/recipe_library.png) |



## Documentation

| Doc | Purpose |
|---|---|
| [PRD.md](docs/PRD.md) | Product requirements & feature definitions |
| [DESIGN.md](docs/DESIGN.md) | Technical architecture & component design |
| [IMPLEMENT.md](docs/IMPLEMENT.md) | Phase-by-phase implementation roadmap |
| [UX_SPEC.md](docs/UX_SPEC.md) | Dashboard UX specification |
| Product VENDOR / finetune ops docs | Remote Mini workspace + pip-only Astra packages (per product repo) |

## Task and algorithm

A task is the objective. An algorithm is the update rule. `task_type` is the sandbox / preflight worker key.

### Complete flywheel

| Layer | Package | Id | Owns |
|---|---|---|---|
| **AstraGym** | [`astragym/`](astragym/) | `gym_id` | Worlds: `reset` / `step`, rewards, eval |
| **AstraRL** | [`astrarl/`](astrarl/) | `learner_id` | Gym-coupled learners + platform GRPO runtime (rollout / DAPO / loss) |
| **AstraTune** | [`astratune/`](astratune/) | `learner_id` | Offline LM (SFT/DPO/…); shared `lora_io` (+ AstraRL MLX and AstraPreTrain); preference/decision math |
| **AstraPreTrain** | [`astrapretrain/`](astrapretrain/) | `learner_id` | Continued pre-training. `mlx_cpt` (full-sequence CE, goal `eval_loss`) and `mlx_rpt` (prefix GRPO, goal `reward_rate`). |
| **AstraData** | [`astradata/`](astradata/) | `dataset_id@rev` | Versioned fuel, FailSlice bank, HSTU builders |
| **AstraEval** | [`astraeval/`](astraeval/) | `suite_id@rev` | Authoritative suites, ceilings, FailSlice emit, tournament seeds |
| **astra_plugin** | [`astra_plugin/`](astra_plugin/) | `--use-case` | Product `UseCasePlugin` contract + loader |
| **Orchestrator** | Astra loop | `task_type` | Missions, pivots, recipes, sandbox, HUD; stamps Data/Eval axes |

| Gym-coupled worker | Typical `gym_id` | Typical `learner_id` |
|---|---|---|
| Environment RL (`rl`) | `gymnasium:<env_id>`, `agent_gym_vector` | `sb3_ppo` / `sb3_dqn` / … |
| Routing GRPO (`grpo`) | `routing_prompt` | `mlx_grpo_routing` |
| Agent GRPO (`agrpo`) | `agent_gym_text`, `e2e_stubs` | `mlx_grpo_traj` |
| OPD (`opd`) | `routing_prompt` | `mlx_opd` |

Recipes may set `gym_id` / `learner_id` explicitly; otherwise they are inferred. **AstraRL:** gym-coupled learners. **AstraTune:** `dpo`, `sft`, `distill`, `rft`, `star`, `rlcd`. **AstraPreTrain:** `cpt` (`mlx_cpt`), `rpt` (`mlx_rpt`). **Neither:** `prompt`, `embed`, `rerank`, `hstu`, `ml`. Overview: [DESIGN.md § 2.4–2.6](docs/DESIGN.md). Maps / facades / packs: [IMPLEMENT.md](docs/IMPLEMENT.md#platform-and-product-contracts).

| Task | Algorithms |
|---|---|
| Environment RL | PPO, DQN, A2C, SAC, TD3 (`rl`) — AstraGym × AstraRL SB3 (DQN/SAC/TD3 replay still In) |
| Reinforcement fine-tuning | GRPO (`grpo` → AstraRL `mlx_grpo_routing`), DPO (`dpo` → AstraTune `mlx_dpo`) |

| Agentic RL | Agent GRPO (`agrpo`, **online** → AstraRL `mlx_grpo_traj`) |
| Supervised fine-tuning | SFT (`sft`, `mlx_lora`), distillation (`distill`), rejection sampling (`rft`), STaR (`star`) |
| Continued pre-training | CPT (`cpt` → AstraPreTrain `mlx_cpt`, held-out `eval_loss`), RPT (`rpt` → AstraPreTrain `mlx_rpt`, held-out reward rate) |
| On-policy distillation | OPD (`opd`) — AstraGym `routing_prompt` × AstraRL `mlx_opd` |
| Calibrated decision | RLCD (`rlcd`) — routing-only or foundation → specialize → focus via product recipes + `decision_prompt` |
| Prompt edit | rule append (`prompt`) |
| Classical ML | random forest (`ml`) |
| Retrieval | embedding (`embed`), reranker (`rerank`) |
| Generative recommendation | HSTU (`hstu`) |

## Quick Start

```bash
# 1. Create and activate the virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Download local MLX models (required for first run)
huggingface-cli download mlx-community/Meta-Llama-3.1-8B-Instruct-4bit
huggingface-cli download mlx-community/Qwen2.5-Coder-7B-Instruct-4bit

# 4. Configure environment
cp .env.example .env   # edit as needed

# 5. Apply database migrations
alembic upgrade head

# 6. Run
make run   # backend + frontend → http://localhost:8200 / http://localhost:3200
```

## Project Structure

```
astra/
├── astragym/            # AstraGym — gym-coupled worlds (gym_id): Gymnasium, AgentGym, e2e, routing
├── astrarl/             # AstraRL — gym-coupled learners + GRPO runtime
├── astratune/           # AstraTune — offline LM + shared LoRA I/O
├── astrapretrain/       # AstraPreTrain — CPT (mlx_cpt) and RPT (mlx_rpt)
├── astradata/           # AstraData — dataset_id@rev registry + FailSlice bank
├── astraeval/           # AstraEval — suite_id@rev suites, ceilings, tournament seeds
├── astra_plugin/        # UseCasePlugin contract + loader
├── pyproject.toml       # installable platform pkgs (pip install -e .)
├── scripts/             # emergency_mirror_astra_packages.sh (mirrors only)
├── backend/
│   ├── agent/          # LeadAgent, CriticAgent, CodeGenerator, ErrorAnalyzer, CodeSafetyClassifier, ModelManager, KVCache, inference providers
│   ├── analysis/       # SpatialAnalyzer (Grad-CAM), PolicyAuditor
│   ├── evaluator/      # SpecialistEvaluator, BenchmarkSuite, StressTester, ManifestEvaluator
│   ├── loop/           # LoopStateMachine, PivotEngine (Orchestrator)
│   ├── models/         # ORM models: Mission, Experiment, ModelRecord, RecipeRecord, ApprovalGate, Manifest
│   ├── routers/        # API route handlers
│   ├── sandbox/        # SubprocessSandbox, ContainerSandbox, SSHSandbox, SandboxManager
│   ├── schemas/        # Pydantic request/response models
│   ├── services/       # Crystallizer, RecipeLibrary, recipe_paths, Evolution, VectorMemory, MissionState, Preflight, StateRecovery
│   └── trainers/       # RLTrainer, SFTTrainer, MLTrainer
├── frontend/           # Next.js 15 mission control dashboard (port 3200)
├── tests/
│   ├── unit/           # unit tests across all core modules (incl. test_astragym_astrarl)
│   └── integration/    # integration tests for the loop state machine and stress test suites
├── alembic/            # Database migrations
├── envs/               # Custom Gymnasium environments (Snake, Tetris, 2048, Rubik's Cube, MinAtar suite, Grid Pac-Man, AgentGym)
├── recipes/            # Platform YAML only (Snake/Tetris/MinAtar/…/hstu/mlx_lora). Product packs via ASTRA_PRODUCT_RECIPES
├── data/               # Runtime data: DB, weights, checkpoints, logs (gitignored)
├── docs/               # Architecture & design documents
├── .env.example
└── requirements.txt
```

Product fine-tune recipes (e.g. Ensemble `ensemble_*.yaml`) live in the product repo
(`ensemble/astra_recipes/`). Point the Orchestrator at them with
`ASTRA_PRODUCT_RECIPES=ensemble:/path/to/ensemble/astra_recipes` — see [DESIGN.md §2.5](docs/DESIGN.md) / [IMPLEMENT packs](docs/IMPLEMENT.md#platform-and-product-contracts).
The Recipes page (`/recipes`) filters by **Astra built-in** vs each configured product
(from `GET /recipes/packs`, not a hardcoded list) and shows recipe counts per source.


## API Overview

Full endpoint reference is in [DESIGN.md § 5.4](docs/DESIGN.md). Interactive docs available at `http://localhost:8200/docs` once the backend is running.

## Make Commands

```bash
make run    # start backend (port 8200, auto-restarted if it crashes) + frontend (port 3200)
make stop   # stop both
make ports  # show port status for all services
```

## Strategic Development Milestones

ASTRA's architecture and capabilities are structured into thirteen thematic epochs (~10–18 phases each; Epochs 7 and 9–13 are shorter architecture milestones). Phase numbers stay chronological; epoch membership is thematic — see [IMPLEMENT.md](docs/IMPLEMENT.md).

| Epoch | Scope & Strategic Capabilities | Key Components | Status |
|---|---|---|---|
| **Epoch 1: Autonomous Execution Engine** (1–16, 132) | Plan-critique-implement-train-eval loop, GAN critique, self-healing codegen, escalating pivots, vector memory. | `LoopStateMachine`, `LeadAgent`, `CriticAgent`, `CodeGenerator`, `PivotEngine`, `MLXWorkerProvider` | ✅ Complete |
| **Epoch 2: RL & Lookahead** (17–24, 31–32) | Snake/Tetris Gym envs, lookahead DQN/PPO/A2C, flood-fill features, curriculum. | `SnakeEnv`, `TetrisEnv`, lookahead trainers | ✅ Complete |
| **Epoch 3: Post-Training Foundation** (25–41) | SSH Mini sandboxes, DPO/GRPO, Nodes HUD, checkpoint chaining, convergence/ceiling guards. | `SSHSandbox`, DPO/GRPO trainers, Nodes panel | ✅ Complete |
| **Epoch 4: Distill / RFT / Prompt & Mission Product** (42–50, 67–73, 75–77, 82) | Distill, RFT, prompt workers; Kanban/completed archive; eval & loop harden. | distill/rft/prompt recipes, Command Center | ✅ Complete |
| **Epoch 5: Arcade Suite & Live Play** (51–54, 65, 74, 79, 81, 83–85, 131) | MinAtar suite, Grid Pac-Man, 2048, Rubik's Cube; play on `/models/{id}`; policy auditor. | MinAtar envs, `RubiksCubeEnv`, `MinAtarPlayer`, `RubiksPlayer`, `PolicyAuditor` | ✅ Complete |
| **Epoch 6: Registry, Multi-Stage FT & STaR** (55–63, 66, 78, 80, 86) | Model registry & tournaments; SFT→DPO→GRPO conductor; STaR; recipe lineage. | `ModelRegistry`, conductor pipeline, `star_train.py` | ✅ Complete |
| **Epoch 7: AgentGym & Agentic RL** (64, 98–100) | MultiTurnAgentGym PPO env; AgentGym harden; Agent GRPO (`agrpo`) + e2e stubs. | `AgentToolGym`, `agent_grpo_train.py`, `agrpo` | ✅ Complete |
| **Epoch 8: OPD, Focused RFT & Calibrated Decisions** (87–97) | OPD; focused RFT lineage; RLCD; decision foundation → product `c7b78`. | `opd_train.py`, `rlcd_train.py`, decision recipes | ✅ Complete |
| **Epoch 9: AstraGym + AstraRL** (101–113) | Gym×RL split; MLX facade + DAPO-lite; GRPO runtime extracted into AstraRL; products as reward-plugin use cases. | `astragym/`, `astrarl/`, `MLXLearnerFacade` | ✅ Complete |
| **Epoch 10: AstraTune** (114–122, 124–125) | Offline LM platform sibling; shared LoRA I/O; canned facades; pip-only Mini; `astra_plugin`; product-neutral recipe packs; GRPO smoke + HUD dual-metric accuracy; flywheel event-stream narrative. | `astratune/`, `astra_plugin/`, `recipe_paths` | ✅ Complete |
| **Epoch 11: Complete flywheel** (123) | AstraData + AstraEval; suite gate + FailSlice → focus_cases; tournament seeds owned by Eval. | `astradata/`, `astraeval/` | ✅ Complete |
| **Epoch 12: LoRA Champion UX** (129) | Mini prompt infer on `/models/{id}`; LM tournament arenas (`routing` / `nlp`); operator logging. | `lora_infer.py`, `LoraInferPanel` | ✅ Complete |
| **Epoch 13: AstraPreTrain** (130) | Continued pre-training. CPT (`mlx_cpt`, `eval_loss`) and RPT (`mlx_rpt`, reward rate). Smokes `cpt_smoke_v1` and `rpt_smoke_v1`. | `astrapretrain/` | ✅ Complete |

> Full phase-by-phase implementation logs and technical changelogs are maintained in [IMPLEMENT.md](docs/IMPLEMENT.md).




## Hardware Target

Optimized for **Apple Silicon M4, 24 GB unified memory**.

Training sandboxes run locally by default (subprocess using the project `.venv`). To offload fine-tune / MLX missions to the Mini over SSH (`sft`, `dpo`, `grpo`, `agrpo`, `distill`, `opd`, `rft`, `rlcd`, `star`), set in `.env`:

- `ASTRA_SANDBOX_HOST=mac-mini.local`
- `ASTRA_SANDBOX_PYTHON=/Users/kewang/finetune-env/bin/python` (required so facades can `import astrarl` / `astratune`)
- `ASTRA_PKG_ROOT=/Users/kewang/astra-pkg` (editable Astra tree on Mini; recipe `astra_pkg_root` overrides)

Recipes also set `finetune_dir` / `python_bin` / `astra_pkg_root` — see [DESIGN.md § 2.6 Remote fine-tune](docs/DESIGN.md).

| Machine | Role | Models / Load |
|---|---|---|
| MacBook M4 24 GB | MLX inference (Lead + Critic agents) + orchestration + local sandbox | Llama-3.1-8B-4bit (~4.5 GB) + Qwen2.5-Coder-7B-4bit (~4 GB) ≈ 8.5 GB |
| mac-mini M4 24 GB (optional) | Remote training via SSH — `~/finetune` + `~/astra-pkg` + `~/finetune-env` | Full 24 GB for training (Gemma-3-12B-it-4bit, etc.) |

GPU training runs as a restricted host subprocess (Metal is not accessible inside Docker on Apple Silicon). Docker is used for cloud/CUDA targets only.
