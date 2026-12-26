# ASTRA

**A**utonomous **S**trategic **Tr**aining **A**gent

ASTRA is an AI agent system that orchestrates end-to-end ML/RL training autonomously. You set the goal; ASTRA plans, implements, sandboxes, trains, evaluates, and iterates until the target metric is reached.

## Feature Highlights

- **End-to-End Autonomous Loop** — Plan → Critique → Implement → Sandbox → Train → Evaluate → Refine. Integrates GAN-style plan critique, automatic error recovery, and convergence guards that prevent runaway compute.
- **Complete flywheel** — **Gym-coupled** RL is **AstraGym** × **AstraRL** (SB3 + MLX GRPO/OPD). **Offline LM** post-training is **AstraTune**. **Continued pre-training** is **AstraPreTrain** (CPT / `mlx_cpt`, RPT / `mlx_rpt`). **AstraData** (`dataset_id@rev`) and **AstraEval** (`suite_id@rev` + FailSlice) close fuel → train → truth → fuel. Products plug in via [`astra_plugin`](astra_plugin/). Packages: [`astragym/`](astragym/), [`astrarl/`](astrarl/), [`astratune/`](astratune/), [`astrapretrain/`](astrapretrain/), [`astradata/`](astradata/), [`astraeval/`](astraeval/). See [DESIGN.md § 2.4](docs/DESIGN.md).
- **Adaptive Escalating Pivots** — Stalled missions systematically escalate across hyperparameter tuning, network architecture mutations, algorithm switches, and environment reward shaping, with progress persisted across restarts. Goals that name a trainer stay on it; unnamed "RL agent" goals seed the env recipe algorithm and, once plateaued, switch to a *different* trainer (`SB3 PPO` → `PPO` is not a switch).
- **Model Registry & Tournament Arena** — Gym policies: head-to-head on identical deterministic seeds (`2000 + ep`), each in its own `train_config` env (same table as `/models/{id}` play), with score distributions and tie-split win rates; arenas stamp the env's AstraEval suite_id (`snake`, `rubiks_cube`, …). Rubik's Cube is the exception: every model (DQN, PPO, value net) plays the same 10-move scrambles and scores solved or not, because shaped reward and per-model scramble depth made the ranking unfair. Search-based checkpoints (Rubik's value net) play by beam search. Mission gates for stamped Gym recipes use `GymSuite` (suite eval seeds `1000 + ep`). LoRA / routing / NLP / RLCD / HSTU / LSTM: rank by registered suite metrics (`pass_rate` / `eval_loss` / `reward_rate` / `brier` / `hr_at_10` / `mae` → `routing_bare` / `nlp_loss` / `rpt_prefix` / `decision_calib` / `hstu_hr10` / `spy_return_mae`) with Mini `adapters/` paths as first-class candidates (one suite score per adapter). Lower Brier and lower MAE rank higher. Crowning a champion is exclusive per domain.
- **Recipe Library & Lineage Evolution** — Reusable YAML training blueprints with genetic mutation tracking (Lineage DAG), "Golden" recipe distillation from successful runs, and unified mission creation & dispatch with automatic canonical goal formatting (`Train a <env_id> <algo> agent to achieve <target_value> <metric_name>`).
- **Dedicated Completed Missions Archive & Proof Verification** — Dedicated historical repository (`/completed`) with multi-domain category tabs, instant search, sortable metrics, and verifiable requirement manifests (`score >= target: PASSED`, `clean sandbox exit: PASSED`).
- **Live Mission HUD & Model Play** — Missions stay on training (telemetry, memory gauges, pivots). `/models/{id}` is play, inference, or inspect: Gym canvas players stream Q-values / action probs / entropy; routing and other LoRA cards open a Mini-backed prompt playground; HSTU, LSTM, retrieval, ML, and prompt-edit checkpoints open an inspect panel with held-out metrics.
- **High-Throughput Custom Envs** — Pure Python/NumPy environments (>50k steps/sec) for Snake, Tetris, 2048 (with 1-step lookahead evaluation), Rubik's Cube (`RubiksCube-v0`, Discrete(12) face turns; trained by curriculum PPO / DQN, or by a learned value net with beam search, which is the only approach that solved reliably in our runs), the MinAtar arcade suite (Breakout, Space Invaders, Asteroids, Asterix, Freeway, Seaquest), Grid Pac-Man, and MultiTurnAgentGym.
- **Multi-Paradigm Post-Training & Hybrid Compute** — Environment RL (PPO, DQN, A2C, SAC, TD3), reinforcement fine-tuning (GRPO, DPO), Agentic RL (Agent GRPO / multi-turn tool trajectories), supervised fine-tuning (SFT, distillation, rejection sampling, STaR), continued pre-training (CPT, entropy-filtered RPT), on-policy distillation (OPD), calibrated decisions (RLCD), prompt edits, classical ML, retrieval, generative recommendation (HSTU), and time-series forecasting (LSTM), across local Apple Silicon (Metal/MLX), local CUDA, and remote SSH compute nodes with real-time cluster memory visibility.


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

| RubiksCube-v0 Live Viewer | MinAtar-Breakout-v0 Live Viewer |
|---|---|
| ![RubiksCube-v0 agent playing live on the model page — CSS 3D cube with layer-turn animation beside a flat six-face net](docs/screenshots/rubiks_viewer.png) | ![MinAtar Breakout on the model page — 10x10 arcade canvas; the same player also covers Space Invaders, Asteroids, Asterix, Freeway, Seaquest, and Grid Pac-Man](docs/screenshots/minatar_viewer.png) |

| Model Registry & Tournament Leaderboard | Recipe Library & Lineage Visualizer |
|---|---|
| ![Model Registry & Tournament Arena — Gym fixed-seed and LoRA metric arenas with champion podium](docs/screenshots/model_registry.png) | ![Recipe Library & Lineage — canonical recipe gallery and evolutionary lineage DAG](docs/screenshots/recipe_library.png) |



## Documentation

| Doc | Purpose |
|---|---|
| [PRD.md](docs/PRD.md) | Product requirements & feature definitions |
| [DESIGN.md](docs/DESIGN.md) | Technical architecture & component design |
| [RECIPES.md](docs/RECIPES.md) | Every platform recipe: schema, resolution rules, lifecycle, per-recipe key designs |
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
| **AstraPreTrain** | [`astrapretrain/`](astrapretrain/) | `learner_id` | Continued pre-training. `mlx_cpt` (full-sequence CE + optional packing + lowest Val-loss `best/`; goal `eval_loss` plus `robustness_context`) and `mlx_rpt` (entropy-filtered prefix GRPO, goal `reward_rate`). |
| **AstraData** | [`astradata/`](astradata/) | `dataset_id@rev` | Versioned fuel, FailSlice bank, HSTU, SPY daily, and pretrain builders (`hstu_ml1m`, `spy_daily`, `rpt_gsm8k`, `cpt_wikitext`, bounded Nemotron slices), multi-turn traj + live G-RFT harvest |
| **AstraEval** | [`astraeval/`](astraeval/) | `suite_id@rev` | Suites (HSTU, LSTM, routing, Gym, `cpt_perplexity`, `rpt_prefix`, `decision_calib`, `robustness_context`), ceilings, FailSlice, tournament seeds |
| **astra_plugin** | [`astra_plugin/`](astra_plugin/) | `--use-case` | Product `UseCasePlugin` contract + loader |
| **Orchestrator** | Astra loop | `task_type` | Missions, pivots, recipes, sandbox, HUD; stamps Data/Eval axes |

| Gym-coupled worker | Typical `gym_id` | Typical `learner_id` |
|---|---|---|
| Environment RL (`rl`) | `gymnasium:<env_id>`, `agent_gym_vector` | `sb3_ppo` / `sb3_dqn` / … |
| Routing / Generic GRPO (`grpo`) | `routing_prompt`, `generic_jsonl` | `mlx_grpo_routing`, `mlx_grpo_generic`. Empty `use_case` on `mlx_grpo_generic` scores `rlvr.jsonl` with platform RLVR hooks; a bound product plugin still wins. |
| Agent GRPO (`agrpo`) | `agent_gym_text`, `e2e_stubs` | `mlx_grpo_traj` |
| OPD (`opd`) | `routing_prompt` | `mlx_opd` |

Recipes may set `gym_id` / `learner_id` explicitly; otherwise they are inferred. **AstraRL:** gym-coupled learners. **AstraTune:** `dpo`, `sft`, `distill`, `rft`, `star`, `rlcd`. **AstraPreTrain:** `cpt` (`mlx_cpt`), `rpt` (`mlx_rpt`). **Neither:** `prompt`, `embed`, `rerank`, `hstu`, `lstm`, `ml`. Overview: [DESIGN.md § 2.4–2.6](docs/DESIGN.md). Maps / facades / packs: [IMPLEMENT.md](docs/IMPLEMENT.md#platform-and-product-contracts).

| Task | Algorithms |
|---|---|
| Environment RL | PPO, DQN, A2C, SAC, TD3 (`rl`) — AstraGym × AstraRL SB3 (DQN/SAC/TD3 replay still In) |
| Reinforcement fine-tuning | GRPO (`grpo` → AstraRL `mlx_grpo_routing` or `mlx_grpo_generic`), DPO (`dpo` → AstraTune `mlx_dpo`) |
| Agentic RL | Agent GRPO (`agrpo`, **online** → AstraRL `mlx_grpo_traj`) |
| Supervised fine-tuning | SFT (`sft`, `mlx_lora`; lowest Val-loss `best/`; complete on `eval_loss` and capability that holds vs baseline), distillation (`distill`), rejection sampling (`rft`), STaR (`star`) |
| Continued pre-training | CPT (`cpt` → AstraPreTrain `mlx_cpt`, held-out `eval_loss` plus `robustness_context`), RPT (`rpt` → AstraPreTrain `mlx_rpt`, held-out reward rate) |
| On-policy distillation | OPD (`opd`) — AstraGym `routing_prompt` × AstraRL `mlx_opd` |
| Calibrated decision | RLCD (`rlcd`) — frozen train/cal/test; mission gate is post-temperature test `brier` + `ece` + `nll`; routing-only or foundation → specialize → focus via product recipes + `decision_prompt` |
| Prompt edit | rule append (`prompt`) |
| Classical ML | random forest (`ml`) |
| Retrieval | embedding (`embed`), reranker (`rerank`) |
| Generative recommendation | HSTU (`hstu`) |
| Time-series forecasting | LSTM (`lstm`) |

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
├── astradata/           # AstraData — dataset_id@rev, FailSlice, pretrain/Nemotron, traj + G-RFT
├── astraeval/           # AstraEval — suite_id@rev (incl. hstu_hr10 / spy_return_mae / cpt_perplexity / rpt_prefix / decision_calib / robustness_context)
├── astra_plugin/        # UseCasePlugin contract + loader
├── pyproject.toml       # installable platform pkgs (pip install -e .)
├── scripts/             # run_backend.sh (OpenMP/OpenBLAS-safe supervisor), sync_mini_pkg.sh, smoke_phase149.sh (serial Mini path-verify), emergency_mirror_astra_packages.sh, train_rubiks_value_net.py, train_ops/
├── backend/
│   ├── agent/          # LeadAgent, CriticAgent, CodeGenerator, ErrorAnalyzer, CodeSafetyClassifier, ModelManager, KVCache, inference providers
│   ├── analysis/       # SpatialAnalyzer (Grad-CAM), PolicyAuditor
│   ├── evaluator/      # SpecialistEvaluator (checkpoint discovery), ManifestEvaluator; Gym gates via astraeval GymSuite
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
├── recipes/            # Platform YAML only (Snake/Tetris/MinAtar/…/hstu/lstm/mlx_lora). Product packs via ASTRA_PRODUCT_RECIPES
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

Mission creation and recipe dispatch contracts are in [DESIGN.md § 3](docs/DESIGN.md). Interactive OpenAPI docs are available at `http://localhost:8200/docs` once the backend is running.

## Make Commands

```bash
make run    # start backend (port 8200, auto-restarted if it crashes) + frontend (port 3200)
make stop   # stop both (SIGTERM supervisor in logs/backend.pid, then clear :8200 / :3200)
make ports  # show port status for backend (:8200), frontend (:3200), and on-demand mlx_worker
```

After changing **backend Python**, use `make stop` then `make run` so one supervisor owns port 8200.
Avoid ad-hoc `pkill` on uvicorn while missions are active — startup recovery may leave duplicate loops.
Do not dispatch test smokes while another mission is still running on the Mini.

## Strategic Development Milestones

ASTRA's architecture and capabilities are structured into thirteen thematic epochs (~10–18 phases each; Epochs 7 and 9–13 are shorter architecture milestones). Phase numbers stay chronological; epoch membership is thematic — see [IMPLEMENT.md](docs/IMPLEMENT.md).

> Full phase-by-phase implementation logs and technical changelogs are maintained in [IMPLEMENT.md](docs/IMPLEMENT.md).

## Hardware Target

Optimized for **Apple Silicon M4, 24 GB unified memory**.

Training sandboxes run locally by default (subprocess using the project `.venv`). To offload fine-tune / MLX missions to the Mini over SSH (`sft`, `dpo`, `grpo`, `agrpo`, `distill`, `opd`, `rft`, `rlcd`, `star`, `cpt`, `rpt`), set in `.env`:

- `ASTRA_SANDBOX_HOST=mac-mini-64.local`
- `ASTRA_SANDBOX_PYTHON=/Users/kewang/finetune-env/bin/python` (required so facades can `import astrarl` / `astratune` / `astrapretrain`)
- `ASTRA_PKG_ROOT=/Users/kewang/astra-pkg` (editable Astra tree on Mini; recipe `astra_pkg_root` overrides)

Recipes also set `finetune_dir` / `python_bin` / `astra_pkg_root` — see [DESIGN.md § 2.6 Remote fine-tune](docs/DESIGN.md).

Keep Mini packages current with `./scripts/sync_mini_pkg.sh` (syncs `astra-pkg` and, when present, Ensemble `finetune/grpo.py` + `agrpo.py` via `ENSEMBLE_FINETUNE_SRC`). For Phase 149/152 path-verify smokes (**one mission at a time**; do not stack concurrent Mini jobs), use:

```bash
./scripts/sync_mini_pkg.sh
./scripts/smoke_phase149.sh                  # rpt → packed GRPO → agrpo traj
RUN_GRFT_CLI=1 ./scripts/smoke_phase149.sh   # + Mini `astrarl.cli grft_harvest`
SKIP_RPT=1 ./scripts/smoke_phase149.sh       # skip RPT when already verified
```

Path-verify smokes set `path_verify: true` so the Orchestrator reaches API **completed** on clean
sandbox + checkpoint + `experiment_manifest` (not the decorative 0.01 metric bar). Platform recipes:
`rpt_smoke_v1`, `grpo_packed_async_smoke_v1`, `grft_harvest_smoke_v1`. Product pack
(`ASTRA_PRODUCT_RECIPES=ensemble:…`) smoke YAMLs v1.1.0+ use the same gate — see Ensemble
`astra_recipes/README.md`. HUD: Path verify checklist ([UX_SPEC §2.2](docs/UX_SPEC.md);
[IMPLEMENT.md](docs/IMPLEMENT.md) Phase 152). `smoke_phase149.sh` retries failed dispatches.

| Machine | Role | Models / Load |
|---|---|---|
| MacBook M4 24 GB | MLX inference (Lead + Critic agents) + orchestration + local sandbox | Llama-3.1-8B-4bit (~4.5 GB) + Qwen2.5-Coder-7B-4bit (~4 GB) ≈ 8.5 GB |
| mac-mini-64.local (64 GB, optional) | Remote training via SSH — `~/finetune` + `~/astra-pkg` + `~/finetune-env`; `GET /nodes` + `NodesPanel` also surface externally launched CLI runs read-only | Full 64 GB for training (Gemma-3-12B-it-4bit, etc.) |

GPU training runs as a restricted host subprocess (Metal is not accessible inside Docker on Apple Silicon). Docker is used for cloud/CUDA targets only.
