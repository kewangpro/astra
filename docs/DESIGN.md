# ASTRA: Design Document

**Architecture Version:** 1.0.0  
**Core Stack:** Python, PyTorch, SQLAlchemy, FastAPI, Next.js 15

Phase-level incidents and code contracts live in [IMPLEMENT.md](IMPLEMENT.md).

---

## 1. System Overview

ASTRA is a modular system: a **Lead Agent** plans, a **LoopStateMachine** runs as **Orchestrator**, **CodeGenerator** writes sandbox scripts that call platform packages (AstraGym / AstraRL / AstraTune / AstraPreTrain / …), and a **Next.js HUD** observes. Missions train; models play, infer, or inspect.

**Interactive / gym-coupled RL** uses **AstraGym** (`gym_id` worlds) and **AstraRL** (`learner_id` learners) under that Orchestrator (§ 2.4–2.5). That includes off-policy SB3 (DQN/SAC/TD3 replay). **Offline / dataset LM post-training** (SFT, DPO, distill, RFT, STAR, RLCD) uses the sibling **AstraTune** package. **Continued pre-training** uses **AstraPreTrain**: CPT (`mlx_cpt`, offline full-sequence CE on raw `{"text"}`, goal `eval_loss` plus `robustness_context`) and RPT (`mlx_rpt`, online prefix GRPO, goal `reward_rate`). **AstraData** + **AstraEval** close the complete flywheel (fuel → train → truth → FailSlice → fuel).

```mermaid
flowchart LR
  UI[Next.js_Web_UI]
  HUD[Live_Training_HUD]
  API[FastAPI_API]
  Loop[LoopStateMachine]
  Mem[Memory_Registry]
  Lead[Lead_Agent]
  Codegen[CodeGenerator]
  Sandbox[Secure_Sandbox]
  Gym[AstraGym]
  RL[AstraRL]
  Tune[AstraTune]
  Pre[AstraPreTrain]
  Data[AstraData]
  Eval[AstraEval]

  UI -->|"HTTP"| API
  HUD <-->|"WebSocket_telemetry"| API
  API --> Loop
  Loop <--> Mem
  Loop --> Lead
  Loop --> Codegen --> Sandbox
  Sandbox --> Gym
  Sandbox --> RL
  Sandbox --> Tune
  Sandbox --> Pre
  Gym -->|"worlds_rewards"| RL
  RL -.->|"lora_io"| Tune
  Pre -.->|"collect_group_grpo_math"| RL
  Pre -.->|"lora_io"| Tune
  Data -->|"pretrain_corpus_Nemotron"| Pre
  Data -->|"RLVR_jsonl"| RL
  Data -->|"traj_schema_G-RFT"| RL
  RL -->|"verified_SFT_JSONL"| Tune
  Loop -->|"suite.run"| Eval
  Eval -->|"FailSlice"| Data
  Eval -->|"suite_gate"| Loop
```

---

## 2. Components

### 2.1. Lead Agent

The planner. Cloud APIs are supported; production is **local MLX** on Apple Silicon (plan model + coder model). Inference shares unified memory with training, so the orchestrator must be able to evict models before a sandbox launch.

Local MLX models run **out of process** by default (`ASTRA_MLX_ISOLATED`, `MLXWorkerProvider` + `mlx_worker.py`): a Metal out-of-memory abort is an uncatchable C++ `terminate`, so in-process it killed the backend and every mission loop. The worker owns all Metal state; the backend never imports `mlx`. A worker that dies is respawned and the request retried (2 restarts, 5 s / 15 s backoff), then a normal error surfaces. `make run` also supervises the backend (`scripts/run_backend.sh`, exporting single-threaded OpenBLAS/OpenMP + `KMP_DUPLICATE_LIB_OK=TRUE` defaults to prevent macOS native thread-pool aborts) so a crash is restarted and boot-time state recovery resumes interrupted missions.

Inference practice: keep context/KV disciplined, prefer structured (schema-constrained) generation, and defer `import mlx.core` inside `run_*` across all MLX trainer modules (`astrarl/train_*`, `astratune/train_*`, `astrapretrain/train_*`) so importing modules in sandboxed/non-Metal shells never triggers `PyInit_core` Metal aborts. Core matmul and quantization stay with MLX/MPS.

**Deployed split:**
- **MacBook** (24 GB unified memory) — planning and codegen inference.
- **mac-mini-64.local** (64 GB unified memory) — training host (scripts over SSH, checkpoints and logs back on completion).

### 2.2. Autonomous Training Loop

Plan → generate script → sandbox → evaluate → pivot or stop.

- **Curriculum** advances when metrics justify it.
- **Pivots** escalate when a plateau holds: hyperparameters, then architecture, then algorithm (unless the goal named one), then reward shape. Deep plateau plus a long stretch without a new best is **converged below target** (terminal `stalled`). Non-`path_verify` missions with a `target_metric` also transition to `stalled` (`no_eval_metric:`) after `MAX_CONSECUTIVE_UNSCORED_ITERS` (5) consecutive unscored iterations instead of looping indefinitely. Supervised non-RL tasks (`ml`, `tabular`, `classification`, `regression`, `vision`, `nlp`) merge sandbox telemetry metrics directly into `current_metrics` rather than falling through to RL checkpoint rollouts. Reverting a bad architecture restores the checkpoint but still counts as a failed search.
- **Unnamed RL goals** take the env recipe’s algorithm; a named trainer stays locked.
- **Warm-start** loads a prior checkpoint only when algorithm and policy tensor shapes match. A smaller net than the best-known architecture is refused until deep plateau.
- **Fine-tune-remote** missions keep the recipe authoritative. Recipe-dispatched single-stage finetunes (`dpo`/`grpo`/`sft`/`cpt`/`rpt`/…) seed YAML `hyperparameters`, `learner_id`, and `gym_id` at mission create and bypass Lead Agent HP invention on iteration 0 (`_apply_finetune_recipe_plan`, preserving `post-training` multi-stage loading). Gym-coupled LM workers (`grpo` / `agrpo` / `opd`) dispatch via `astrarl.make(..., use_execv=True)` (with a dedicated `_GRPO_GENERIC_REMOTE_WRAPPER` when `learner_id == "mlx_grpo_generic"` so routing-only flags are omitted); offline LM workers (`sft` / `dpo` / `distill` / `rft` / `star` / `rlcd`) via `astratune.make(..., use_execv=True)`; continued pre-training (`cpt` / `rpt`) via `astrapretrain.make("mlx_cpt"|"mlx_rpt", use_execv=True)`. Cold-start `no_warmstart` / `no_adapter` flags clear automatically on iteration 1+ chaining. Pivots may only touch a small per-type sampling or duration safelist so a LoRA warm-start cannot be broken by a hallucinated learning rate or layer count. Recipes one-click dispatch fills empty `target_metric` from recipe `metric_ceiling` / `target_metric`.

### 2.3. Memory

- **SQL registry** — experiments, models, mission state, recipes.
- **Vector memory** — lessons with enough metadata to retrieve by regime (env, HP, run).
- **Recipe library** — versioned YAML strategies, indexed for warm-start. Fine-tune dispatch uses canonical recipes only (no per-mission crystallization).
- **Working memory** — live logs and telemetry in the planner context.

Targets that exceed the **suite** ceiling (when `eval_suite` is set) or else the recipe’s `metric_ceiling` are rejected at create time.

### 2.4. Complete flywheel

Fuel → train → truth → FailSlice → fuel. **AstraData** versions fuel (`dataset_id@rev`); train packages produce checkpoints; **AstraEval** scores them (`suite_id@rev`) and emits FailSlices back into Data; the Orchestrator suite-gates completion and may inject `focus_cases` on the next turn.

**Wiring** (solid = forward path; labeled = Eval feedback):

```mermaid
flowchart LR
  Orch[Orchestrator_Loop]
  Sandbox[Sandbox_train_py]
  Plugin[astra_plugin]
  Packs[ASTRA_PRODUCT_RECIPES]
  Data[AstraData]
  Gym[AstraGym]
  RL[AstraRL]
  Tune[AstraTune]
  Pre[AstraPreTrain]
  Neither[Neither_hstu_embed_ml_prompt]
  Eval[AstraEval]
  Manifest[experiment_manifest.json]

  Packs -->|"recipe_YAML"| Orch
  Orch -->|"stamp_dataset_suite"| Data
  Orch -->|"codegen_use_case"| Sandbox
  Sandbox --> Gym
  Sandbox --> RL
  Sandbox --> Tune
  Sandbox --> Pre
  Sandbox --> Neither
  Sandbox -->|"execv_-m_cli"| Plugin
  Data -->|"dataset_id_rev"| Neither
  Data -->|"fuel_Nemotron_pretrain_RLVR"| RL
  Data -->|"fuel_SFT_replay_G-RFT"| Tune
  Data -->|"fuel_pretrain_corpus"| Pre
  RL -->|"grft_harvest_verified_SFT"| Tune
  RL -->|"agrpo_traj_JSONL"| Data
  Gym --> RL
  Sandbox -->|"checkpoints"| Orch
  Orch -->|"suite.run"| Eval
  Orch -->|"post_eval"| Manifest
  Eval -->|"FailSlice"| Data
  Eval -->|"suite_gate"| Orch
```

| Layer | Role on the flywheel |
|---|---|
| **AstraData** | Fuel + FailSlice bank (`dataset_id@rev`) + multi-turn traj / live G-RFT harvest (`trajectories.py`, `grft.py`, `nemotron.py`) |
| **Train** | AstraGym × AstraRL, AstraTune, AstraPreTrain (CPT offline CE, RPT online prefix GRPO), or Neither (`hstu` / `lstm` / `embed` / …) |
| **AstraEval** | Truth: `suite.run(ckpt) → {primary, case_ids}`, ceilings, `tournament_seed`; HSTU / LSTM / routing / Gym (`GymSuite`) / `cpt_perplexity` / `rpt_prefix` / `decision_calib` / `robustness_context` |
| **Orchestrator** | Stamps `dataset_*` / `suite_*`, suite gate, FailSlice → optional `focus_cases`; writes local `experiment_manifest.json` post-eval |

**Bind axes (mission create):** `task_type` · `gym_id`×`learner_id` · `use_case` · `dataset_id@rev` · `suite_id@rev`. Orchestrator stamps Data/Eval from the recipe. Shipped proving verticals: HSTU (`HstuHr10Suite`), LSTM (`SpyReturnMaeSuite`), Ensemble routing (`RoutingBareEvalSuite` + FailSlice → `focus_cases`), Environment RL Gym suites (`GymSuite`: `snake`, `tetris`, `game2048`, `rubiks_cube`, MinAtar / Pac-Man / `agent_gym`), CPT/RPT (`cpt_perplexity` / `rpt_prefix`), RLCD (`decision_calib`), and robustness (`robustness_context` for SFT / CPT / `mlx_lora` capability, and for OPD / distill / STaR).

Platform packages, product plugins, and recipe packs are § 2.5 — not part of the flywheel loop itself.

### 2.5. Platform and product

**Astra** is the platform and training center. **Products** are use cases (plugin + prompts / cases / adapters) — not a second training host. Gym-coupled RL → AstraGym × AstraRL; offline LM post-training → AstraTune; continued pre-training → AstraPreTrain (`mlx_cpt` offline CE, `mlx_rpt` online prefix GRPO); fuel/truth → AstraData × AstraEval. Inspired by Gym×RL splits; **not** NVIDIA NeMo / HTTP env servers.

```mermaid
flowchart LR
  subgraph platform [Astra_platform_training_center]
    Orch[Orchestrator_recipes_sandbox]
    Pkgs[Data_Eval_Gym_RL_Tune_PreTrain]
  end
  subgraph product [Product_use_case]
    Plugin[UseCasePlugin]
    Assets[oracle_cases_prompts_adapters]
  end
  platform -->|"bound_--use-case"| product
  platform -->|"empty_grpo_generic"| RLVR[platform_RLVR_hooks]
```

A bound `--use-case` loads that product plugin. `grpo_generic` with an empty use-case skips the product plugin and scores `rlvr.jsonl` with platform RLVR hooks.

| Astra owns | Product owns |
|---|---|
| Train CLIs, `run_*`, math, `lora_io`, `ce_loop`, missions, suite/dataset stamps | `UseCasePlugin` hooks / `get_runner`, prompts, eval cases, adapters, `bare_eval` |
| Platform `recipes/` + pack discovery (`ASTRA_PRODUCT_RECIPES`) | Product recipe YAML under the product repo |
| STaR worker (`task_type: star` / `mlx_star`), `ce_loop`, and [`astratune/star_hooks.py`](../astratune/star_hooks.py) | Harvest runner (`get_runner("star")` → `ce_loop`) or `star_hooks` oracle (`load_cases` / `build_prompt` / `score_completion` / `rationalize_hint`) — never hard-coded in AstraTune |

#### Plugin call chain (`astra_plugin`)

Product learner files are plugins, not standalone CLIs. Once `astrarl.make` / `astratune.make` / `astrapretrain.make(..., use_execv=True).learn()` execs `python -m astrarl.cli|astratune.cli|astrapretrain.cli <cmd> --use-case <name> --workspace <dir>`, control flows through `astra_plugin` in three steps:

```text
python -m astrarl.cli | astratune.cli | astrapretrain.cli <cmd> [--use-case <name>] --workspace <dir> [learner flags]
  │  1. os.chdir(workspace) + ensure_workspace_on_path(workspace)
  │     (adds <workspace>/.astra_plugins & <parent>/.astra_plugins so branded names
  │      like `ensemble` do not collide with top-level files like repo-root ensemble.py)
  │  2. If `grpo_generic` and both `--use-case` and `ASTRA_USE_CASE` are empty:
  │     parse with `astrarl.rlvr_hooks` and run platform RLVR hooks. Otherwise
  │     load_use_case(name) → import `<name>` (or `<name>.usecase`)
  │     must expose make_hooks + parse_args (UseCasePlugin)
  │  3. plugin.parse_args(cmd, rest)  (or fill_defaults fallback) → Namespace
  │
  ├── Pattern A — Hook bag (make_hooks + validate_hooks)   [grpo, grpo_generic, agrpo, opd, dpo, rlcd]
  │     └─► Astra drives loop (run_grpo_routing_train / run_grpo_generic_train /
  │         run_grpo_traj_train / run_opd_train / run_dpo_train / run_rlcd_train).
  │         Bound commands call product hooks.*; empty `grpo_generic` calls platform RLVR hooks.
  │
  ├── Pattern B — Harvest runner (get_runner)              [distill, rft, star]
  │     └─► Product runner(args) performs domain harvest/filtering, then calls back
  │         into Astra's astratune.ce_loop.run_ce_lora_steps(...)
  │
  └── Pattern C — parse_args only                        [sft, cpt, rpt]
        └─► run_sft_train / run_cpt_train / run_rpt_train over JSONL
```

| Pattern | CLI & commands | Control flow |
|---|---|---|
| **A. Hook bag (`make_hooks`)** | `astrarl.cli`: `grpo`, `grpo_generic`, `agrpo`, `opd`; `astratune.cli`: `dpo`, `rlcd` | Astra validates `plugin.make_hooks(cmd)` via `validate_hooks(cmd, hooks)` and runs the platform loop (`run_*`), calling into `hooks.*` for product data, prompts, reward/oracle, eval, and checkpoint wrappers (`astratune.lora_io`). `grpo_generic` with an empty use-case uses platform RLVR hooks (`astrarl/rlvr_hooks.py`) instead of a product plugin. A bound `--use-case` still loads that product plugin. |
| **B. Harvest runner (`get_runner`)** | `astratune.cli`: `distill`, `rft`, `star` | Astra invokes `plugin.get_runner(cmd)(args)`; the product runs teacher/rejection/STaR harvest and hands tokenized survivors back to `astratune.ce_loop.run_ce_lora_steps(...)`. |
| **C. parse_args only** | `astratune.cli`: `sft`; `astrapretrain.cli`: `cpt`, `rpt` | Plugin supplies CLI defaults/paths via `parse_args`. AstraTune runs `run_sft_train(args)` over chat JSONL. AstraPreTrain runs `run_cpt_train(args)` (full-sequence CE, `mask_prompt` false) or `run_rpt_train(args)` over `{"text"}` JSONL (local file or AstraData `dataset_id@rev`; strict resolution raises `FileNotFoundError` on missing custom paths). The RPT reward is platform-owned (the corpus is the label). An empty use-case uses the platform parser (and packaged smoke only when `--data` and `--dataset-id` are omitted or `*_smoke.jsonl`). |

STaR: Ensemble Method C stays in the Ensemble pack (`ensemble_star_*`, Pattern B via `get_runner("star")` → `ce_loop`); general CoT demo uses platform recipes `reasoning_star_*` with **`use_case=demo_reasoning` at mission create** — not an Ensemble recipe family.

Contracts, `gym_id`/`learner_id` maps, facade/`os.execv` wiring, Mini path triad, pack search order, and plugin bind rules: [IMPLEMENT.md — Platform and product](IMPLEMENT.md#platform-and-product-contracts).

### 2.6. Specialist trainers

A task is the objective. An algorithm is the update rule under that task. `task_type` is the worker key for the algorithm. LoRA is a mechanism, not a task. Only Environment RL switches algorithms during a mission. `prompt` changes no weights.

| Task | Algorithms |
|---|---|
| Environment RL | PPO, DQN, A2C, SAC, TD3 (`rl`); some envs also use a custom `trainer_type` (`actor_critic`, `lookahead_*`, `autodidactic_value`) that replaces the SB3 loop |
| Reinforcement fine-tuning | GRPO (`grpo`), DPO (`dpo`) |
| Agentic RL | Agent GRPO (`agrpo`) |
| Supervised fine-tuning | SFT (`sft`, `mlx_lora`; `best/` lowest Val loss; complete on `eval_loss` and capability that holds vs baseline), distillation (`distill`), rejection sampling (`rft`), STaR (`star`) |
| Continued pre-training | CPT (`cpt` → AstraPreTrain `mlx_cpt`, held-out `eval_loss` plus `robustness_context`), RPT (`rpt` → AstraPreTrain `mlx_rpt`, held-out `reward_rate`) |
| On-policy distillation | OPD (`opd`) |
| Calibrated decision | RLCD (`rlcd`, mission gate `brier` + `ece` + `nll`; `pass_rate` is diagnostic) |
| Prompt edit | rule append (`prompt`) |
| Classical ML | random forest (`ml`) |
| Retrieval | embedding (`embed`), reranker (`rerank`) |
| Generative recommendation | HSTU (`hstu`) |
| Time-series forecasting | LSTM (`lstm`) |

**Online vs offline (data collection).** *Online* means training uses data the current policy collects during the run (act → reward → update → act again). *Offline* means training uses a fixed logged dataset only — no new env interaction or fresh rollouts in the optimizer loop. Hybrids exist (collect a batch online, then train offline on it). Package ownership is independent of that label (§ 2.5): gym-coupled → AstraRL; offline LM post-training → AstraTune; corpus pre-training → AstraPreTrain.

| Mode | In ASTRA | Package | Notes |
|---|---|---|---|
| **Online** | Env: PPO, A2C; LM: GRPO, Agent GRPO (`agrpo`); OPD (student rollouts); RPT (prefix rollouts) | AstraRL for gym-coupled workers; AstraPreTrain for RPT (reuses AstraRL `collect_group` + `grpo_math`) | On-policy samples from the live policy each step |
| **Offline** | Env: DQN/SAC/TD3 (replay) | AstraRL | Replay buffer, but still `astragym` × `sb3_*` |
| **Offline** | Env: `autodidactic_value` (Rubik's Cube value net) | In-tree `trainer_type`, not AstraRL | Regression on backward scrambles the simulator generates; no policy rollouts. Solved by beam search at eval and play. |
| **Offline** | LM: DPO, SFT, distill, RFT survivors, STaR JSONL, RLCD `--cases` | AstraTune | Fixed preference pairs / labeled JSONL; no AstraGym. SFT `best/` is lowest Val loss. DPO `best/` follows held-out pass rate when a golden holdout exists. RLCD `best/` is lowest frozen-test Brier. |
| **Offline** | LM: CPT (`cpt`) on raw `{"text"}` | AstraPreTrain | Full-sequence CE (`mask_prompt` false). Goal is `eval_loss` (`suite_id=cpt_perplexity`) and `robustness_pass_rate` that does not drop vs the run baseline. Recipes: `cpt_smoke_v1`, `cpt_wikitext_v1`, `nemotron_cpt_code_v1`. |
| **Mixed** | DPO can *harvest* pairs online then optimize offline; RFT samples then SFT | AstraTune | Collection ≠ the loss; workers stay dataset-family |

AstraPreTrain owns continued pre-training. CPT (`cpt` / `mlx_cpt`) is offline full-sequence cross-entropy on raw `{"text"}` rows (`mask_prompt` false) with optional overlapping sequence chunking/packing (`--pack-sequences`), selecting the lowest held-out `Val loss` (`Iter N: Val loss`) snapshot for `best/`. RPT (`rpt` / `mlx_rpt`) is online GRPO on token-boundary corpus prefixes (arXiv:2506.08007): documents are encoded with `add_special_tokens=False` and sliced at token boundaries — optionally filtered by proxy top-$K$ Shannon entropy (`astrapretrain/entropy_filter.py`) so rollouts focus on high-uncertainty tokens — then scored with a byte-exact token-boundary prefix reward (`<think>...</think>` + `<prediction>...</prediction>`, preserving BPE leading spaces). Mixed groups update LoRA via `nn.value_and_grad`, per-completion gradient accumulation, `clip_grad_norm`, within-group GRPO advantages (`baseline_mode="group_mean"`), and DAPO clip-higher via `astrarl.mlx_grpo_step.collect_group` and `grpo_loss_single`; step-0 baseline eval seeds `best/` so regressions never overwrite it. The RPT goal metric is held-out reward rate (`Reward rate: p% (n/total)`), parsed by `_REWARD_RATE_RE`, and ranked in LM tournaments under `suite_id="rpt_prefix"`. Pivot safelists expose `learning_rate`/`iters` for CPT and `temp`/`num_generations`/`dynamic_sample_retries` for RPT. Routing GRPO stays `mlx_grpo_routing`. Platform recipes: `recipes/cpt_smoke_v1.yaml`, `recipes/cpt_wikitext_v1.yaml`, `recipes/rpt_smoke_v1.yaml`, and `recipes/rpt_reasoning_v1.yaml`.

```mermaid
flowchart LR
  Data["AstraData dataset_id@rev (rpt_gsm8k / cpt_wikitext / nemotron_* / local)"]
  CPT["CPT (mlx_cpt): optional pack + full-seq CE"]
  CPTBest["CPT best/ (lowest Val loss)"]
  CPTSuite["held-out eval_loss + robustness_context"]
  Filter["Token-boundary slice + optional top-K entropy filter"]
  RPT["RPT (mlx_rpt): think/predict + prefix reward + GRPO + think_len"]
  RPTBest["RPT best/ (regression-safe reward_rate)"]
  RPTSuite["AstraEval rpt_prefix"]
  Arena["LM Tournament (nlp_loss / rpt_prefix)"]

  Data --> CPT --> CPTBest --> CPTSuite
  Data --> Filter --> RPT --> RPTBest --> RPTSuite
  CPTBest -.->|"optional warm-start --adapter"| RPT
  CPTBest --> Arena
  RPTBest --> Arena
```

Language-model PPO is not a reinforcement fine-tuning algorithm. PPO runs only as environment RL (including the AgentGym MLP policy). Rejection sampling (`rft`) keeps oracle-correct student completions and runs SFT on them. GRPO is **online** RL: `mlx_grpo_routing` scores on-policy **single-turn** rollouts with the routing oracle, while `mlx_grpo_generic` (`astrarl.cli grpo_generic`, `gym_id: generic_jsonl`) runs the same online GRPO loop over arbitrary JSONL prompts + `RewardPlugin` (e.g. Query Understanding, or the platform RLVR verifier when no product plugin is bound) and scores from its own live/logged `Pass rate` or continuous `Mean reward` (`MEAN_REWARD_RE`, supporting both `Mean reward: X` and bracketed `[... mean_reward=X]`) rather than Conductor routing `bare_eval`. For local MLX generation (`astrarl/rollout.py`), `MLXRolloutBackend` prefills the shared prompt KV cache once (`make_prompt_cache`) and decodes all `K` group rollouts in a single Metal pass via `mlx_lm.generate.batch_generate` (with automatic fallback to serial generation). When `prompts_per_step > 1`, `generate_many` / `collect_groups` pack `prompts_per_step × K` into one batched call; `AsyncGroupPrefetcher` overlaps next-step collect with LoRA backward (true overlap for OpenAI-compat rollouts; MLX stays single-threaded via model lock). Trainers emit `experiment_manifest.json`; OPD/RPT/GRPO log thinking-length collapse warnings. Routing, generic, and trajectory GRPO support within-group advantages (`baseline_mode="group_mean"`), non-negative Schulman k3 KL tethering (`kl_beta`, anchored to a frozen warm-start snapshot via `lora_io.snapshot_trainable`/`install_trainable` swapped once per step), multi-epoch PPO clipping (`ppo_epochs >= 2`), and multi-prompt gradient accumulation (`prompts_per_step`). Agent GRPO (`agrpo`) is **online multi-turn** tool RL: K same-task trajectories in AgentGym text (or e2e stubs), trajectory-level reward with token-accurate turn credit, canonical `trajectories.jsonl` emit, GRPO over assistant turns — not routing `score_completion`. Offline multi-turn fuel uses live G-RFT harvest (`astrarl.cli grft_harvest`) → verified SFT JSONL for AstraTune. DPO is **offline** preference learning via AstraTune (`mlx_dpo`): the same oracle labels chosen/rejected pairs, then a preference loss trains on that set (no policy-gradient step on live rollouts). RLCD (AstraTune `mlx_rlcd`) trains a calibrated distribution over declared option strings after `Answer:` with a Brier (or log) score; Choice-facing runs use fixed `--cases` JSONL (offline data) with empty-rationale stage 1 to match live readout. Live Choice endpoints that post an empty rationale should use recipes with `empty_rationale: true`.

```mermaid
flowchart LR
  Cases[JSONL_or_case_pool]
  Pack["collect_groups: prompts_per_step x K"]
  Prefill["per-prompt KV prefill + batch_generate"]
  Prefetch["AsyncGroupPrefetcher queue"]
  Backward["value_and_grad + optimizer"]
  Think["think_len / think_collapse"]
  Manifest["experiment_manifest.json"]
  Cases --> Pack --> Prefill
  Prefill -->|"groups"| Prefetch
  Prefetch -->|"take"| Backward
  Backward -->|"post_update prefetch next"| Prefetch
  Prefill --> Think
  Backward --> Manifest
```

Empty-use-case math RLVR uses the same loop. AstraData writes `rlvr.jsonl`, platform hooks score each completion, and the trainer prints that score as `mean_reward`:

```mermaid
flowchart LR
  Slice["nemotron_rl_math@1 rlvr.jsonl"]
  Recipe["nemotron_rlvr_grpo_v1"]
  CLI["grpo_generic empty use_case"]
  Hooks["astrarl.rlvr_hooks"]
  Train["mlx_grpo_generic"]
  Gate["mission mean_reward"]
  Slice --> Recipe --> CLI --> Hooks --> Train --> Gate
  Hooks -->|"same verifier score"| Gate
```

`nemotron_rl_math@1` materializes public `nvidia/Nemotron-RL-Math-v2`. When the datasets-server rows API fails, the materializer reads `data/train.jsonl`. Rows with `question` and `expected_answer` are kept, capped at 256. The source field `verifier_type` is not copied, so those rows stamp `exact_match`. Equivalence match accepts the stripped completion or its last non-empty line. Unknown verifier tags, a missing file, and an empty case list fail before model load. A bound product `--use-case` still loads that plugin. The recipe stamps no `eval_suite` and gates on live `mean_reward` ≥ 0.01, which is a wiring bar.

**Decision foundation approach** (Astra recipes dispatch only): public HF cases and/or product exporters → `decision_cases` JSONL → foundation LoRA → optional continue → specialize/focus → live RLCD readout. Product recipes may also one-shot from-scratch or routing-only RLCD. Recipes stamp `eval_suite: decision_calib` so create-time ceilings come from that suite (`brier` primary). Mission complete reads the post-temperature frozen-test block and requires every declared key: `brier`, `ece`, and `nll`. Readout `pass_rate` is diagnostic. Temperature is fit by NLL on the cal split only. Eval-only stress slices (permutation, clone, sink) are diagnostics, not the mission gate. Product `:8082` swap stays Choice A/B + hermetic 190/190. Live `DECISION_MIN_MARGIN` is unchanged.

```mermaid
flowchart LR
  PublicHF[Public_datasets_BoolQ_ARC_Likert]
  Exporters[Product_export_ensemble_decisions]
  Cases[decision_cases_jsonl]
  Split["Frozen train / cal / test"]
  Foundation[Foundation_LoRA]
  Continue[Foundation_Continue_LoRA]
  Specialize[Specialize_or_Focus_LoRA]
  Temp["Fit T on cal"]
  Gate["decision_calib post-T test brier + ece + nll"]
  Stress["Stress slices diagnostic"]
  Live[live_rlcd_readout]
  PublicHF --> Cases
  Exporters --> Cases
  Cases --> Split --> Foundation --> Continue --> Specialize --> Temp --> Gate
  Gate --> Stress
  Gate --> Live
```

The remote wrapper passes `--cases` when the recipe sets `cases`, omits `--routing-only` when `routing_only: false`, and passes `--eval-max-cases` when `eval_max_cases` > 0. RLCD splits are frozen by `source` + `primitive` with a constant seed: train / cal / test ids are disjoint, focus ids stay in cal/test, and a positive `eval_max_cases` is a stratified cap on **test**, not a first-N prefix. `split_manifest.json` is written beside the adapter. Dispatch Mini RLCD **only** through Astra missions (`POST /recipes/{name}/dispatch`) — never bare product train scripts outside a mission. Empty-rationale pivots on `temp`/`num_generations` are no-ops. HSTU (`hstu`) trains a from-scratch PyTorch Hierarchical Sequential Transduction Unit on MovieLens-1M next-item prediction (same loop shape as a small LSTM recommender); local like `embed`/`rerank`, not Mini MLX, and scores Hit Rate@10. LSTM (`lstm`) trains a from-scratch PyTorch LSTM on frozen SPY daily log returns (`spy_daily@1`) to predict the next-day return; local like HSTU, and scores held-out MAE via `SpyReturnMaeSuite`.
**Environments.** Arcade envs are 10×10 NumPy Gym wrappers. Seaquest, Asterix, and Grid Pac-Man follow their source rules closely enough that play and checkpoints stay honest (oxygen/surface, spawn/ramp, leftover ghosts chase, mouth faces movement). Env classes load lazily so importing the package does not load every game.

**Code generation.** The coder writes `train.py`. Mechanical post-patches exist because a 7B coder will omit imports, `register()`, or env construction, and a healer that treats every `NameError` as a missing import can swap in the wrong env. SFT falls back to a canonical runner when the AST is bad. Gym-coupled SB3 scripts use `astragym.make(gym_id)` + `astrarl.make(learner_id, …)` (no bare `gym.make`); legacy `gym.make` is rewritten to AstraGym.

Every shipped recipe, with its schema, resolution order, and per-game design choices, is documented in [RECIPES.md](RECIPES.md).

**Custom environment trainers.** A recipe or the loop can set `plan["trainer_type"]`; codegen then uses that trainer's template instead of the SB3 one (and, for `autodidactic_value`, no LLM call at all). `actor_critic` and `lookahead_*` are LLM-written PyTorch loops that use `get_next_states()`. `autodidactic_value` (RubiksCube-v0, recipe `rubiks_autodidactic_v1`) is a deterministic script: it regresses scramble depth on backward-scramble states, writes `value_net.pt`, and records `eval_search: beam` in `train_config.json`. The checkpoint has no policy. Stamped recipes gate via `GymSuite` (`eval_suite: rubiks_cube`, suite seeds `1000 + ep`) at the final curriculum `scramble_moves` from `train_config.json`, with FailSlice emit; `_run_goal_metric_eval` is the unstamped / suite-miss fallback. Play uses `BeamPlayer`. The tournament scores each episode solved or not on shared depth-10 scrambles. The recipe sets `algorithm: PPO` only so the named-recipe match accepts it; no PPO runs.

```mermaid
flowchart LR
  Recipe["recipe sets trainer_type autodidactic_value"]
  Plan["plan trainer_type via recipe_trainer_type"]
  Script["CodeGenerator writes deterministic train.py"]
  Ckpt["checkpoints value_net.pt best_model.pth trainer_type.txt train_config.json"]
  Gate["GymSuite beam solve_rate FailSlice"]
  Play["play BeamPlayer"]
  Tourney["tournament BeamPlayer solved or not"]
  Recipe --> Plan --> Script --> Ckpt
  Ckpt --> Gate
  Ckpt --> Play
  Ckpt --> Tourney
```

**Remote fine-tune.** Mini holds a product **workspace** (e.g. `~/finetune`) plus an editable Astra tree (`~/astra-pkg` by default) and runs trainers under `~/finetune-env`. [`scripts/sync_mini_pkg.sh`](../scripts/sync_mini_pkg.sh) rsyncs `~/astra-pkg` and refreshes the editable install; when `ENSEMBLE_FINETUNE_SRC` is set it also copies Ensemble `grpo.py` / `agrpo.py` into `~/finetune`. Canned wrappers bake a **path triad** (absolute paths at codegen). Train stdout (`sandbox.log`) is SSH-tailed (full-log catch-up on reattach): noise-filtered lines → **`emit_log`** (Event Stream narrative) and metric extractors → **`emit_metric`** (Metric History / Gap / goal). Orchestrator lifecycle stays **`emit_status`**. LogStream is **not** a regex-reconstructed status checklist — unknown trainer banners still appear as `type=log`. Metric-required lines: [`astratune/stdout_contract.py`](../astratune/stdout_contract.py); UX: [UX_SPEC §2.2](UX_SPEC.md). Path-verify smokes set `steps_per_eval` far above train length (baseline + final only). Run Mini smokes **serially** via [`scripts/smoke_phase149.sh`](../scripts/smoke_phase149.sh) (idle-gate; dispatch retries; never stack concurrent Mini missions). Recipes with `path_verify: true` skip `metric_threshold` in `ManifestGenerator` and complete on sandbox + checkpoint + `experiment_manifest` (criterion stamped; HUD Path verify panel — not promote Metric Gap). Promote recipes keep real bars. The DPO/GRPO reliability gate prefers the log's `Eval every N steps` over plan HP and does **not** treat that end-only SPE as pairs-collapsed. DPO and routing GRPO both ensure `<save-dir>/best/` after Final Eval; exit sync can promote final adapters into local `checkpoints/best/` if `best/` was still missing (manifest `file_exists`). Generic GRPO seeds `best/` at baseline on fresh runs (never clobbering an existing `best/adapters.safetensors` on restart) and only promotes on a better `maybe_eval` score — when that score never moves, progress lives in numbered mid-saves and the resume cursor warm-starts directly from `resume_checkpoint_file` on relaunch (zero-copy over SSH).

```mermaid
flowchart LR
  subgraph orch [MacBook_Orchestrator]
    Recipes[recipes_and_env]
    Paths["finetune_dir / python_bin / astra_pkg_root"]
    Tail["_tail_remote_metrics"]
    Mirror["filter + emit_log"]
    Metrics["metric extractors (pass_rate / brier / ece / nll / mean_reward / loss) + emit_metric"]
    Life["orchestrator emit_status"]
    Gate{"path_verify?"}
    JSONL[telemetry.jsonl]
    WS["WS /ws/missions/id/telemetry"]
    Recipes --- Paths
    Tail --> Mirror --> JSONL
    Tail --> Metrics --> JSONL
    Life --> JSONL
    Life --> Gate
    JSONL --> WS
  end
  subgraph mini [Mini_training_host]
    Layout["~/finetune · ~/astra-pkg · ~/finetune-env"]
    Steps["chdir → path+= → make → os.execv -m cli"]
    Log[sandbox.log]
    Layout --- Steps --> Log
  end
  subgraph hud [Live_Training_HUD]
    Stream[LogStream_log_plus_lifecycle]
    Charts[MetricHistory]
    Gap[MetricGap_promote]
    PV[PathVerify_checklist]
  end
  Paths -->|"SSH_train.py"| Steps
  Log -->|"SSH_tail_or_catch_up"| Tail
  WS --> Stream
  WS --> Charts
  Gate -->|no| Gap
  Gate -->|yes| PV
  WS --> Gap
  WS --> PV
```

```mermaid
flowchart LR
  Train[Clean sandbox exit]
  Art[Checkpoint + experiment_manifest]
  Crit[criterion in experiment_manifest]
  PV{path_verify?}
  DonePV[completed Path verify N/N]
  Met{all target_metric keys met?}
  Cap{SFT CPT or mlx_lora capability held vs baseline?}
  DoneProm[completed Goal achieved]
  Train --> Art --> Crit --> PV
  PV -->|yes| DonePV
  PV -->|no| Met
  Met -->|no| Loop[Pivot / next iteration]
  Met -->|yes| Cap
  Cap -->|held, or task is not SFT/CPT/mlx_lora| DoneProm
  Cap -->|missing or worse| Loop
```

| Knob | Typical Mini value | Role |
|---|---|---|
| `finetune_dir` | `/Users/kewang/finetune` | Workspace cwd + product data; parent often on `PYTHONPATH` for the plugin |
| `python_bin` | `/Users/kewang/finetune-env/bin/python` | MLX + pip-installed platform packages (`os.execv` target) |
| `astra_pkg_root` | `/Users/kewang/astra-pkg` | `sys.path.insert` before `import astrarl` / `astratune` / `astrapretrain` |
| `use_case` | importable module | Product `UseCasePlugin` — bound at **mission create** (`MissionCreate.use_case`, goal marker `use_case: …` / `--use-case …`, or Lead Agent from the product named in the goal). Not recipe HP. |
| `ASTRA_USE_CASE` | env (optional) | Last-resort bare-CLI fallback when `--use-case` was omitted; **not** the mission product binding. |

Resolution for `astra_pkg_root`: recipe HP `astra_pkg_root` → env `ASTRA_PKG_ROOT` (`settings.pkg_root`) → `/Users/kewang/astra-pkg`. Facade call is `astratune.make` / `astrarl.make` / `astrapretrain.make(..., use_execv=True).learn()` — the wrapper process image is replaced by `python -m astrarl.cli` / `astratune.cli` / `astrapretrain.cli` (same pid), which loads the product plugin via plan-baked `--use-case` (or `ASTRA_USE_CASE` only if unset). `grpo_generic`, CPT, and RPT with an empty use-case use the platform parser; empty `grpo_generic` then scores `rlvr.jsonl` with `astrarl.rlvr_hooks`. CPT and RPT corpus paths resolve strictly: `--dataset-id` / `astradata:<id>@<rev>` freezes via `astradata/pretrain_corpus.py` (`rpt_gsm8k@1`, `cpt_wikitext@1`, or `pretrain_local`), only empty/`*_smoke.jsonl` uses the packaged smoke corpus (`cpt_smoke.jsonl` / `rpt_smoke.jsonl`), and missing custom paths raise `FileNotFoundError`. Batch size is clamped to the split. Loss-like metrics are lower-is-better.

**SFT / CPT promote.** `best/` is the lowest Val-loss snapshot. Mission complete requires `eval_loss` and a capability score that did not drop vs the run baseline. Platform SFT / CPT / `mlx_lora` run AstraEval `robustness_context`. Ensemble **routing** SFT / `ensemble_post_training_v1` stage 1 run routing `bare_eval`. Decision CPT/SFT stages (`ensemble_decision_cpt_sft_v1`, recipes with `decision` / `rlcd` in the name) use `robustness_context`, not Conductor `bare_eval`.

**DPO `best/`.** When a golden holdout exists, `best/` follows held-out pass rate. `Pass rate:` remains the full routing-pool line. Mission complete is still product `bare_eval`.

**Chaining.** SFT → DPO (and similar) can be two missions or one multi-stage `post-training` mission. Cross-stage / cross-mission warm-start uses the metric-beat `last_checkpoint_path` tip. Within a stage, interrupted runs warm-start directly from the plan resume cursor's exact numbered `resume_checkpoint_file` (without mutating `best/`), not by rewinding to a stale baseline or the previous stage’s tip. Trainers read LoRA shape from the adapter config rather than trusting the planner. Adapters are stage-scoped (`adapters/astra_<id>_stage{N}_{task}_iter{K}/best`). Capability measurement and warm-start must use that path — not the flat `astra_<id>_iter{K}/best` layout.

**Post-training stage gates.** `mission.target_metric` is the **terminal** gate (e.g. RLCD `brier`/`ece`/`nll`, or final routing `pass_rate`). Each stage also declares its own `target_metric`. `PivotEngine` and goal-metric eval follow `pivot_target_metric()` — the **active stage** bar (CPT/SFT → `eval_loss`; RLCD → calibration keys). Optimizing terminal `brier` during CPT/SFT is a bug: Val loss gets aliased into the wrong metric, the stage never advances, and the loop stalls after exhausted pivots (live: `9699709c`).

### 2.7. Sandbox

Where training runs.

- **Apple Silicon** — no Metal passthrough in Docker. GPU work is a restricted host subprocess (or SSH to the Mini). Docker is for CPU/isolation only.
- **CUDA** — container with GPU toolkit.
- **Isolation** — memory/compute caps; writes limited to mission data and the registry.
- **Cluster Nodes & external job discovery (`GET /nodes`)** — `SandboxManager.node_status()` reports `local` and `settings.sandbox_host` (`mac-mini-64.local`) reachability, free memory, Astra-tracked missions, and read-only `external_jobs` (externally launched trainers discovered via a single SSH `vm_stat` + `ps` probe remotely and `psutil` locally). Serving processes (`serve_adapter.py`, `mlx_lm.server`, `ollama`, `uvicorn`, `next-server`, `mlx_worker`, `pytest`) and PIDs already owned by Astra (`_sandboxes` + active DB `subprocess_pid`/`remote_pid`) are filtered out.

```mermaid
flowchart LR
  UI["NodesPanel.tsx"] -->|"GET /nodes"| Router["routers/nodes.py"]
  Router --> Mgr["SandboxManager.node_status()"]
  Mgr -->|"1 SSH call: vm_stat + ps"| Mini["mac-mini-64.local"]
  Mgr -->|"psutil (local)"| Local["local host"]
  Mini --> Parser["_parse_external_jobs()"]
  Local --> Parser
  Parser -->|"filter servers + known PIDs"| Jobs["external_jobs[]"]
  Jobs --> Router
  Router -->|"dedupe vs DB active PIDs"| UI
```

### 2.8. Evaluator and introspection

**AstraEval** owns authoritative mission gates when `suite_id@rev` is stamped: `suite.run(ckpt) → {primary, case_ids}`, suite ceilings at create, FailSlice emit into AstraData, and **Gym** tournament seeds (`2000 + ep`). Registered suites include HSTU, LSTM (`spy_return_mae`), routing bare, per-env Gym, `cpt_perplexity` (held-out CE / perplexity), `rpt_prefix` (prefix reward rate beyond stdout regex), `decision_calib` (RLCD trainer Brier / ECE / NLL, plus stress diagnostics), and `robustness_context` (difficulty + misleading-context slice; SFT / CPT / `mlx_lora` completion requires it not to drop vs the run baseline). Platform Gym / HSTU / CPT / RPT / RLCD / LSTM recipes stamp `eval_suite` / `suite_rev: 1`. CPT and RLCD mission scores are read from trainer stdout (`Iter N: Val loss`, and the post-T test Brier / ECE / NLL block). Gym, HSTU, LSTM, and stamped routing suites call `suite.run`. `_run_goal_metric_eval` remains the unstamped / suite-miss fallback. SpecialistEvaluator only discovers checkpoints (`verdict` `astraeval` / `no_suite` / `no_checkpoint`). Shared `load_player` feeds suite eval, tournament, and play. On `/models/{id}`, Gym policies play from that checkpoint's `train_config` env (same table the Gym tournament uses; final curriculum `scramble_moves` / grid size are written into that file). Gym arenas stamp the env's registered suite_id (e.g. `rubiks_cube`), not the placeholder `rl_tournament`. Routing / NLP LoRA cards use a Mini-backed prompt playground (`POST /registry/models/{id}/infer`). HSTU, LSTM, retrieval, ML, and prompt-edit cards open an inspect panel (`GET /registry/models/{id}/inspect`). Their Head-to-Head arena ranks registered suite metrics (`pass_rate` / `eval_loss` / `reward_rate` / `brier` / `hr_at_10` / `mae` → `routing_bare` / `nlp_loss` / `rpt_prefix` / `decision_calib` / `hstu_hr10` / `spy_return_mae`), not live rollouts. Lower Brier and lower MAE rank higher. Search-based checkpoints (`trainer_type.txt` = `autodidactic_value`) have no policy, so they play by beam search over `value_net.pt` and score solved or not in the tournament. **Saliency** and a **policy auditor** (action distribution, entropy) explain Gym play pages.

**Registry names.** Disk auto-sync (`_auto_sync_disk_checkpoints` and the tournament fallback) labels Gym rows `{Algo} {EnvId} ({mission8})`. `_algo_label_for_checkpoint` prefers `best_model_algo.txt`, else `canonicalize_algorithm` on `train_config.algorithm` (`SB3 PPO` → `PPO`, `custom_actor_critic` / `Actor-Critic` → `ActorCritic`). Completed non-RL missions with checkpoints (`last_checkpoint_path` or local `best.pt`/`model.safetensors`/`model.joblib`/`conductor_variant.md`) auto-sync via `_auto_sync_completed_missions` as `{recipe} ({mission8})` (deduped against existing `astra-…` rows by mission ID, 8-char adapter prefix, and path, and honoring `.registry_deleted` markers).

**Tournament crowning / Models filter.** `run_tournament_match` sets `champion_id` only when a single row uniquely leads on `(mean_score, win_rate)`; full ties share a competition rank and leave `champion_id` null (UI: Tie — no champion; Winner badge gated on `champion_id`). Gym arenas return the env's registered AstraEval `suite_id` (champions migrate off placeholder `rl_tournament` without a suite_rev 409). `/models` Target Environment defaults to **All Models**, dynamically appends any additional registered domains (`star`, `rlcd`, `agrpo`, `cpt`, `rpt`, `hstu`, `lstm`, `embed`, `rerank`, `ml`, `prompt`, …) with counts, and runs metric-ranked tournaments for all non-Gym domains (`is_lm_tournament_env`).

**Rubik pivots / arena.** `scramble_moves` is recipe-owned (pivot apply preserves it; Lead Agent must not propose it). Rubik `distance_weight` clamps to `[0, 1]` (Snake keeps its floor). Algorithm-locked goals suppress `net_arch` pivots that would cold-start past `best_model.zip`, and stall sooner once reward-level escalation is reached. The Gym tournament only runs Rubik entries with train depth ≥ 10 or `autodidactic_value`.

### 2.9. Resilience

- **Safety critic** — GAN-style review of the plan before execute.
- **Mission manifest** — structured source of truth for the next iteration, not a growing chat log.
- **Validation contract** — primary metric plus health signals (entropy, loss stability).

---

## 3. Starting a mission (goal ↔ recipe ↔ product ↔ train)

Both entry points share one pipeline: **`POST /missions`** (Command Center goal bar) and **`POST /recipes/{name}/dispatch`** (Recipes one-click → same `MissionCreate`). `prepare_mission_params` builds the stored mission fields; the loop then plans, codegens, and trains.

### 3.1. What each piece is

| Piece | Where it lives | Role at mission start |
|---|---|---|
| **Goal (mission prompt)** | `Mission.goal` (from create body or canonicalized from recipe description + target) | Human intent: env/product, algorithm, target. Lead Agent reads this. Explicit `use_case: <module>` / `--use-case <module>` markers bind the product without a separate field. |
| **Recipe** | Disk YAML / DB record | Known-good **training knobs** for a worker: `task_type`, adapter paths, LoRA, `finetune_dir` / `python_bin` / `astra_pkg_root`, epochs, ceilings. Optional `dataset_id`/`dataset_rev`, `eval_suite`/`suite_rev`, multi-`stages`. Does **not** own the product plugin name. Astra `recipes/` is **platform-only** (Snake/Tetris/2048/Rubik/MinAtar/…); product packs (e.g. Ensemble `astra_recipes/`) are discovered via `ASTRA_PRODUCT_RECIPES=use_case:/path` after the platform dir. |
| **`task_type`** | Create body, recipe, or inferred from goal keywords | Worker key (`rl`, `dpo`, `grpo`, …) → sandbox / hard preflight (blocks reachable missing remote packages with `./scripts/sync_mini_pkg.sh` hint) / which facade CLI. |
| **`use_case` (product)** | Bound at **create** → `plan.hyperparameters.use_case` → baked `--use-case` | Importable `UseCasePlugin` module (e.g. Ensemble → `ensemble`). See resolution order below. |
| **`dataset_id@rev`** | Recipe → plan stamp (AstraData) | Versioned fuel; create/preflight bind paths (e.g. HSTU ML-1M). |
| **`suite_id@rev`** | Recipe `eval_suite`/`suite_rev` → plan stamp (AstraEval) | Authoritative score + ceiling; FailSlice → optional `focus_cases`. |
| **`current_plan`** | Seeded at create when a recipe is present; refreshed by Lead Agent / stages | What the loop executes: recipe name, algorithm, hyperparameters, stages, Data/Eval axes. |
| **Target metric** | Create override → **suite ceiling** when suite stamped, else recipe `target_metric` / `metric_ceiling` → parsed from goal | Completion requires every declared key. Lower-is-better keys include `eval_loss`, `brier`, `ece`, and `nll`. |

```mermaid
flowchart LR
  GoalBar[Command_Center_goal_bar]
  Dispatch[Recipes_Dispatch]
  Create[MissionCreate]
  Prep["prepare_mission_params (recipe task_type + HPs)"]
  Mission[Mission_row_DB]
  Run[POST_agent_missions_run]
  Loop[LoopStateMachine]
  Preflight{"Preflight fatal failure?"}
  Abort["FAILED (preflight_failed)"]
  PlanMode{"Recipe single-stage finetune iter 0?"}
  Bypass["_apply_finetune_recipe_plan (bypass Lead HP invention)"]
  LeadPlan["Lead Agent + Critic"]
  Codegen[CodeGenerator_plus_Sandbox]
  Host[train_host_local_or_Mini]

  GoalBar -->|"goal_plus_task_type"| Create
  Dispatch -->|"recipe_use_case_auto_start"| Create
  Create --> Prep --> Mission
  GoalBar -->|"then_run"| Run
  Mission --> Run
  Dispatch -->|"auto_start"| Loop
  Run --> Loop
  Loop --> Preflight
  Preflight -->|"yes"| Abort
  Preflight -->|"no"| PlanMode
  PlanMode -->|"yes"| Bypass --> Codegen
  PlanMode -->|"no"| LeadPlan --> Codegen
  Codegen --> Host
```

### 3.2. Two ways to start

**A. Goal-first (Command Center)**  
User types a prompt (and optional algorithm dropdown). When no recipe is attached, the backend infers `task_type` from keywords (provenance- and model-name-aware so strings like `DeepSeek-R1-Distill-*` or `"after distill"` do not misroute GRPO/DPO into `distill`), and the Lead Agent chooses algorithm / `task_type` and may warm-start knobs from a close recipe-library match. When recipe is still omitted but `use_case` is bound, the default recipe stem is `{use_case}_{task}_v1` (e.g. `ensemble` + `dpo` → `ensemble_dpo_v1`); `distill` has no silent default (multiple product variants). Stem resolution walks `settings.recipes_path` then `ASTRA_PRODUCT_RECIPES` packs. For product fine-tunes, name the product in the prompt or write `use_case: <module>` so the plugin is bound before codegen.

**B. Recipe-first (one-click dispatch)**  
`dispatch` builds `MissionCreate(recipe=…, goal?=…, use_case?=…)`. The recipe's `task_type` is authoritative over goal keywords. Goal text is canonicalized from the recipe description when omitted: **promote** missions append `to achieve <target_metric>`; **`path_verify` smokes** append a path-verify suffix only (no promote-style target clause). `current_plan` is seeded with the recipe name, `learner_id`/`gym_id`, and YAML `hyperparameters` (or stage-0 HPs for multi-stage `post-training`). Finetune recipes still need a product when they use a product plugin: pass `use_case` on the dispatch body, put a marker in `goal`, or let the Lead Agent set it when the goal names the product. Recipe YAML must not hardcode `use_case` as a training HP.

### 3.3. Product (`use_case`) resolution

Order used when baking the train wrapper:

1. **`MissionCreate.use_case`** (API / Recipes prompt / dispatch JSON) — **authoritative** when set
2. **Explicit marker in the goal** — `use_case: ensemble` or `--use-case ensemble`
3. **Lead Agent** — may set `hyperparameters.use_case` from the product named in the goal (e.g. “Ensemble routing” → `ensemble`); create/goal binding overwrites this before codegen; never accept `learner_id` values (`mlx_dpo`, …) as `use_case`
4. **`ASTRA_USE_CASE` env** — last-resort bare-CLI fallback only when `--use-case` was omitted; **not** the mission product binding

Recipe hyperparameters supply paths and LoRA settings; they are not the place to stamp the product module. Product recipe **files** live in the product pack (`ASTRA_PRODUCT_RECIPES`), not in Astra `recipes/`.

### 3.4. After create (same for A and B)

1. For recipe-dispatched single-stage finetunes on iteration 0 (`dpo`/`grpo`/`sft`/`cpt`/`rpt`/…, excluding multi-stage `post-training`), `_apply_finetune_recipe_plan` enforces the recipe's YAML HPs and `learner_id`/`gym_id` directly and skips Lead Agent HP invention; otherwise the Lead Agent plans and the Critic approves or revises the plan.
2. Codegen writes the sandbox script (canned facade for remote LM workers).
3. Autonomy gates may pause for execute-code approval.
4. Sandbox trains; telemetry streams to the HUD.
5. When `suite_id@rev` is stamped, AstraEval suite-gates the checkpoint (primary metric + FailSlice into AstraData); otherwise the loop scores against the goal / recipe metric.
6. Loop pivots, completes, or stalls. Ensemble follow-ons may inject `focus_cases` from the latest FailSlice (same suite). Successful **RL** (and similar) runs may crystallize a recipe into the platform `recipes/` dir, or into the product pack when `plan.hyperparameters.use_case` maps to `ASTRA_PRODUCT_RECIPES`; fine-tune-remote types do not auto-crystallize.
7. Registry and model page pick up the checkpoint: Gym → play + fixed-seed tournament (`astraeval.tournament_seed`); LoRA → Mini infer playground + metric-ranked `routing` / `nlp` arenas; HSTU / LSTM / retrieval / ML / prompt → inspect panel with held-out suite metrics.

---

## 4. Security and autonomy

One gate is live: **execute code**. A static pass auto-approves localhost telemetry and blocks obvious danger; ambiguous scripts go to an LLM classifier, then a human if needed. Resource and deploy approval gates are schema-only today (not enforced in the loop).

| Mode | Execute-code gate |
|---|---|
| **Guided** | Always a human decision (UI approve or explicit auto-approve click). |
| **Supervised** (default) | Classifier may auto-approve; otherwise wait. |
| **Full autonomy** | No gate; script runs. |

The HUD shows loop status, metric gap, pivot history, and the approval queue.

---

## 5. Runtime

**Persistent.** FastAPI process, asyncio mission loops, SQLite (or Postgres), Chroma sidecar, `data/` volume for weights and logs.

**Transient.** One sandbox per training iteration (subprocess, SSH, or container). The model manager keeps LLM and trainer from fighting over unified memory.

**Recovery.** On boot, running/planning/evaluating missions are inspected via `SandboxManager.recover()`:

- **Live sandbox** (`reattached`) — reattach and poll in place (`loop.run(..., resume_existing_sandbox=True)`). SSH `remote_pid` uses the same fail-safe as `SSHSandbox.is_alive`: only an explicit remote `dead` counts as gone.
- **Host unreachable** (`unreachable`) — SSH timeout / no route / empty probe. Status and `remote_pid` are **left alone** (with boot retries); the mission is **not** forced to `PENDING`. Resume manually when the Mini is reachable.
- **Dead sandbox** (`dead`) — reset to `PENDING` and relaunch.

Relaunch warm-start is **not** always `Mission.last_checkpoint_path`. That tip advances only on a **strict metric beat** (promote/quality chain). Mid-run saves (e.g. GRPO `0000040_adapters.safetensors`) update a separate plan **resume cursor** (`resume_adapter` / `resume_step` / `resume_ckpt_step` / `resume_save_dir` / `resume_checkpoint_file` in [`backend/loop/resume_cursor.py`](../backend/loop/resume_cursor.py)). Same-stage mid-run relaunch warm-starts directly from the exact numbered `resume_checkpoint_file` via `select_warm_start_adapter` (zero-copy, works identically over SSH on Mini without mutating `best/`), passes `resume_iters` through `_resolve_hyperparams` so recipe-locked workers honor remaining iterations, preserves existing `best/adapters.safetensors` at step 0 via `lora_io.should_seed_best_at_baseline` + `best_score.json`, and offsets `save_checkpoint` steps via `lora_io.next_checkpoint_step_offset` so resumes write `0000060`/`0000080` instead of overwriting prior mid-saves. After a successful sandbox exit, step / total / mid-save pointer are cleared (tip `resume_adapter` kept for the next pivot); stage advance clears the whole cursor.

Shutdown terminates the sandbox so the next process does not inherit an orphan. Telemetry back-fills the HUD after a reconnect.

Interactive API: `http://localhost:8200/docs`.
