# Astra Improvement Ideas

Proposed enhancements, architectural upgrades, and future directions for the astra system.

Living doc for **unimplemented** future work only — shipped items live in
[IMPLEMENT.md](IMPLEMENT.md). Capability matrix for learner runtimes: Cursor canvas
`canvases/astrarl-vs-peers.canvas.tsx` (revisited 2026-12-09). Platform
contracts: [DESIGN.md](DESIGN.md) §2.4–§2.6; detail in [IMPLEMENT.md](IMPLEMENT.md#platform-and-product-contracts).

---

## AstraRL vs verl / NeMo-RL / peers

### Category mismatch (keep this framing)

AstraRL is a **gym-coupled learner runtime** inside ASTRA’s mission loop (Apple
MLX + SB3), not a cluster LLM-RL engine. **verl**, **NeMo-RL**, and **OpenRLHF**
are full distributed post-training systems (Ray / HybridFlow, vLLM/SGLang,
Megatron/FSDP/DeepSpeed). **TRL** is a trainer library. Comparing feature counts
without that split misleads; improvements below target the learner runtime and
its seam into the Orchestrator — not a Ray rewrite of `astrarl/`.

Offline LM (DPO/SFT/distill/RFT/STaR/RLCD) belongs in **AstraTune**, and
continued pre-training (CPT/RPT) belongs in **AstraPreTrain**, not AstraRL
([DESIGN.md](DESIGN.md) §2.5–§2.6). Products bind via **`astra_plugin.UseCasePlugin`**
at mission create — not recipe HP. Already-shipped runtime, flywheel, and
pre-training milestones are tracked in [IMPLEMENT.md](IMPLEMENT.md).

### Open gaps (ranked)

**P0 — async & multi-prompt latency.** Peers overlap generation with training
(NeMo-RL’s async subsystem; verl experimental; OpenRLHF). `grpo` / `agrpo` on
Mini still collect one prompt group at a time and block generation while LoRA
backward runs. **Unimplemented wins (single-machine first, no Ray required):**
- Pack `prompts_per_step × K` completions into a single batched rollout pass when
  `prompts_per_step > 1`.
- Overlap next-group generation with the current step’s LoRA backward/optimizer
  update (or async rollout worker feeding a bounded queue).

**P0 — agentic / multi-turn fidelity & G-RFT synthesis.** Peers race on TITO, R3,
prefix reuse, and server-owned tokenization. `agrpo` still lacks token-accurate
credit for long tool traces. For offline multi-turn synthesis, **G-RFT**
(arXiv:2612.14636 — cross-trajectory fact graph + advantage-weighted action
entropy + frozen-generator prefix continuation before offline SFT; ~1.9× verified
trajectories at matched cost, Qwen3-8B 25.38→27.42, 14B 36.06→38.65) fits Mini
24 GB better than sync online `agrpo` because training stays offline SFT and the
frozen generator needs no token logprobs. **Remaining unimplemented work** (on top
of the shipped `astradata/trajectories.py` + deterministic `astradata/grft.py`
prototype in [IMPLEMENT.md](IMPLEMENT.md)):
- Wire `train_grpo_traj` (`agrpo`) to emit the canonical trajectory JSONL schema
  and add token-accurate turn credit.
- Add an optional LLM semantic fact-extractor / state aligner for unstructured
  web-search observations (beyond deterministic structured tool facts).
- Add a live frozen-generator (`mlx` | `openai` rollout backend) G-RFT harvest
  runner + recipe feeding `AstraTune` SFT (`ce_loop` / `mlx_sft`) for long-horizon
  multi-step tool/search workflows (skip for single-turn routing/QU/RLCD).

**P1 — rollout depth.** `mlx|openai` is enough to A/B a remote vLLM URL; peers
colocate generation (weight sync, prefix cache, continuous batching). **Gap:**
adapter/weight hot-reload into the OpenAI-compat server; optional local
SGLang/vLLM only when on CUDA — not on Mini MLX.

**P1 — algorithm surface.** DAPO-lite is in; GSPO / RLOO / ReMax / CISPO / GDPO
multi-reward are not. Add only variants that move routing or `agrpo` metrics —
do not mirror verl’s full catalog.

**P1 — Nemotron open training data (`AstraData` fuel for PreTrain / SFT / RLVR).**
NVIDIA’s 72 public Hugging Face datasets (`nvidia/` namespace, Dec 10 —
`https://huggingface.co/blog/nvidia/open-data-behind-nemotron-models`) span
pretraining (`Nemotron-CC` 9.1T tokens in the 3 Ultra mix, `Nemotron-CC-Math`,
`Nemotron-Pretraining-Code`), post-training SFT (`Nemotron-Post-Training-Dataset`),
and 7 NeMo Gym RLVR blends (~338k verifiable prompts: ~25% instruction-following,
~75% math/coding/agentic tool use). **Unimplemented wins (bounded slices only —
never mirror full multi-TB shards on MacBook/Mini):**
- Add bounded HF streaming/slice materializers in `astradata/` (`dataset_id@rev`,
  with `HF_TOKEN` support for gated subsets and `_hf_placeholder` hydration for
  raw NeMo Gym RL blends).
- Wire `Nemotron-CC-Math` / `Nemotron-Pretraining-Code` slices into
  `astradata/pretrain_corpus.py` as higher-signal `AstraPreTrain` (RPT / CPT)
  platform corpora beyond `rpt_gsm8k` and `cpt_wikitext`.
- Add a platform `mlx_grpo_generic` RLVR adapter + recipe over bounded
  `Nemotron-RL-*` slices (instruction-following / verifiable math & tool use)
  using `question` / `expected_answer` / verifier tags.
- Support optional general-capability replay mixing from bounded
  `Nemotron-Post-Training-Dataset` slices into `AstraTune` SFT runs to reduce
  catastrophic forgetting on 1B–12B LoRA adapters.

**P1 — Reward-weighted & capability-aware OPD (Nanbeige4.3-3B, Dec 9).**
Nanbeige4.3-3B (`https://huggingface.co/Nanbeige/Nanbeige4.3-3B`, 33B→3B
cross-model OPD between SFT and RL; self-reported 50.67 avg across 41
benchmarks / 67.85 SWE-bench Pro) demonstrates three concrete upgrades missing
from Astra’s current `mlx_opd` (`astrarl/train_opd.py`, `astrarl/opd_math.py`),
which today samples uniformly over cases and collapses teacher–student KL to a
single scalar sequence mean (`mean_reverse_kl`) plus an additive outcome term:
- **Capability-aware curation (`AstraData`):** pre-score/filter cases (and
  assistant-turn-sliced multi-turn histories from `astradata/trajectories.py`)
  to keep prompts where the larger teacher excels and the student struggles
  (plus failure-recovery / tool-error turns), dropping already-mastered easy
  cases and noisy unsolvable cases.
- **Dense token-level reward-weighted OPD (`astrarl/opd_math.py`):** replace
  sequence-mean reverse-KL with per-token reverse-KL advantages weighted by
  batch-normalized response-level reward / pairwise judge scores against cached
  teacher replies so gradient concentrates on error-prone student turns.
- **Assistant-turn history slicing (Mini 24 GB friendly):** condition fast
  single-turn student rollouts on curated multi-turn prefixes (and optionally
  mix thinking / non-thinking contexts) rather than rolling out full multi-turn
  agent episodes during OPD.

**P1 — OPD / STaR thinking-collapse & context-trust guards (arXiv:2612.17319).**
*On-Policy Self Distillation As Automatisation* (Green et al., Dec 2026 —
`https://arxiv.org/abs/2612.17319v1`) shows that privileged-context OPSD causes
practice-driven **thinking collapse** (strongest when the privileged context is
the model’s own rollout), with accuracy degradation growing with task difficulty,
transferring out of domain, and making students inherit blind context trust
(procedural context reliance / adversarial-context vulnerability). Astra’s
current `mlx_opd` (`astrarl/train_opd.py`) is cross-model OPD (frozen teacher on
the same prompt, not privileged-context self-distillation), while `star` uses
hinted rationalization offline — neither currently monitors CoT collapse or
context over-trust. **Unimplemented safeguards:**
- Track mean completion / `<think>` token length per step across `mlx_opd`,
  `mlx_rpt`, and `mlx_grpo_*` and surface a warning / collapse guard when
  reasoning length plummets relative to baseline.
- Add a difficulty-stratified and adversarial/misleading-context robustness slice
  to `AstraEval` so distillation (`opd` / `distill` / `star`) regressions on hard
  or OOD/untrusted-context prompts are caught before promotion.
- If single-model OPSD is ever added for Mini 24 GB memory savings, prohibit
  feeding the model’s own rollouts as privileged context and require a
  hard-difficulty + context-robustness eval gate.

**P1 — experiment parity & pre-training eval suites.** Runs still lack a
self-contained reproducibility manifest and formal `AstraEval` suites for
CPT/RPT. **Unimplemented wins:**
- Emit a per-run `experiment_manifest.json` (git SHA, resolved recipe/HP,
  `dataset_id@rev`, `eval_suite@rev`, warm-start adapter lineage, step-metrics
  summary) so Mini runs compare cleanly to published DAPO/GRPO baselines and
  regressions bisect cleanly.
- Add formal `AstraEval` suites for continued pre-training (`cpt_perplexity` on
  fixed held-out shards + `rpt_prefix` suite registration beyond stdout regexes).

**P2 — scale path.** No FSDP / Megatron / multi-GPU story (intentional for
Apple-first). If cloud NVIDIA is adopted: wrap **verl** or **NeMo-RL** as a
remote `learner_id` (e.g. `cuda_grpo_verl`) with checkpoint sync — same SSH
pattern as Mini — do **not** reimplement HybridFlow inside `astrarl/`.

### What not to copy

- Don’t turn `astrarl/` into a Ray cluster for LLM RL — that fights the
  Orchestrator and the Apple path. (Ray for **RL mission concurrency** across
  LAN nodes is a separate idea below.)
- Don’t pull offline DPO/SFT back into AstraRL.
- Don’t chase 100B+ Megatron until a `cuda_*` remote learner exists.
- Don’t adopt privileged-context self-rollout OPSD (arXiv:2612.17319) as a drop-in
  replacement for GRPO or cross-model `mlx_opd` — self-rollout privileged context
  drives thinking collapse, hard-task/OOD degradation, and inherited context
  over-trust.
- Do keep Gym×RL + `astra_plugin` — clearer than most peers’ env story.

### Suggested roadmap (unimplemented)

| Horizon | Work | Borrow from |
|---|---|---|
| **Next** | Multi-prompt packed rollout (`prompts_per_step × K`) + async group overlap with LoRA backward on Mini | Async GRPO / continuous batching |
| **Next** | Live frozen-generator G-RFT harvest runner + recipe feeding `AstraTune` SFT; optional LLM semantic fact aligner; `agrpo` canonical trajectory emit + token-accurate turn credit | G-RFT (arXiv:2612.14636); NeMo-Gym / TITO |
| **Next** | Bounded `AstraData` materializers (`HF_TOKEN` + `_hf_placeholder` hydration) for NVIDIA Nemotron open datasets (`Nemotron-CC-Math` RPT/CPT, `Nemotron-RL-*` RLVR for `mlx_grpo_generic`, `Nemotron-Post-Training` SFT replay mix) | NVIDIA Nemotron open data / NeMo Gym |
| **Next** | Capability-aware teacher-excels/student-struggles curation + per-token reward-weighted OPD + assistant-turn history slicing in `astrarl/train_opd.py` & `opd_math.py` | Nanbeige4.3-3B reward-weighted OPD |
| **Next** | Thinking-length telemetry + collapse guard across `mlx_opd`/`mlx_rpt`/GRPO and difficulty + misleading-context robustness slice in `AstraEval` | OPSD Automatisation (arXiv:2612.17319) |
| **Next** | Per-run `experiment_manifest.json` reproducibility dump + formal `AstraEval` `cpt_perplexity` / `rpt_prefix` suites | Hydra experiment manifests |
| **Later** | Optional `cuda_grpo_verl` remote worker; optional Ray/multi-SSH RL scheduler | verl as engine, ASTRA as orchestrator |

---

## Ray Multi-Node Training Cluster

Scoped to **LAN scheduling of classic env-RL sandboxes** across MacBook + Mini.
This is **not** “adopt verl/NeMo-RL’s Ray stack for LLM GRPO” — that belongs under
[AstraRL vs peers](#astrarl-vs-verl-nemo-rl-peers) (`cuda_grpo_verl`).
Do not conflate the two.

### What is Ray

Ray is an open-source distributed computing framework for Python-first ML
workloads: a shared task queue, object store, and resource scheduler over a LAN
(no Kubernetes required).

Relevant pieces:

- **Ray Core** — `@ray.remote` tasks scheduled onto free nodes. Candidate API for
  a future `RaySandbox` that runs RL `train.py` where capacity exists.
- **Ray Dashboard** — cluster UI (port 8265): nodes, CPU/memory, tasks, logs.
- **Ray Tune** — optional later: multi-trial HP search across nodes (today’s
  `PivotEngine` is sequential, one adjustment per mission iteration).
- **Ray Serve** — out of scope (inference serving).

### Motivation (accurate as of 2026-12)

**What already works without Ray**

| Path | Today |
|---|---|
| Orchestrator | MacBook FastAPI + mission loops (`_running_tasks` is multi-mission; loops can overlap) |
| Classic env RL (`rl`, local `embed`/`rerank`/`hstu`/`ml`, …) | Default backend `_detect_backend()` → `subprocess` on Apple Silicon, else `container`. **Does not** follow `sandbox_host`. |
| Remote LM / gym-coupled LM / pretrain workers | Forced `SSHSandbox` to `settings.sandbox_host` (Mini) for `_FINETUNE_REMOTE_TASK_TYPES`: `dpo`, `grpo`, `agrpo`, `distill`, `rft`, `opd`, `rlcd`, `prompt`, `sft`, `post-training`, `star`, `rpt`, `cpt`. No local fallback if host unset. |
| Mini layout | Triad: `~/astra-pkg` (editable astragym/astrarl/astratune/astrapretrain/astra_plugin/astradata/astraeval), `~/finetune` (workspace + product plugin), `~/finetune-env` (MLX Python). Not a full Orchestrator/HUD/DB checkout. |
| Telemetry | Sandboxes POST to `settings.telemetry_host` (default `macbook.local:8200`). |

**Real gap Ray would address**

There is still **no least-loaded node scheduler for classic RL**. All remote LM
work goes to one static `sandbox_host`. A second LAN machine can sit idle while
the MacBook runs a heavy SB3 mission, because nothing picks “run this `rl`
sandbox over there.” Ray (or a lighter round-robin across N SSH hosts) would
fill that hole **without** changing planning / eval / manifest.

Weigh Ray against: extend `SSHSandbox` to round-robin N configured RL hosts —
most of the concurrency benefit, no new dependency.

### Environment prerequisites (re-checked 2026-12-09 — still not done)

- **`ray` is not installed** in Astra’s MacBook `.venv` or Mini `~/finetune-env`.
- **Mini does not need the Orchestrator repo** for today’s SSH LM path (triad
  above). Free-scheduled **RL** via Ray is different: the worker must run
  SB3/gym scripts that assume `settings.data_path` / mission dirs — either NFS /
  rsync of `data/missions/`, a fuller tree on the worker, or a self-contained
  `ray.remote` payload.
- Mission checkpoints for RL still live under Orchestrator
  `data/missions/<id>/`; SSH LM adapters live under Mini `finetune_dir/adapters/`
  and sync back via `SSHSandbox` (not a live mount).

### Architecture (proposed)

```
MacBook Air (head)                    Mac Mini (worker)
┌──────────────────────────┐          ┌──────────────────────────┐
│ ray start --head         │◄────────►│ ray start --address=…    │
│ Astra Orchestrator       │   LAN    │ RL train.py sandboxes    │
│ lead + code MLX models   │          │ (optional)               │
│ local RL sandboxes       │          │                          │
│ SSH → Mini for LM types  │──────────│ astra-pkg + finetune-env │
└──────────────────────────┘          │ (unchanged LM path)      │
                                      └──────────────────────────┘
```

- **MacBook** — head: Orchestrator, lead/code MLX, local RL, and SSH dispatch of
  LM workers to Mini (existing).
- **Mini** — already the LM train host; under this proposal, also a Ray worker
  for **classic RL** when the MacBook is saturated.
- Ray dashboard: `http://macbook.local:8265` (if head runs there).

### How it would work

```bash
# MacBook (head)
ray start --head --port=6379

# Mac Mini (worker) — only needed for Ray-scheduled RL, not for today's SSH LM
ray start --address=macbook.local:6379
```

```python
@ray.remote(num_cpus=4)
def run_training(mission_id, script_path):
    subprocess.run(["python", script_path])
```

Scheduler places the task on a free node. LM task types keep today’s forced SSH
path; Ray must not steal `dpo`/`grpo`/… away from the Mini triad.

### What would change

| Component | Current (2026-12) | With Ray (proposed) |
|---|---|---|
| Default backend | Darwin arm64 → `subprocess`; else `container`. `_detect_backend()` **ignores** `sandbox_host`. | Add opt-in `ray` backend for **RL only** |
| Remote LM types | Forced `backend="ssh"` + `settings.sandbox_host` | **Unchanged** — still Mini SSH / facades |
| `sandbox_host` | Mini hostname for remote LM only | Still LM-only; do not reuse as Ray default |
| Lead/code MLX | MacBook | MacBook |
| Telemetry | POST `telemetry_host` | Same |
| RL placement | Always local default (or explicit backend) | Schedule onto least-loaded Ray node |

There is **no** `ASTRA_SANDBOX_BACKEND` setting today. Backends are selected in
`SandboxManager.launch()` (`ssh` forced for remote types, else
`backend or default_backend` ∈ {`subprocess`, `container`}). A Ray path needs a
**new** opt-in (env or settings flag), not overload of `sandbox_host`.

### Implementation plan

1. Install `ray` in MacBook `.venv` and, if Mini is an RL worker, `~/finetune-env`
   (or a separate RL venv with gym/SB3 — Mini’s finetune-env is MLX-centric).
2. Add `backend/sandbox/ray_sandbox.py` implementing the same contract as
   `SubprocessSandbox` / `SSHSandbox` (`launch`, `terminate`, log tail, exit).
3. Add an explicit opt-in (e.g. `ASTRA_SANDBOX_BACKEND=ray` or
   `settings.sandbox_backend`) — default stays `subprocess` on Apple Silicon.
4. Wire `SandboxManager`: only offer Ray for non-remote task types; keep
   `_FINETUNE_REMOTE_TASK_TYPES` → SSH. Never treat non-empty `sandbox_host` as
   “default everything to Ray/SSH” (Phase 25 invariant).
5. Share `data/missions/` for RL (NFS or rsync-before-launch). Today’s
   `SSHSandbox` rsyncs logs/checkpoints **on exit**; live pivot files
   (`best_score.txt`, etc.) need a consistent view if the state machine stays
   on the MacBook while the sandbox writes on Mini.
6. Map cancel: local `SIGTERM`→`SIGKILL` vs `ray.cancel` — implement
   `RaySandbox.terminate()` explicitly (see Phase 24 SSH parity).
7. Telemetry already targets `telemetry_host` — no change if workers can reach
   the MacBook.
8. Integration test: plateau / best-score detection with sandbox on Mini and
   loop on MacBook before trusting cross-node pivots.

### Practical result (if shipped)

- Classic RL can use idle LAN capacity; MacBook stays Orchestrator + planner.
- Remote LM missions stay on Mini via existing SSH + `astrarl`/`astratune`/`astrapretrain`
  facades — Ray does not replace that path.
- Planning / eval / manifest loop unchanged; only sandbox placement changes.
- Fault tolerance: Ray can requeue RL tasks if a worker drops (design goal;
  must be verified).
