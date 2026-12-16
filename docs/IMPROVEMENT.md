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

Priority below is **Now → Next → Later**. Decision-model recipe gates
(Brier / ECE / NLL, frozen splits, temperature, stress slices) and the
canonical SFT / CPT / DPO promote contract have landed; remaining work
starts at Next.

**Next — Decision-model data + proper-scoring depth (still Mini Gemma).** Soft labels
(outcome frequencies / annotator distributions) where sources have them;
permutation and clone-invariance rows; optional CE SFT **before** Brier/log
RLCD; RPS on ordinal `score`; KL to the SFT checkpoint (`kl_beta` is unused
while `empty_rationale` forces stage 1). Optional 50/50 weight soup of SFT
vs proper-scored adapters if held-out ECE improves without an accuracy hit.
CPT stays **skipped** for this general mix.

**Later — encoder / Nemotron Decision.** Current readout is a **causal**
Gemma LM scoring option strings after `Answer: `, not a bidirectional
mask-token head. A Nemotron 3.5 Decision 8B (or Sage-style encoder) path is
CUDA/NIM, frozen decision head, LoRA SFT only, and still needs ECE — see
the Nemotron candidate note below. Do not put 8.49B BF16 on Mini as the
first step. Serving monitor + production soft-label flywheel stay Ensemble
product work after the recipe gates exist.

**Next — Canonical stack depth (still Mini LoRA).** In order:

1. **LoRA soup / two-run averaging** (`lora_io` has apply / warm-start /
   save, not interpolate). Completes the default pipeline’s merge box.
   Teacher-only vs recipient-only eval strata; keep same-size mature peer
   OPD off. See the arithmetic note below.
2. **Multi-round RFT / STaR inside one mission.** Both trainers harvest
   once, then SFT. `iters` is the SFT budget, not a self-improve loop.
   Iteration today is mission chaining. Add harvest → SFT → re-harvest
   with a plateau stop (no new survivors / no held-out gain).
3. **Platform-own distill / RFT / STaR loops.** SFT, DPO, RLCD, GRPO, OPD,
   CPT own `run_*`. Distill / RFT / STaR still call
   `plugin.get_runner(...)`. Move the harvest + CE loop into AstraTune so
   product plugins supply oracles only.
4. **Optional conductor stages.** CPT-if-needed before SFT; RFT or STaR as
   an alternate to DPO; GRPO last. Do not force every stage.
5. **Planner catalog nits.** Lead planning task-type enum omits `star`;
   catalog lists DPO under “Reinforcement fine-tuning” even though the
   optimizer never sees live rollouts.
6. **Optional LoRA-scale retraction** after the capability slice drops
   (WiSE-FT analog). Do not copy Full-FT α=0.8 onto LoRA without a Mini
   check. Last-layer geometry probe stays later.

**Later — Canonical stack (do not start here).** Weight editing /
activation steering. Full-parameter CPT of the Mini base. GRPO catalog
expansion (GSPO / RLOO) only after the gates and soup exist. Nemotron
Decision encoder stays on the decision Later row, not this stack.

**P1 — rollout depth.** `mlx|openai` is enough to A/B a remote vLLM URL; peers
colocate generation (weight sync, prefix cache, continuous batching). **Gap:**
adapter/weight hot-reload into the OpenAI-compat server; optional local
SGLang/vLLM only when on CUDA — not on Mini MLX.

**Later — algorithm surface.** DAPO-lite is in; GSPO / RLOO / ReMax / CISPO / GDPO
multi-reward are not. Add only variants that move routing or `agrpo` metrics —
do not mirror verl’s full catalog. Rank after canonical-stack gates and soup.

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

**P1 — Nemotron scale-up & RLVR/replay integration.** Remaining work on top of
the bounded `astradata/nemotron.py` materializers: larger streamed shards,
built-in platform NeMo Gym RLVR verifier plugins for `mlx_grpo_generic` (so
`nemotron_rlvr_grpo_v1` runs without a custom `use_case` plugin), and automatic
SFT replay mixing ratios in AstraTune. That mix should be **gated**, not a
fixed ratio — see APEX below.

**P1 — OPSD self-rollout prohibition.** If single-model OPSD is ever added for
Mini 24 GB memory savings, prohibit feeding the model’s own rollouts as
privileged context and wire `robustness_context` as a mandatory promotion gate.

**P1 — Evaluation ruler (remaining depth).** Open items beyond Phase 152’s
criterion stamping and `path_verify` smoke gates: full three-layer
silver-standard product (programmatic facts → versioned silver → multi-family
agreement), `suite_rev` bumps when changing the promote bar, and
autocorrelation-robust GRPO inference beyond the pinned horizon note.

**Next — Recipient-aware post-train arithmetic (arXiv:2612.17722, Dec 10).**
*The Arithmetic of LLM Post-Training* (Qwen3 0.6B–8B, peer RLVR/OPD
lineages) shows that a transferred update is portable, but **direct addition**
helps early recipient checkpoints and degrades mature ones. After addition
turns harmful, equal-weight **adapter averaging** beats same-size peer
distillation by up to **7.9** pp and matches or exceeds TIES; a **larger**
teacher still makes OPD competitive. Equal-compute two-run soups beat one
full-length run in 24/28 comparisons. Astra has `mlx_opd`, GRPO, distill,
registry tournaments, and sequential SFT→DPO→GRPO conductor stages, but **no**
LoRA soup / TIES / recipient-maturity switch. **Gap:** (1) AstraTune/AstraRL
helper to average LoRA adapters from peer seeds (and optional TIES) when both
recipients are already mature; (2) do **not** default `mlx_opd` onto a mature
same-size peer — keep OPD for early recipients or Nanbeige-style larger
teachers; (3) AstraEval strata: teacher-only vs recipient-only case counts, not
only net `pass_rate`, when combining two post-train updates. Mini path is
adapter arithmetic on `lora_io`, not full-parameter merging.

**Next — Off-policy SFT capability survival (arXiv:2612.17909, Dec 11).**
*Manifold Recrystallization* (Qwen2.5 / Phi-3.5 / Llama-3.1, 0.5B–8B, clean
Alpaca-style SFT) reports an abrupt late-layer rotation of **41–61°**. Below
**~58°** GSM8K can hold while **safety** erodes; beyond **~60°** reasoning
collapses. Target NLL can fall monotonically while a linear weight path stays
flat; retracting full-FT weights to **α=0.8** recovers up to **50** safety
points at **&lt;0.01** NLL. An eight-prompt probe warns ~1,500 samples before
collapse. **Caveat for Astra:** the primary regime is **full-parameter** SFT;
Mini is **LoRA**, and the same paper finds LoRA *frustration* (math collapse
at matched NLL), not a free forget-less default. SFT / CPT now require
`robustness_context` (or Ensemble routing `bare_eval`) not to drop vs the
run baseline. No refusal slice exists yet. (2) optional LoRA-scale retraction
(WiSE-FT analog) after SFT when that slice drops is **Next**; (3) later, a
small last-layer probe on Mini MLX — not a CUDA geometry dashboard. Do not
treat the paper’s α=0.8 Full-FT number as a LoRA hyperparameter without a
Mini check.

**Next — Typed-decision order bias (arXiv:2612.17597, Dec 10).**
*EfficientJev* is data-free inference, not a new trainer: **Binary Balanced**
layouts cancel option-order bias with **O(log K)** prefills, no post-training
or dataset calibration. Across 16 models / 18 benchmarks it matches or beats
Cyclic on 15/16 models at **1.3–3.8×** lower latency. **No ECE is reported**
(accuracy + latency only). Astra/Ensemble already ships RLCD with strictly
proper **Brier** / log scores and Noul/Choice/Score `decision_prompt`; Choice
prompts list options as unordered bullets and live readout is a single prefill.
**Gap:** (1) live Ensemble RLCD Choice/Score should average Binary Balanced
layouts (or at least report order-flip accuracy) — this is a product readout
change, with Astra documenting the contract; (2) optional RLCD **train-time**
option permutation as an *orthogonal* hedge — paper appendix: post-training
still leaves order bias, especially OOD. Eval-only permutation / clone / sink
slices already run; they are diagnostics, not the mission gate.
Do **not** port the paper’s CUDA FlashAttention PSI / SGLang kernel onto Mini
MLX; layouts first.

**Later — Nemotron 3.5 Decision 8B as a calibrated-decision candidate (NVIDIA, Dec 15).**
Launch weights are real and downloadable: **8.49B** bidirectional Ministral 3
encoder, **128K** context, **OpenMDW 1.1**, BF16 / NVFP4 on Hugging Face
(`nvidia/NVIDIA-Nemotron-3.5-Decision-8B-*`). The model reads state + typed
questions (choice / noul / score — same primitives as Astra RLCD) and returns
option probabilities in one pass. Launch blog and index scores are
**accuracy / index / latency**: ~**18 ms** median on RTX PRO 6000; AA Decision
Index **66**. Component **Brier** lives on the model card / Artificial Analysis
(**0.04–0.27**). Launch materials omit **ECE**, **NLL**, and a calibration
curve, while NeMo AutoModel already reports accuracy, NLL, Brier, and ECE
overall and per slice — so the omission is a reporting choice, not a missing
metric. Model card: “Confidence is not a calibrated probability of correctness.”
Public bars that *do* publish calibration remain unanswered on this checkpoint:
Mesa-P1 held-out **ECE 0.0121** (7,680 decisions) and aiXdecision-4B SWE
Decision Bench **ECE 2.03%** / NLL **0.2181** / Brier **0.1173** — different
sets, so they are not a head-to-head fail, but Nemotron has not published
equivalent ECE. Partner post-train deltas are real and **accuracy-only**:
Plurai page@1 **37.6% → 52.3%**; Docusign LoRA F1 **~66% → 82%**. AutoModel
post-train surface: **SFT only** (RL is documented for CLM/Clef, not this
recipe); LoRA or encoder blocks train; **embeddings and the decision head stay
frozen**. **Gap:** (1) do not promote Nemotron Decision on accuracy/latency
alone — a promote report still needs published ECE / NLL beside Brier
before Ensemble routing can swap `:8082`; (2) Mini path is
**not** gemma-3-1b MLX — BF16 wants ~17 GB weights + overhead; NVFP4 is
Blackwell; treat as CUDA / NIM / llama.cpp remote, like Inkling; (3) if
AstraTune ever wraps it, keep the frozen head and require calibration metrics
after LoRA SFT; do not invent GRPO for this checkpoint until AutoModel (or a
local recipe) actually supports it. Existing `nemotron_*` AstraData fuel is a
different Nemotron family and does not substitute for this decision encoder.

**P1 — Online task rewrite for agentic RL (arXiv:2612.21970, Dec 14).**
*ArtRL* rewrites a training task when every rollout fails or every rollout
passes: a coding agent edits instruction, environment, reference solution, and
verifier from the traces; a second agent writes the verifier without seeing the
solution; refresh is async (zero extra wall-clock in their stack). Qwen3.5-9B
Terminal-Bench 2.1: **22.2% → 40.2%** vs **31.0%** fixed-task RL. Astra today
**drops** flat GRPO groups (`--dynamic-sample-retries` / DAPO-lite) and
`focus_cases` from FailSlice; it does not mutate the task. **Gap:** on
`agrpo` / routing / generic GRPO, all-fail → easier scaffold or hint; all-pass
→ harder requirement; keep the oracle/verifier **decoupled** from the rewrite.
Do **not** stand up Terminal-Bench coding agents on Mini 24 GB as a first
step — start with JSONL cases Astra already grades.

**P1 — Needs-driven synthesis + OPD (arXiv:2612.20551, Dec 13).**
*SENS* after one cold-start RL update clones a post-RL teacher and synthesizes
problems where teacher–student token KL is largest, then OPD, then GRPO again.
Qwen3-4B, nine closed-interpreter rounds: six-bench math average **+24.28 pp
to 68.05%**, AIME2024 **28.96% → 60.42%**. Paper setup is **full-parameter**
GRPO on 8×A100, not Mini LoRA. Astra already has `mlx_opd`, STaR, RFT, and
G-RFT harvest. **Gap:** synthesize (or G-RFT-mutate) prompts at the live
teacher–student divergence, then distill — not another static JSONL bank.
Keep same-architecture teachers; do not treat SENS as a license for
privileged-context self-rollout OPSD (already forbidden above).

**P1 — Gate off-policy SFT into GRPO (arXiv:2612.19853, Dec 12).**
*APEX* compares sequence perplexity of on-policy rollouts vs candidate expert
traces (Student’s \(t\)-test). Compatible expert samples can join the GRPO
group when rollouts all fail; high-shift samples stay out of the RL loss and
get a decaying SFT term instead. Reported **+7.10** pass@1 vs SFT-then-RL on
six math benches and **+15.50** on three general reasoning benches (Qwen2.5-Math
1.5B/7B and Llama in the paper). Astra already plans SFT replay ratios; **gap:**
measure PPL shift before mixing `nemotron_sft_replay` / RFT survivors into
`mlx_grpo_*`, and do not dump incompatible expert traces into the group.

**P1 — Cross-attempt experiential RL (arXiv:2612.18128, Dec 11).**
*VEL* trains agents to distill experience after attempt \(t\) and rewards that
distill **only** by verified progress on attempt \(t+1\) (EGAR), not by the
next attempt’s binary success. Average **relative** lift \(p@1 \to p@3\) is
**49.3%** across MineSweeper, Sokoban, WebShop, ScienceWorld. Astra `agrpo`
scores one episode; G-RFT harvests prefixes across rollouts. **Gap:**
`MultiTurnAgentGym` / `agrpo` should support same-task retries with a
progress delta reward for the experience text. Do not credit distill tokens
with the next episode’s 0/1 success.

**P2 — Programmatic inference (IBM Research, Dec 14; not an arXiv paper).**
*ProgInf* trains a **LoRA generator** that compiles a request into a
self-verifying Python program; the **frozen base** executes model calls and
retries failed checks. Granite 4.1 instruction-following: **+4.7** at 3B and
**+5.3** at 8B vs direct answering; ProgInf-3B **42.1** vs direct 8B **41.0**.
Depends on Mellea + a resource-limited sandbox. This is an **inference**
recipe, closer to Ensemble agent harness than to Astra GRPO. **Gap:** optional
product/runtime path (codegen + check + repair), not a Mini training default.
Do not treat IFEval-style gains as routing or GSM8K promote evidence.

**P1 — Inkling 2 Mini Base as CUDA/Tinker post-train research base (Dec 11).**
Thinking Machines Lab’s `thinkingmachines/Inkling-2-Mini-Base`
(https://huggingface.co/thinkingmachines/Inkling-2-Mini-Base, Apache 2.0) is a
**pre-assistant** multimodal looped MoE checkpoint (26.4B total / 5.4B active;
middle 12 of 24 layers run 3× shared weights; 8-of-128 experts; up to 512K
context; ~20GB NVFP4+MXFP8). Intended for character / midtrain / post-train
research, not chat OOTB; LoRA + raw `/v1/completions` on **Tinker**
(`thinkingmachines/Inkling-2-Mini-Base`, `:peft:262144` for 256K train) with
`inkling2_role_colon` renderer (text-only roles; no tools/images/thinking
effort on the base path). Self-host via SGLang/vLLM/HF needs **≥32GB VRAM**
(NVIDIA-first). **Gap:** not a Mini MLX drop-in — wire as a CUDA or Tinker
OpenAI-compat rollout / remote `learner_id` for controlled SFT→RL/OPD from a
clean base (pairs with ruler-sensitivity experiments and Nanbeige-style OPD),
not `mlx_community/*-4bit` recipes.

**P2 — scale path.** No FSDP / Megatron / multi-GPU story (intentional for
Apple-first). If cloud NVIDIA is adopted: wrap **verl** or **NeMo-RL** as a
remote `learner_id` (e.g. `cuda_grpo_verl`) with checkpoint sync — same SSH
pattern as Mini — do **not** reimplement HybridFlow inside `astrarl/`. Inkling
Base / Tinker is a candidate research substrate on that CUDA path, not a reason
to port looped MoE into MLX.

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
- Don’t treat a single eval strictness rung or an early GRPO reward window as
  ground truth (arXiv:2612.16742) — version the ruler and pre-specify horizons.
- Don’t expect Inkling 2 Mini Base (looped MoE, NVFP4/MXFP8) to replace Mini
  gemma/llama 4bit MLX smokes; keep it on Tinker/CUDA remote backends.
- Don’t **add** a peer RLVR/OPD update onto a mature same-size recipient
  (arXiv:2612.17722) — once addition turns harmful, prefer weight averaging
  over same-size peer distillation; keep OPD for early recipients or a
  clearly larger teacher.
- Don’t treat falling SFT/CPT NLL as capability survival (arXiv:2612.17909);
  don’t assume Mini LoRA is the safer forget-less default under long
  off-policy style mismatch; don’t copy Full-FT α=0.8 retraction onto LoRA
  without a Mini probe.
- Don’t treat EfficientJev accuracy as calibration (arXiv:2612.17597 reports
  no ECE); don’t port its CUDA PSI kernel onto Mini MLX as a first step.
- Don’t treat DAPO-lite’s skip-flat-groups as a curriculum (arXiv:2612.21970);
  rewrite or scaffold the task instead of only dropping it. Don’t run
  Terminal-Bench ArtRL coding agents on Mini as the first implementation.
- Don’t copy SENS full-parameter 4B GRPO / 8×A100 numbers onto Mini LoRA
  (arXiv:2612.20551); don’t use SENS as privileged-context OPSD.
- Don’t mix off-policy expert SFT into GRPO without a PPL compatibility gate
  (arXiv:2612.19853).
- Don’t reward VEL-style experience distill with the next attempt’s binary
  success (arXiv:2612.18128); use measured progress delta.
- Don’t fold ProgInf (IBM HF demo, Dec 14) into AstraRL — it is a LoRA
  program-generator + frozen-base executor, not a GRPO learner.
- Don’t promote Nemotron 3.5 Decision 8B on Decision Index, accuracy, or
  ~18 ms latency without ECE / NLL / calibration curves; don’t treat AA
  component Brier as a full calibration report; don’t expect Mini MLX
  gemma smokes to host 8.49B BF16; don’t GRPO a checkpoint whose public
  post-train recipe is SFT-only with a frozen head.
- Don’t promote Ensemble RLCD adapters on contaminated held-out
  `pass_rate`; mission complete is post-temperature test Brier + ECE + NLL,
  and product `:8082` swap stays Choice A/B + hermetic. Don’t skip a frozen
  calibration split; don’t treat causal Gemma option-string readout as a
  bidirectional decision head.
- Don’t treat SFT/RFT/STaR `iters` as multi-round self-improve; don’t
  rank DPO as live RL; don’t confuse `rpt_reasoning_v1` with
  GSM8K GRPO; don’t start weight editing before a soup worker exists.
- Do keep Gym×RL + `astra_plugin` — clearer than most peers’ env story.

### Suggested roadmap (unimplemented)

| Horizon | Work | Borrow from |
|---|---|---|
| **Next** | Soft labels, option-order/clone augmentation, CE SFT then Brier/log RLCD, RPS on Score, KL to SFT | Same workflow stages 1, 5, 6 |
| **Next** | LoRA soup / two-run averaging; multi-round RFT/STaR in one mission; platform-own distill/RFT/STaR `run_*`; optional CPT→SFT→(RFT\|DPO)→GRPO conductor; LoRA retraction after the capability slice drops | Canonical stack merge + iterative filter; arXiv:2612.17909 retraction |
| **Next** | Binary Balanced Choice/Score readout (product) | arXiv:2612.17597 *EfficientJev* |
| **Next** | Capability-aware teacher-excels/student-struggles curation + per-token reward-weighted OPD + assistant-turn history slicing in `astrarl/train_opd.py` & `opd_math.py` | Nanbeige4.3-3B reward-weighted OPD |
| **Next** | Three-layer silver-standard eval pipeline, `suite_rev` promotion-bar versioning, and autocorrelation-robust GRPO inference | arXiv:2612.16742 *When the Gain Is in the Ruler* |
| **Next** | Rewrite all-fail / all-pass GRPO tasks (scaffold or harden) with a decoupled verifier; do not only drop flat groups | arXiv:2612.21970 *ArtRL* |
| **Next** | PPL \(t\)-test gate before mixing SFT/RFT expert traces into GRPO | arXiv:2612.19853 *APEX* |
| **Next** | Same-task `agrpo` retries; reward experience distill by verified progress delta | arXiv:2612.18128 *VEL* |
| **Next** | Teacher-only vs recipient-only eval strata when souping; keep same-size peer OPD off mature recipients | arXiv:2612.17722 *Arithmetic of LLM Post-Training* |
| **Next** | OpenAI-compat adapter/weight hot-reload; optional CUDA SGLang/vLLM colocated gen | verl / NeMo-RL rollout engines |
| **Next** | Larger Nemotron streamed shards + richer RLVR verifiers + SFT replay mix ratios | NVIDIA Nemotron open data / NeMo Gym |
| **Next** | Synthesize OPD prompts at teacher–student KL after a GRPO teacher copy; then GRPO again | arXiv:2612.20551 *SENS* |
| **Next** | Tinker/CUDA remote post-train from Inkling-2-Mini-Base (LoRA + completions; role-colon renderer) | Thinking Machines Inkling 2 Mini Base / Tinker |
| **Later** | Weight editing / activation steering; full-parameter Mini CPT | Canonical stack (after soup + gates) |
| **Later** | GSPO / RLOO / ReMax only where routing or `agrpo` metrics move | DAPO / verl catalog (selective) |
| **Later** | Score Nemotron 3.5 Decision 8B with Brier+ECE+NLL; CUDA/NIM remote, frozen-head LoRA SFT only | NVIDIA Nemotron 3.5 Decision / NeMo AutoModel |
| **Later** | Optional ProgInf-style LoRA program generator + sandboxed checks (product inference) | IBM Research *Programmatic Inference* |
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
