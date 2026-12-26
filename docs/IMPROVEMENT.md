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
canonical SFT / CPT / DPO promote contract have landed, and the platform
RLVR verifier plus shared `mean_reward` gate have landed. Remaining
Gym-seam work starts at Next. `row_to_rlvr` copies `verifier`,
`verifier_tags`, or `tags`, and falls back to `exact_match` only when
those are empty. The platform scorer currently accepts `exact_match`,
`exact`, and `em`. The math slice reads public
`nvidia/Nemotron-RL-Math-v2`. That source uses `verifier_type`, which
`row_to_rlvr` does not copy, so kept math rows stamp `exact_match`.

**Next — NeMo Gym seam after the scorer runs.**

1. **Verifier-accepted completions as SFT fuel.** Keep completions the same
   verifier accepts and hand them to AstraTune SFT, the same pattern as
   G-RFT and RFT survivors. Unscored rollouts stay out.
2. **Instruction RLVR recipe.** The registry still names
   `nvidia/Nemotron-RL-Instruction-Following`, and that id no longer
   resolves. The public replacement is
   `nvidia/Nemotron-RL-instruction_following`. Only the math RLVR recipe
   exists. Add the instruction recipe after the materializer points at a
   live slice and the platform verifier can score its tags.
3. **Frozen held-out RLVR recompute.** After the math recipe runs, score
   the promoted adapter on a frozen slice with the same verifier. Live
   train `mean_reward` stays the wiring signal until that split exists.
4. **Later on this seam.** Larger streamed Nemotron shards; Gym JSONL import
   beyond the rows AstraData already hydrates; Harbor / Verifiers / OpenEnv
   task import; confidence-interval run compares; cluster harnesses and
   token capture. The local math scorer and `mean_reward` gate are in
   place. Scale and Gym’s environment hub stay later.

**Next — Decision-model data + proper-scoring depth (still Mini Gemma).** Soft labels
(outcome frequencies / annotator distributions) where sources have them;
permutation and clone-invariance rows; optional CE SFT **before** Brier/log
RLCD; RPS on ordinal `score`; KL to the SFT checkpoint (`kl_beta` is unused
while `empty_rationale` forces stage 1). Optional 50/50 weight soup of SFT
vs proper-scored adapters if held-out ECE improves without an accuracy hit.
CPT stays **skipped** for this general mix. CMDA-style joint CE+Brier on a
frozen backbone, and trained abstention, are the Shield-Jev note below — not
a replacement for the shipped post-temperature gate.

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

**P1 — Nemotron scale-up & RLVR/replay integration.** Accepted-completion
SFT fuel, the instruction recipe, and a frozen held-out recompute stay
**Next**. Do those before scale. Remaining after that seam: larger
streamed shards, and automatic SFT replay mixing ratios in AstraTune.
That mix should be **gated**, not a fixed ratio — see APEX below.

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

**Next — Native calibration and trained abstention (arXiv:2612.21442, Dec 14).**
*Shield-Jev 1.0 / CMDA* keeps the Qwen3.5 backbone and label rows frozen and
trains rank-32 LoRA adapters plus a five-scalar multi-select readout. Categorical
Choice / Noul / Score use CE plus Brier; evaluation is **T=1.0 with no post-hoc
temperature scaling**. On GRC-Decision-Index, Shield-Jev-1.0-9B reports **82.15%**
macro accuracy at ECE **0.0652**; 27B reports **84.26%** at ECE **0.0598**.
Abstention is trained on matched pairs and measured: 9B paired success **61.58%**
when the gold option is absent and **75.00%** when evidence is insufficient.
General retention stays within **0.15** points of the base. Astra RLCD already
trains a proper Brier/log score, then fits temperature on the frozen cal split
and gates post-T test Brier / ECE / NLL. Sink and insufficient-evidence cases
are **eval-only** stress slices. **Gap:** (1) optional Mini CMDA ablation —
joint CE+Brier during adapter training, then compare T=1 ECE against the
shipped post-T gate; do not drop the cal split unless that Mini check holds;
(2) train the existing abstain / sink option instead of only scoring it;
(3) single-pass multi-select is a later readout, not the current Choice path.
Do **not** treat GRC-Decision-Index ECE as an Ensemble `decision_calib` bar.
The Hugging Face card (`ant-intl/Shield-Jev-1.0-9B`) publishes the report and
figures; **weights are not included**. 9B serving in the paper is one 48 GB
L20; 27B uses two. Neither checkpoint is a Mini MLX drop-in. License is
CC BY-NC-SA 4.0.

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

**P1 — GRPO length penalty on correct answers only (arXiv:2612.23441, Dec 14).**
*Efficiency or Collapse?* trains Qwen2.5-0.5B-Instruct with GRPO on GSM8K
under three rewards that differ only in the length term. Penalizing length
on **correct** answers only yields **26%** fewer test tokens (137 vs 185)
at similar accuracy (strict 43.4% vs 42.0%; lenient 44.2% vs 43.8%; paired
intervals include no accuracy change). Penalizing **every** answer collapses
reasoning: mean completion length falls from 191 to 6 tokens in the first
ten steps, and the final model averages **~3** tokens with lenient accuracy
**3.0%**. Early in training the correctness reward is zero for the whole
group, so an all-answer length term is the only within-group signal. Astra
GRPO / RPT already emit `think_len` and `[think_collapse]` warnings; they
do **not** put length in the reward. **Gap:** an optional correct-only
length term on reasoning GRPO / RPT, reported beside accuracy. Never
subtract length from wrong answers. Do not apply this to routing GRPO,
whose completions are short plans. One 0.5B GSM8K run is not a Mini
promote bar.

**P1 — Saturation-aware self-distillation allocation (arXiv:2612.23791, Dec 15).**
*SAFER* reallocates SDPO’s dense token-mean budget. As the policy sharpens,
most supervised positions restate the token the student already emitted;
following the teacher there barely changes verified outcomes, while a
collapsed teacher that **overrules** the emitted token is a correction.
SAFER upweights unsolved / outcome-varying groups and decision-or-correction
tokens, then mean-normalizes so total coefficient mass matches SDPO.
Late-budget science average vs SDPO: **+5.6** at 1.7B (72.2 vs 66.6),
**+2.6** at 4B (74.1 vs 71.5), **+1.8** at 8B (75.1 vs 73.3). Final
checkpoint retention is about **98%** vs SDPO’s **82–84%**. Astra has
`mlx_opd` (cross-model reverse KL, today a sequence mean) and **no**
SDPO trainer. SAFER’s teacher is the same policy re-prompted with
feedback on its own rollout. **Gap:** do not add SAFER before the
existing OPSD self-rollout prohibition is cleared. If a feedback-conditioned
self-distill path is ever allowed, allocate the dense loss instead of a
uniform token mean, and keep the verifier decoupled from the rewrite.
Do not copy Qwen3 science-average points onto Mini LoRA, and do not treat
SAFER as a replacement for Nanbeige-style cross-model OPD.

**P1 — Agentic CPT before data-science post-training (arXiv:2612.20062, Dec 12).**
*Agentic Continual Pre-training* builds capability cards from analysis code
and its input data (CPT1), then runs selected card questions in the same
data environments to collect tool-interaction trajectories (CPT2), and
only then SFT and RL. The abstract reports gains over no-CPT controls and
gives **no numbers and no forgetting check**. The body does: Qwen3.5-4B
DABStep Hard is **29.9%** SFT / **31.78%** SFT+RL without CPT, and
**33.96%** / **35.83%** with CPT1+CPT2. 9B moves **33.64% → 40.20%**
after SFT and **38.33% → 41.43%** after RL. CoDA-Bench discovery and
execution rise at both scales. The 4B retention table is partial:
MATH-500 **80.2%** vs base **80.8%**, HumanEval **43.9%** vs **47.6%**,
GPQA-Diamond **72.2%** vs **75.8%**. CPT without replay solves **none**
of the DABStep tasks; SFT replay or OPD is required after CPT. Astra CPT
is full-sequence CE on `{"text"}` with a `robustness_context` survival
gate. Decision CPT→SFT→RLCD is shipped as Ensemble
`ensemble_decision_cpt_sft_v1` (WikiText CPT → `foundation_sft` masked
SFT → foundation RLCD; CPT precursor `eval_loss` ≤ 3.5, not standalone
≤ 2.5). The loop must track each post-training **stage** bar
(`pivot_target_metric`) and stage-scoped adapters — chasing terminal
`brier` during CPT/SFT stalls the pipeline (9699709c). Optional
conductor order still allows CPT-if-needed before other SFT. **Gap:** an
agentic CPT fuel path — capability cards, then verified tool
trajectories — before `agrpo` / data-science SFT, with the existing
capability slice after CPT. Do not treat the abstract’s qualitative gain
as a promote number, and do not start a 9B OpenHands harness on Mini as
the first step.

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
- Don’t treat Shield-Jev GRC ECE (arXiv:2612.21442) as an Ensemble
  `decision_calib` bar; don’t drop post-hoc temperature until a Mini T=1
  check holds; don’t assume the Hugging Face card ships weights; don’t
  host 9B / 27B Shield-Jev on Mini MLX.
- Don’t treat the Agentic CPT abstract (arXiv:2612.20062) as the result
  table — the body has the no-CPT controls and a partial 4B retention
  check. Don’t run CPT2 trajectories without a replay or OPD stage after
  CPT. Don’t un-skip CPT for the general decision mix on this paper.
- Don’t add SAFER / SDPO (arXiv:2612.23791) while self-rollout privileged
  context stays forbidden; don’t copy Qwen3 science-average deltas onto
  Mini LoRA; don’t replace cross-model `mlx_opd` with self-distillation.
- Don’t penalize GRPO length on wrong answers (arXiv:2612.23441) — that
  collapsed reasoning to ~3-token outputs. Don’t read the 26% token cut
  as an accuracy gain; the paired accuracy interval includes zero.
- Don’t treat SFT/RFT/STaR `iters` as multi-round self-improve; don’t
  rank DPO as live RL; don’t confuse `rpt_reasoning_v1` with
  GSM8K GRPO; don’t start weight editing before a soup worker exists.
- Do keep Gym×RL + `astra_plugin` — clearer than most peers’ env story.
- Don’t start NeMo Gym work by standing up Harbor sandboxes, cluster
  harnesses, or HTTP environment servers. Don’t treat
  `nemotron_rlvr_grpo_v1` `mean_reward` 0.01 as a Nemotron benchmark
  score. Don’t let the train reward and the mission gate use different
  scorers. Don’t add the instruction recipe until the platform verifier
  can score its tags.

### Suggested roadmap (unimplemented)

| Horizon | Work | Borrow from |
|---|---|---|
| **Next** | Verifier-accepted completions become AstraTune SFT fuel | G-RFT / RFT survivor pattern |
| **Next** | Instruction RLVR recipe on `nemotron_rl_instruction@1` after the verifier reads its tags | AstraData Nemotron materializer |
| **Next** | Frozen held-out RLVR recompute with the same verifier | NeMo Gym fixed-split benchmark protocol |
| **Next** | Soft labels, option-order/clone augmentation, CE SFT then Brier/log RLCD, RPS on Score, KL to SFT | Same workflow stages 1, 5, 6 |
| **Next** | Mini CMDA ablation: joint CE+Brier on a frozen backbone, trained abstention, T=1 ECE vs the post-T gate | arXiv:2612.21442 *Shield-Jev / CMDA* |
| **Next** | LoRA soup / two-run averaging; multi-round RFT/STaR in one mission; platform-own distill/RFT/STaR `run_*`; optional CPT→SFT→(RFT\|DPO)→GRPO conductor; LoRA retraction after the capability slice drops | Canonical stack merge + iterative filter; arXiv:2612.17909 retraction |
| **Next** | Binary Balanced Choice/Score readout (product) | arXiv:2612.17597 *EfficientJev* |
| **Next** | Capability-aware teacher-excels/student-struggles curation + per-token reward-weighted OPD + assistant-turn history slicing in `astrarl/train_opd.py` & `opd_math.py` | Nanbeige4.3-3B reward-weighted OPD |
| **Next** | Three-layer silver-standard eval pipeline, `suite_rev` promotion-bar versioning, and autocorrelation-robust GRPO inference | arXiv:2612.16742 *When the Gain Is in the Ruler* |
| **Next** | Rewrite all-fail / all-pass GRPO tasks (scaffold or harden) with a decoupled verifier; do not only drop flat groups | arXiv:2612.21970 *ArtRL* |
| **Next** | PPL \(t\)-test gate before mixing SFT/RFT expert traces into GRPO | arXiv:2612.19853 *APEX* |
| **Next** | Same-task `agrpo` retries; reward experience distill by verified progress delta | arXiv:2612.18128 *VEL* |
| **Next** | Teacher-only vs recipient-only eval strata when souping; keep same-size peer OPD off mature recipients | arXiv:2612.17722 *Arithmetic of LLM Post-Training* |
| **Next** | OpenAI-compat adapter/weight hot-reload; optional CUDA SGLang/vLLM colocated gen | verl / NeMo-RL rollout engines |
| **Next** | Larger Nemotron streamed shards + gated SFT replay mix ratios, after the platform verifier | NVIDIA Nemotron open data / NeMo Gym |
| **Next** | Synthesize OPD prompts at teacher–student KL after a GRPO teacher copy; then GRPO again | arXiv:2612.20551 *SENS* |
| **Next** | Correct-only GRPO / RPT length penalty; never penalize wrong answers | arXiv:2612.23441 *Efficiency or Collapse?* |
| **Next** | Agentic CPT fuel: capability cards, then tool-interaction trajectories, then SFT; keep the capability slice | arXiv:2612.20062 *Agentic CPT* |
| **Next** | Tinker/CUDA remote post-train from Inkling-2-Mini-Base (LoRA + completions; role-colon renderer) | Thinking Machines Inkling 2 Mini Base / Tinker |
| **Later** | Weight editing / activation steering; full-parameter Mini CPT | Canonical stack (after soup + gates) |
| **Later** | GSPO / RLOO / ReMax only where routing or `agrpo` metrics move | DAPO / verl catalog (selective) |
| **Later** | Score Nemotron 3.5 Decision 8B with Brier+ECE+NLL; CUDA/NIM remote, frozen-head LoRA SFT only | NVIDIA Nemotron 3.5 Decision / NeMo AutoModel |
| **Later** | Optional ProgInf-style LoRA program generator + sandboxed checks (product inference) | IBM Research *Programmatic Inference* |
| **Later** | SAFER-style dense-loss allocation, only after the OPSD self-rollout prohibition is cleared | arXiv:2612.23791 *SAFER* |
| **Later** | Shield-Jev 9B / 27B only if weights ship; CUDA serving, not Mini MLX | Shield-Jev 1.0 model card |
| **Later** | Harbor / Verifiers / OpenEnv import, Gym confidence-interval compares, cluster rollouts and token capture | NeMo Gym environment hub |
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
| Classic env RL (`rl`, local `embed`/`rerank`/`hstu`/`lstm`/`ml`, …) | Default backend `_detect_backend()` → `subprocess` on Apple Silicon, else `container`. **Does not** follow `sandbox_host`. |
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
