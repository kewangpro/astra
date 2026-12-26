import type { Metadata } from "next";

export const metadata: Metadata = {
  title: "Docs — ASTRA",
  description: "Tasks and the algorithms that train them",
};

type Algorithm = {
  name: string;
  taskType: string;
  /** One-line role under the task. */
  body: string;
  /** How the update rule trains (loss, data shape, checkpointing). */
  method: string;
  /** How the mission scores and promotes a run. */
  eval: string;
};

type Task = {
  id: string;
  task: string;
  summary: string;
  algorithms: Algorithm[];
};

const TASKS: Task[] = [
  {
    id: "environment-rl",
    task: "Environment RL",
    summary:
      "A policy learns from the environment’s own reward (AstraGym gymnasium:* / agent_gym_vector × AstraRL sb3_*). This is the only task that may switch algorithms when a run plateaus. Online algorithms (PPO, A2C) update from fresh rollouts; off-policy algorithms (DQN, SAC, TD3) reuse a replay buffer. Environments include Snake, Tetris, 2048, Rubik's Cube, the MinAtar suite, Grid Pac-Man, AgentGym, and a standard Gymnasium id.",
    algorithms: [
      {
        name: "PPO",
        taskType: "rl",
        body: "Online clipped surrogate policy gradient (Stable-Baselines3 / learner_id sb3_ppo). The usual start for discrete control such as Snake.",
        method:
          "On-policy: collect fresh env rollouts, compute advantages, update the policy with a clipped surrogate and a value head. Learner sb3_ppo via astrarl.make; recipe may lock algorithm or allow plateau pivots to another sb3_*.",
        eval:
          "Stamped recipes gate via AstraEval GymSuite (eval_suite = env id, seeds 1000 + ep) on mean episode return / solve rate. FailSlice emit on misses. Unstamped / suite-miss falls back to _run_goal_metric_eval. Tournament uses fixed seeds 2000 + ep.",
      },
      {
        name: "DQN",
        taskType: "rl",
        body: "Offline/off-policy Q-learning with a replay buffer (sb3_dqn). The recipe default for several MinAtar games, including Seaquest.",
        method:
          "Off-policy: store transitions in a replay buffer and train a Q-network (target net, ε-greedy or similar exploration). Learner sb3_dqn; same AstraGym env contract as PPO.",
        eval:
          "Same GymSuite / goal-metric path as other Environment RL learners — episodic return or env-specific solve rate against the recipe target.",
      },
      {
        name: "A2C",
        taskType: "rl",
        body: "Online synchronous advantage actor-critic (sb3_a2c). A lighter on-policy alternative to PPO.",
        method:
          "On-policy actor-critic without PPO’s clip: synchronous advantage updates from fresh rollouts (sb3_a2c).",
        eval:
          "GymSuite or goal-metric episodic return / solve rate, identical promote contract to PPO under task_type rl.",
      },
      {
        name: "SAC",
        taskType: "rl",
        body: "Off-policy actor-critic with an entropy bonus and replay (sb3_sac). For continuous actions.",
        method:
          "Off-policy soft actor-critic: replay buffer, twin critics, entropy-regularized policy (sb3_sac) on continuous action spaces.",
        eval:
          "GymSuite / goal-metric on continuous-control return; same AstraEval stamp rules as other rl learners.",
      },
      {
        name: "TD3",
        taskType: "rl",
        body: "Off-policy twin delayed deterministic policy gradient with replay (sb3_td3). For continuous actions.",
        method:
          "Off-policy TD3: twin delayed critics, delayed policy updates, target smoothing (sb3_td3) for continuous control.",
        eval:
          "GymSuite / goal-metric episodic return against the recipe target_metric.",
      },
    ],
  },
  {
    id: "reinforcement-fine-tuning",
    task: "Reinforcement fine-tuning",
    summary:
      "Online GRPO supports both routing (AstraGym routing_prompt × AstraRL mlx_grpo_routing) and arbitrary JSONL tasks via a RewardPlugin (generic_jsonl × mlx_grpo_generic, e.g. Query Understanding). Offline DPO uses AstraTune mlx_dpo (preference math in astratune; product plugin supplies pairs). There is no language-model PPO trainer; PPO runs only under Environment RL.",
    algorithms: [
      {
        name: "GRPO",
        taskType: "grpo",
        body: "Online group-relative policy optimization on single-turn LM completions (AstraRL mlx_grpo_routing or mlx_grpo_generic).",
        method:
          "collect_group samples K completions per prompt (shared prompt KV when local MLX). A routing oracle (mlx_grpo_routing) or RewardPlugin / platform RLVR hooks (mlx_grpo_generic, empty use_case) scores each completion. grpo_math applies within-group or EMA advantage, DAPO-lite PPO clip when ppo_epochs ≥ 2, and optional Schulman k3 KL tether (kl_beta).",
        eval:
          "Routing GRPO: product bare_eval / stamped routing suite → pass_rate. Generic / RLVR: live Pass rate or Mean reward from the trainer (not Conductor bare_eval); e.g. nemotron_rlvr_grpo_v1 gates mean_reward ≥ 0.01 as a wiring bar.",
      },
      {
        name: "DPO",
        taskType: "dpo",
        body: "Offline preference learning via AstraTune mlx_dpo. Still teaches when every GRPO group would have scored the same.",
        method:
          "Oracle-labeled chosen/rejected pairs; summed-sequence DPO loss (astratune.make mlx_dpo). Product plugin supplies pairs. When a golden holdout exists, best/ follows held-out pass rate.",
        eval:
          "Stdout prints full-pool Pass rate and informational Held-out pass rate. Mission complete stays product bare_eval (routing suite when stamped).",
      },
    ],
  },
  {
    id: "agentic-rl",
    task: "Agentic RL",
    summary:
      "Online multi-turn tool trajectories (AstraGym agent_gym_text or e2e_stubs × AstraRL mlx_grpo_traj). Distinct from single-turn routing/generic GRPO and from Environment RL PPO on AgentGym’s MLP policy. Stage 2 scores AgentGym milestones; Stage 3 uses e2e stub graders. Pass rate is AgentGym task_success, not the hermetic routing suite.",
    algorithms: [
      {
        name: "Agent GRPO",
        taskType: "agrpo",
        body: "Online multi-turn tool GRPO (AstraRL mlx_grpo_traj).",
        method:
          "Sample K same-task multi-turn tool trajectories, score each with a pluggable trajectory reward (AgentGym milestones or e2e stub graders), and apply within-group GRPO advantages across assistant turns with optional PPO epochs and Schulman k3 KL tether.",
        eval:
          "Pass rate is AgentGym task_success (or e2e stub grade), not hermetic routing bare_eval. Path-verify smokes may complete on artifacts alone.",
      },
    ],
  },
  {
    id: "supervised-fine-tuning",
    task: "Supervised fine-tuning",
    summary:
      "Offline fitting of labeled completions via AstraTune (astratune.make mlx_sft / mlx_distill / mlx_rft / mlx_star). There is no policy-gradient reward, and the algorithm stays fixed. Contrast with CPT: SFT masks the prompt so loss lands only on the assistant completion; CPT scores every token in raw text.",
    algorithms: [
      {
        name: "SFT",
        taskType: "sft",
        body: "Offline remote MLX SFT (AstraTune mlx_sft) on chat/completion demonstrations.",
        method:
          "Chat/completion JSONL. Causal CE with mask_prompt true: the model sees the prompt as context, but gradients come only from assistant tokens. Held-out Val split; best/ is the lowest Val-loss snapshot.",
        eval:
          "Trainer Val CE → eval_loss (lower-is-better). Platform recipes also run capability_suite robustness_context on best/; promote only if that score does not drop vs the run baseline. Ensemble routing SFT / ensemble_post_training_v1 stage 1 use routing bare_eval. Decision CPT/SFT stages (ensemble_decision_cpt_sft_v1) keep robustness_context — not Conductor bare_eval.",
      },
      {
        name: "SFT",
        taskType: "mlx_lora",
        body: "The same offline supervised update on the local Apple Silicon machine.",
        method:
          "Local Apple Silicon LoRA via the SFT runner — same masked completion CE as remote mlx_sft; best/ = lowest Val loss.",
        eval:
          "eval_loss from Val CE plus robustness_context survival vs the run baseline.",
      },
      {
        name: "distillation",
        taskType: "distill",
        body: "Offline AstraTune mlx_distill: teacher writes completions, then student SFT.",
        method:
          "A stronger teacher generates completions on the prompt set; the student is trained with masked-completion SFT (mlx_distill) on those traces.",
        eval:
          "Student quality via product / suite eval (often pass_rate or robustness_context). Promote follows the recipe target_metric; capability slices should not collapse vs baseline when stamped.",
      },
      {
        name: "rejection sampling",
        taskType: "rft",
        body: "Mixed: sample K completions, keep oracle-correct survivors, offline SFT (mlx_rft).",
        method:
          "Online collect of K completions per prompt; oracle keeps correct survivors; offline SFT on the filtered set via AstraTune mlx_rft.",
        eval:
          "Mission gate is typically product bare_eval / pass_rate on the resulting adapter — not the online sampling reward itself.",
      },
      {
        name: "STaR",
        taskType: "star",
        body: "Mixed: roll out, rationalize misses, then offline LoRA (mlx_star).",
        method:
          "Roll out direct answers; on misses, write a hint-guided rationale (rationalize_hint) and SFT the rationales via AstraTune mlx_star / ce_loop. Product star_hooks own cases, prompts, and scoring.",
        eval:
          "Exact-match / product pass_rate on the case set (recipe target). Optional robustness_context when stamped; not routing bare_eval unless the product suite says so.",
      },
    ],
  },
  {
    id: "continued-pre-training",
    task: "Continued pre-training",
    summary:
      "AstraPreTrain adapts a base LM to a domain corpus without chat labels. Fuel is raw {\"text\"} JSONL — local file or versioned AstraData dataset_id@rev (e.g. cpt_wikitext@1, rpt_gsm8k@1); missing custom paths fail loudly instead of falling back to smoke data. CPT is offline language modeling; RPT is online prefix GRPO on the same corpus style. Routing GRPO stays mlx_grpo_routing.",
    algorithms: [
      {
        name: "CPT",
        taskType: "cpt",
        body: "Offline continued pre-training (AstraPreTrain mlx_cpt). Example: cpt_wikitext_v1 on WikiText-2 via cpt_wikitext@1.",
        method:
          "Full-sequence LoRA cross-entropy on raw documents (mask_prompt false): every token is a next-token target, unlike SFT which masks the prompt. Optional overlapping pack_sequences into max_seq_length windows, grad_checkpoint, and lowest-Val-loss best/ selection. Typical WikiText recipe: gemma-3-1b-it-4bit, 8 LoRA layers, rank 16, lr 5e-5, 50 iters.",
        eval:
          "Two gates. (1) Language-model: mlx_lm prints Iter N: Val loss on the held-out split; the loop takes the lowest as eval_loss (suite cpt_perplexity; perplexity = exp(eval_loss)). Standalone promote bar is typically ≤ 2.5 (cpt_wikitext_v1); decision CPT→SFT precursor uses ≤ 3.5 so a ~3.1 Val does not stall the pipeline. (2) Capability: robustness_context on best/ vs a once-per-run baseline; robustness_pass_rate: 0.0 is only a presence floor — promote requires the score not to drop. Routing bare_eval is not the CPT gate. In multi-stage post-training, PivotEngine tracks the stage eval_loss bar (not terminal RLCD brier) until that stage advances.",
      },
      {
        name: "RPT",
        taskType: "rpt",
        body: "Online reinforcement pre-training on corpus prefixes (AstraPreTrain mlx_rpt; arXiv:2506.08007).",
        method:
          "Encode documents without special tokens, slice at token boundaries (optional top-K Shannon entropy filter), sample a group of <think>…</think> + <prediction>…</prediction> completions, and update LoRA with within-group GRPO + DAPO clip-higher via AstraRL collect_group / grpo_math. Reward is 1 only for an exact byte-level token-boundary prefix of the ground-truth continuation.",
        eval:
          "Held-out reward_rate (suite rpt_prefix). Path-verify smokes may complete on clean train + checkpoint + experiment_manifest without hitting a 0.01 bar.",
      },
    ],
  },
  {
    id: "on-policy-distillation",
    task: "On-policy distillation",
    summary:
      "Online student rollouts (AstraGym routing_prompt × AstraRL mlx_opd): the student samples its own trajectories; a teacher grades those states. The algorithm stays fixed, and the ceiling is still the teacher.",
    algorithms: [
      {
        name: "OPD",
        taskType: "opd",
        body: "On-policy distillation (AstraRL mlx_opd): student rollouts, teacher token grades.",
        method:
          "Student samples its own completions; a teacher scores those same states with reverse KL per token. Dense credit on the student’s trajectory (not offline teacher traces).",
        eval:
          "Product / routing pass_rate (bare_eval or stamped suite). Robustness_context may be stamped so hard/misleading slices do not collapse vs baseline.",
      },
    ],
  },
  {
    id: "calibrated-decision",
    task: "Calibrated decision",
    summary:
      "The decision is a probability distribution over declared option strings after Answer:, not a sampled skill and not a JSON plan. Training uses offline --cases JSONL (empty-rationale stage 1 for Choice) on a frozen train/cal/test split. best/ is the lowest frozen-test Brier checkpoint. After temperature fit on cal, mission complete requires post-temperature test brier, ece, and nll. Readout pass rate is diagnostic. Stress slices are eval-only.",
    algorithms: [
      {
        name: "RLCD",
        taskType: "rlcd",
        body: "Offline calibrated choice via AstraTune mlx_rlcd (astratune.rlcd_math Brier/log). Optional warm-start: ensemble_decision_cpt_sft_v1 runs CPT → decision SFT → RLCD foundation in one post-training mission.",
        method:
          "Frozen train/cal/test split from decision_cases JSONL (routing-only or foundation → specialize → focus). Optimize Brier/log on train; fit temperature on cal only. empty_rationale pivots on temp/num_generations are no-ops. CPT+SFT precursor (ensemble_decision_cpt_sft_v1): WikiText full-sequence CE (precursor eval_loss ≤ 3.5), then masked SFT on decision_prompt → Answer: label (≤ 2.5), then this RLCD stage. Adapters are stage-scoped (stage1_cpt / stage2_sft / stage3_rlcd). Dispatch only via Astra missions; sync foundation_sft.jsonl to Mini first.",
        eval:
          "Suite decision_calib: post-temperature frozen-test brier, ece, and nll (all declared keys) — the terminal mission.target_metric. Readout pass_rate is diagnostic. Stress slices (permutation, clone, sink) are eval-only, not the mission gate. Product :8082 swap stays Choice A/B + hermetic 190/190. CPT/SFT stages gate on their own eval_loss + robustness_context survival before advancing; the loop does not chase terminal brier during those stages.",
      },
    ],
  },
  {
    id: "prompt-edit",
    task: "Prompt edit",
    summary: "No weights change. The production conductor prompt is never edited.",
    algorithms: [
      {
        name: "rule append",
        taskType: "prompt",
        body: "Propose extra routing rules on a copy of the conductor prompt, then score that copy.",
        method:
          "Generate a conductor_variant.md (rule append) from a copy of the production prompt. No LoRA / weight update; production conductor_min.md stays untouched.",
        eval:
          "Score the variant with the same routing bare_eval / suite as a normal routing mission. Promote on pass_rate vs target; the artifact is the prompt file, not an adapter.",
      },
    ],
  },
  {
    id: "classical-ml",
    task: "Classical ML",
    summary: "A tabular model, not a language-model LoRA.",
    algorithms: [
      {
        name: "random forest",
        taskType: "ml",
        body: "sklearn on a built-in set (iris, digits, wine, breast cancer) or a file path named in the goal.",
        method:
          "Fit a scikit-learn RandomForest (or recipe-named estimator) on tabular features locally — not Mini MLX.",
        eval:
          "Hold-out classification accuracy (or goal-named metric) from the trainer; checkpoint is model.joblib. Mission completes when the target accuracy is met.",
      },
    ],
  },
  {
    id: "retrieval",
    task: "Retrieval",
    summary:
      "Local sentence-transformer training. These workers do not run on the Mini LoRA host.",
    algorithms: [
      {
        name: "embedding",
        taskType: "embed",
        body: "Triplet loss so domain memory retrieves the right neighborhood.",
        method:
          "Local sentence-transformer fine-tune with triplet loss (anchor / positive / negative) so domain memory retrieves the right neighborhood.",
        eval:
          "Held-out triplet accuracy (triplet_acc) from the trainer log / goal metric. Not a Mini LoRA bare_eval path.",
      },
      {
        name: "reranker",
        taskType: "rerank",
        body: "Pairwise ranking loss applied after retrieval.",
        method:
          "Local pairwise / cross-encoder ranking loss on (query, passage) pairs after first-stage retrieval.",
        eval:
          "Held-out rerank accuracy (rerank_acc) from the trainer. Mission gate is that accuracy vs target_metric.",
      },
    ],
  },
  {
    id: "generative-recommendation",
    task: "Generative recommendation",
    summary:
      "Sequential transduction on user–item histories. From-scratch PyTorch HSTU in Astra (LSTM-style train loop) — not Mini MLX. Fuel is AstraData hstu_ml1m@rev; truth is AstraEval HstuHr10Suite (HR@10).",
    algorithms: [
      {
        name: "HSTU",
        taskType: "hstu",
        body: "Next-item HSTU on MovieLens-1M (hstu_ml1m_v1).",
        method:
          "From-scratch PyTorch Hierarchical Sequential Transduction Unit on user–item histories (AstraData hstu_ml1m@rev). Local train loop — not Mini MLX LoRA.",
        eval:
          "AstraEval HstuHr10Suite (hstu_hr10@1): Hit Rate@10 on held-out next-item prediction. suite.run(ckpt) is the mission gate.",
      },
    ],
  },
  {
    id: "time-series-forecasting",
    task: "Time-series forecasting",
    summary:
      "From-scratch PyTorch LSTM that predicts the next SPY daily log return. Local train loop — not Mini MLX. Fuel is AstraData spy_daily@rev; truth is AstraEval SpyReturnMaeSuite (held-out MAE). Forecasting demo, not a trading system.",
    algorithms: [
      {
        name: "LSTM",
        taskType: "lstm",
        body: "Next-day SPY log-return LSTM (lstm_spy_return_v1).",
        method:
          "From-scratch PyTorch LSTM on a lookback window of train-standardized log returns (AstraData spy_daily@rev). Chronological split; best.pt is the lowest validation MAE. Local train loop — not Mini MLX LoRA.",
        eval:
          "AstraEval SpyReturnMaeSuite (spy_return_mae@1): held-out test MAE, plus mae_ratio against the naive last-value baseline. suite.run(ckpt) is the mission gate. Both keys are lower-is-better.",
      },
    ],
  },
];

export default function DocsPage() {
  return (
    <div className="max-w-7xl mx-auto px-6 py-8">
      <div className="mb-8">
        <p className="text-[10px] tracking-[0.25em] uppercase text-[#14b8a6] mb-2">
          reference
        </p>
        <h1 className="text-lg font-semibold text-[#e2e8f0] tracking-wide">Docs</h1>
        <p className="text-xs text-[#94a3b8] mt-2 max-w-2xl leading-relaxed">
          A task is the objective. An algorithm is the update rule under that task.
          The goal bar selects the algorithm; <span className="text-[#14b8a6]">task_type</span> is
          the worker that runs it. Every algorithm below has the same shape: a short role line,
          then <span className="text-[#14b8a6]">Method</span> (how it trains) and{" "}
          <span className="text-[#14b8a6]">Eval</span> (how the mission scores and promotes).
          Gym-coupled RL is AstraGym × AstraRL; offline LM is AstraTune; continued pre-training
          is AstraPreTrain; fuel/truth are AstraData + AstraEval.
        </p>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-[220px_minmax(0,1fr)] gap-8">
        <nav aria-label="Tasks" className="lg:sticky lg:top-6 lg:self-start">
          <p className="text-[10px] tracking-widest uppercase text-[#64748b] mb-3">Tasks</p>
          <ol className="space-y-1">
            {TASKS.map((task, i) => (
              <li key={task.id}>
                <a
                  href={`#${task.id}`}
                  className="flex items-baseline gap-2 px-2 py-1.5 rounded text-xs text-[#94a3b8] hover:text-[#e2e8f0] hover:bg-[#1e293b] transition-colors"
                >
                  <span className="text-[#14b8a6] tabular-nums w-4">{String(i + 1).padStart(2, "0")}</span>
                  {task.task}
                </a>
              </li>
            ))}
          </ol>
        </nav>

        <div className="space-y-6">
          {TASKS.map((task) => (
            <section
              key={task.id}
              id={task.id}
              className="scroll-mt-6 border border-[rgba(20,184,166,0.15)] bg-[#1e293b]/70 rounded-lg"
            >
              <header className="px-5 py-4 border-b border-[rgba(20,184,166,0.1)]">
                <h2 className="text-sm font-semibold text-[#e2e8f0]">{task.task}</h2>
                <p className="text-xs text-[#94a3b8] mt-2 leading-relaxed">{task.summary}</p>
              </header>
              <ul>
                {task.algorithms.map((algo) => (
                  <li
                    key={`${task.id}-${algo.name}-${algo.taskType}`}
                    className="px-5 py-4 border-t border-[rgba(20,184,166,0.08)] first:border-t-0 grid grid-cols-1 sm:grid-cols-[180px_minmax(0,1fr)] gap-2 sm:gap-6"
                  >
                    <div>
                      <h3 className="text-xs text-[#e2e8f0]">{algo.name}</h3>
                      <p className="text-[10px] text-[#14b8a6] mt-1 tracking-wide">{algo.taskType}</p>
                    </div>
                    <div className="space-y-3">
                      <p className="text-xs text-[#94a3b8] leading-relaxed">{algo.body}</p>
                      <div>
                        <p className="text-[10px] tracking-widest uppercase text-[#14b8a6] mb-1">
                          Method
                        </p>
                        <p className="text-xs text-[#94a3b8] leading-relaxed">{algo.method}</p>
                      </div>
                      <div>
                        <p className="text-[10px] tracking-widest uppercase text-[#14b8a6] mb-1">
                          Eval
                        </p>
                        <p className="text-xs text-[#94a3b8] leading-relaxed">{algo.eval}</p>
                      </div>
                    </div>
                  </li>
                ))}
              </ul>
            </section>
          ))}
        </div>
      </div>
    </div>
  );
}
