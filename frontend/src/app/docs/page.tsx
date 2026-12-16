import type { Metadata } from "next";

export const metadata: Metadata = {
  title: "Docs — ASTRA",
  description: "Tasks and the algorithms that train them",
};

type Algorithm = {
  name: string;
  taskType: string;
  body: string;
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
      },
      {
        name: "DQN",
        taskType: "rl",
        body: "Offline/off-policy Q-learning with a replay buffer (sb3_dqn). The recipe default for several MinAtar games, including Seaquest.",
      },
      {
        name: "A2C",
        taskType: "rl",
        body: "Online synchronous advantage actor-critic (sb3_a2c). A lighter on-policy alternative to PPO.",
      },
      {
        name: "SAC",
        taskType: "rl",
        body: "Off-policy actor-critic with an entropy bonus and replay (sb3_sac). For continuous actions.",
      },
      {
        name: "TD3",
        taskType: "rl",
        body: "Off-policy twin delayed deterministic policy gradient with replay (sb3_td3). For continuous actions.",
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
        body: "Online RL: AstraRL collect_group samples completions; the product UseCasePlugin scores with a routing oracle (mlx_grpo_routing) or generic RewardPlugin (mlx_grpo_generic); astrarl.grpo_math applies within-group or EMA advantage, DAPO-lite PPO clip (ppo_epochs >= 2), and optional Schulman k3 KL tether (kl_beta).",
      },
      {
        name: "DPO",
        taskType: "dpo",
        body: "Offline preference learning via AstraTune (astratune.make mlx_dpo): oracle-labeled chosen/rejected pairs; summed-sequence DPO loss. When a golden holdout exists, best/ follows held-out pass rate. Stdout still prints full-pool Pass rate and informational Held-out pass rate. Mission complete stays product bare_eval. Still teaches when every GRPO group would have scored the same.",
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
        body: "Online: sample K same-task multi-turn tool trajectories, score each with a pluggable trajectory reward (AgentGym or e2e stubs), and apply within-group GRPO advantages across assistant turns with optional PPO epochs and Schulman k3 KL tether.",
      },
    ],
  },
  {
    id: "supervised-fine-tuning",
    task: "Supervised fine-tuning",
    summary:
      "Offline fitting of labeled completions via AstraTune (astratune.make mlx_sft / mlx_distill / mlx_rft / mlx_star). There is no policy-gradient reward, and the algorithm stays fixed.",
    algorithms: [
      {
        name: "SFT",
        taskType: "sft",
        body: "Offline remote MLX SFT (AstraTune mlx_sft) on chat/completion demonstrations, with a held-out split. best/ is the lowest Val-loss snapshot. Mission complete requires eval_loss and a capability score that holds vs the run baseline.",
      },
      {
        name: "SFT",
        taskType: "mlx_lora",
        body: "The same offline supervised update on the local Apple Silicon machine, via the SFT runner. best/ is the lowest Val-loss snapshot. Mission complete requires eval_loss and robustness_context that holds vs the run baseline.",
      },
      {
        name: "distillation",
        taskType: "distill",
        body: "Offline AstraTune mlx_distill: a stronger teacher writes completions, then the student is trained with SFT.",
      },
      {
        name: "rejection sampling",
        taskType: "rft",
        body: "Mixed: sample K completions (online collect), keep oracle-correct survivors, offline SFT via AstraTune mlx_rft.",
      },
      {
        name: "STaR",
        taskType: "star",
        body: "Mixed: roll out, write a hint-guided rationale for misses, then offline LoRA via AstraTune mlx_star.",
      },
    ],
  },
  {
    id: "continued-pre-training",
    task: "Continued pre-training",
    summary:
      "AstraPreTrain trains on raw {\"text\"} corpora (local JSONL or versioned AstraData dataset_id@rev such as rpt_gsm8k@1 / cpt_wikitext@1; missing custom paths fail loudly instead of falling back to smoke data). CPT is offline full-sequence cross-entropy with optional sequence chunking/packing and lowest-Val-loss best/ selection. Mission complete requires held-out eval_loss and robustness_context that holds vs the run baseline. RPT is online GRPO on token-boundary corpus prefixes (with optional top-K Shannon entropy filtering): reward is 1 only when the predicted span is an exact byte-level token-boundary prefix of the ground-truth text. RPT reuses AstraRL collect_group (within-group advantages, DAPO clip-higher) and grpo_math. Routing GRPO stays mlx_grpo_routing.",
    algorithms: [
      {
        name: "CPT",
        taskType: "cpt",
        body: "Offline: LoRA cross-entropy on raw corpus text with the prompt unmasked, optional sequence packing (--pack-sequences), and lowest-Val-loss best/ checkpointing (AstraPreTrain mlx_cpt). Mission complete requires held-out eval_loss and robustness_context that holds vs the run baseline. Chat prompt/completion fitting stays on SFT.",
      },
      {
        name: "RPT",
        taskType: "rpt",
        body: "Online: sample a group of <think>...</think> + <prediction>...</prediction> traces on token-boundary (optionally entropy-filtered) corpus prefixes and update LoRA with within-group GRPO + DAPO clip-higher (AstraPreTrain mlx_rpt). Goal metric is held-out reward_rate (tournament suite rpt_prefix).",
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
        body: "Online: grade each student token with reverse KL against a teacher that scores those same states. Credit is dense on the student’s own trajectory.",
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
        body: "Offline cases via AstraTune mlx_rlcd (astratune.rlcd_math Brier/log). Routing-only or foundation → specialize → focus on decision_prompt JSONL via product recipes. Temperature is fit on the cal split. Mission gate is post-temperature test brier, ece, and nll. empty_rationale pivots are no-ops. Dispatch only via Astra missions. Product :8082 swap stays Choice A/B + hermetic 190/190.",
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
        body: "sklearn on a built-in set such as iris, digits, wine, or breast cancer, or on a file path named in the goal.",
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
      },
      {
        name: "reranker",
        taskType: "rerank",
        body: "Pairwise ranking loss applied after retrieval.",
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
        body: "Next-item HSTU on MovieLens-1M via dataset_id@rev (hstu_ml1m_v1 recipe); suite-gated Hit Rate@10 (hstu_hr10@1).",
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
          the worker that runs it. Gym-coupled RL is AstraGym × AstraRL; offline LM is
          AstraTune; continued pre-training is AstraPreTrain (CPT offline CE, RPT online prefix GRPO);
          fuel/truth are AstraData + AstraEval (complete flywheel).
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
                    <p className="text-xs text-[#94a3b8] leading-relaxed">{algo.body}</p>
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
