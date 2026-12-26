import type { Recipe } from "@/lib/api";

export type RecipeBrief = {
  summary: string;
  method: string;
  eval: string;
};

type Content = Record<string, unknown>;

function str(v: unknown): string {
  return typeof v === "string" ? v.trim() : "";
}

function contentOf(r: Recipe): Content {
  return (r.content || {}) as Content;
}

function targetHint(c: Content): string {
  const tm = c.target_metric;
  if (!tm || typeof tm !== "object") return "";
  const parts = Object.entries(tm as Record<string, unknown>).map(
    ([k, v]) => `${k}=${v}`,
  );
  return parts.length ? ` Target: ${parts.join(", ")}.` : "";
}

function suiteHint(c: Content): string {
  const suite = str(c.eval_suite) || str(c.suite_id);
  return suite ? ` suite ${suite}` : "";
}

function capabilityHint(c: Content): string {
  const capability = str(c.capability_suite);
  if (capability) {
    return ` Capability: ${capability} on best/ must not drop vs the run baseline (0.0 is presence only).`;
  }
  return "";
}

function pathVerify(c: Content): boolean {
  if (c.path_verify === true) return true;
  const hp = c.hyperparameters;
  if (hp && typeof hp === "object" && (hp as Content).path_verify === true) {
    return true;
  }
  return false;
}

/** Defaults aligned with /docs Method + Eval per task_type. YAML overrides win per field. */
function deriveBrief(r: Recipe): RecipeBrief {
  const c = contentOf(r);
  const summary =
    str(r.description) ||
    str(c.description) ||
    "Standard reinforcement learning & optimization recipe.";
  const tt = str(c.task_type).toLowerCase();
  const name = r.name.toLowerCase();
  const trainer = str(c.trainer_type).toLowerCase();
  const pv = pathVerify(c);
  const tgt = targetHint(c);
  const suite = suiteHint(c);
  const cap = capabilityHint(c);

  if (tt === "cpt") {
    const dataHint =
      str(c.dataset_id) && str(c.dataset_rev)
        ? `${c.dataset_id}@${c.dataset_rev}`
        : str((c.hyperparameters as Content | undefined)?.data) ||
          'raw {"text"} corpus';
    return {
      summary,
      method: `Full-sequence LoRA CE on ${dataHint} (mask_prompt false): every token is a next-token target. Optional pack_sequences + grad_checkpoint; best/ = lowest Val loss.`,
      eval: `Trainer Val CE → eval_loss${suite || " (cpt_perplexity)"}; lower-is-better.${cap || " Capability: robustness_context survival vs baseline when stamped."}${tgt}`,
    };
  }

  if (tt === "rpt") {
    return {
      summary,
      method:
        "Online prefix GRPO on token-boundary corpus spans (optional entropy filter). Reward is 1 only for an exact byte-level prefix; within-group GRPO + DAPO clip-higher.",
      eval: pv
        ? "Path-verify: complete on clean train + checkpoint + experiment_manifest."
        : `Held-out reward_rate${suite || " (rpt_prefix)"}.${tgt}`,
    };
  }

  if (tt === "sft" || tt === "mlx_lora") {
    return {
      summary,
      method:
        "Chat/completion CE with mask_prompt true — loss only on assistant tokens. best/ is lowest Val-loss snapshot.",
      eval: `eval_loss from held-out Val CE (lower-is-better).${cap || " Platform recipes require robustness_context survival vs baseline."}${tgt}`,
    };
  }

  if (tt === "rlcd") {
    return {
      summary,
      method:
        "Offline mlx_rlcd on decision_cases JSONL; empty-rationale stage 1; temperature fit on cal only.",
      eval: `decision_calib: post-T test brier + ece + nll. pass_rate is diagnostic.${tgt}`,
    };
  }

  if (tt === "post-training") {
    if (name.includes("decision_cpt_sft")) {
      return {
        summary,
        method:
          "CPT (WikiText full-sequence CE) → SFT (decision_prompt → Answer: label) → RLCD foundation (Brier). Chained LoRA warm-starts.",
        eval: `Stage gates: CPT/SFT eval_loss + robustness survival; terminal decision_calib post-T brier + ece + nll.${tgt}`,
      };
    }
    return {
      summary,
      method:
        "Multi-stage post-training: each stage runs its task_type worker and warm-starts the next from the prior tip.",
      eval: `Per-stage target_metric gates advancement; terminal mission target_metric completes the run.${tgt}`,
    };
  }

  if (tt === "grpo") {
    return {
      summary,
      method:
        "Online group-relative policy optimization: collect_group samples K completions; routing oracle or RewardPlugin / platform RLVR scores; grpo_math advantages + optional DAPO clip and KL tether.",
      eval: pv
        ? "Path-verify: clean train + checkpoint + experiment_manifest."
        : name.includes("rlvr") || name.includes("generic")
          ? `Live Pass rate or Mean reward from the trainer (not Conductor bare_eval).${tgt}`
          : `Product bare_eval / stamped routing suite → pass_rate.${tgt}`,
    };
  }

  if (tt === "dpo") {
    return {
      summary,
      method:
        "Offline preference learning (mlx_dpo): chosen/rejected pairs; summed-sequence DPO loss. best/ follows held-out pass rate when a golden holdout exists.",
      eval: `Product bare_eval / routing suite → pass_rate. Stdout also prints full-pool and held-out pass rates.${tgt}`,
    };
  }

  if (tt === "agrpo") {
    return {
      summary,
      method:
        "Online multi-turn tool GRPO (mlx_grpo_traj): sample K same-task trajectories; pluggable trajectory reward; within-group advantages across assistant turns.",
      eval: pv
        ? "Path-verify: clean train + checkpoint + experiment_manifest."
        : `AgentGym task_success (or e2e stub grade) — not hermetic routing bare_eval.${tgt}`,
    };
  }

  if (tt === "distill") {
    return {
      summary,
      method:
        "Teacher writes completions; student trains with masked-completion SFT (mlx_distill).",
      eval: `Student quality via product/suite pass_rate or robustness when stamped.${tgt}`,
    };
  }

  if (tt === "rft") {
    return {
      summary,
      method:
        "Sample K completions online; keep oracle-correct survivors; offline SFT (mlx_rft).",
      eval: `Product bare_eval / pass_rate on the resulting adapter.${tgt}`,
    };
  }

  if (tt === "star") {
    return {
      summary,
      method:
        "Roll out; on misses write hint-guided rationales; offline LoRA (mlx_star / ce_loop).",
      eval: `Exact-match / product pass_rate on the case set.${tgt}`,
    };
  }

  if (tt === "opd") {
    return {
      summary,
      method:
        "Student samples its own completions; teacher grades those states with reverse KL per token (mlx_opd).",
      eval: `Product / routing pass_rate; optional robustness_context when stamped.${tgt}`,
    };
  }

  if (tt === "prompt") {
    return {
      summary,
      method:
        "Propose conductor_variant.md rule appends on a copy of the production prompt. No weight update.",
      eval: `Score the variant with routing bare_eval / suite → pass_rate.${tgt}`,
    };
  }

  if (tt === "ml") {
    return {
      summary,
      method:
        "Local scikit-learn (e.g. random forest) on tabular features — not Mini MLX.",
      eval: `Hold-out classification accuracy (or goal-named metric); checkpoint model.joblib.${tgt}`,
    };
  }

  if (tt === "embed") {
    return {
      summary,
      method:
        "Local sentence-transformer fine-tune with triplet loss (anchor / positive / negative).",
      eval: `Held-out triplet_acc from the trainer.${tgt}`,
    };
  }

  if (tt === "rerank") {
    return {
      summary,
      method:
        "Local pairwise / cross-encoder ranking loss on (query, passage) pairs.",
      eval: `Held-out rerank_acc from the trainer.${tgt}`,
    };
  }

  if (tt === "hstu") {
    return {
      summary,
      method:
        "From-scratch PyTorch HSTU next-item model on user–item histories (local, not Mini MLX).",
      eval: `AstraEval HstuHr10Suite → hr_at_10${suite}.${tgt}`,
    };
  }

  if (tt === "lstm") {
    return {
      summary,
      method:
        "From-scratch PyTorch LSTM next-day SPY log-return forecast (local, not Mini MLX).",
      eval: `AstraEval SpyReturnMaeSuite → mae and mae_ratio${suite}.${tgt}`,
    };
  }

  if (tt === "rl") {
    const algo =
      str(c.algorithm) ||
      (trainer.includes("lookahead")
        ? "lookahead"
        : trainer.includes("actor")
          ? "actor-critic"
          : trainer.includes("autodidactic")
            ? "autodidactic value"
            : "SB3 policy");
    let method =
      `Environment RL (${algo}): AstraGym env × AstraRL learner; on-policy or replay depending on algorithm.`;
    if (trainer.includes("lookahead")) {
      method =
        "Custom lookahead trainer: evaluate one-step successors via get_next_states() before acting.";
    } else if (trainer.includes("autodidactic")) {
      method =
        "Autodidactic value net: regress scramble depth; play/eval via beam search (no SB3 policy).";
    } else if (trainer.includes("actor")) {
      method =
        "Custom actor-critic PyTorch loop on the Gym env (not plain SB3).";
    }
    return {
      summary,
      method,
      eval: `Stamped GymSuite${suite || " (env id)"} on episodic return / solve rate; FailSlice on misses. Tournament uses fixed seeds.${tgt}`,
    };
  }

  return {
    summary,
    method: `Worker task_type=${tt || "unknown"} — see recipe hyperparameters and /docs for the matching algorithm.`,
    eval: `Mission completes when target_metric keys are met${suite ? ` (suite${suite})` : ""}.${tgt}`,
  };
}

/**
 * Recipe card / Details brief. Always returns summary + method + eval.
 * YAML ``method`` / ``eval`` override the task_type defaults field-by-field.
 */
export function getRecipeBrief(r: Recipe): RecipeBrief {
  const derived = deriveBrief(r);
  const c = contentOf(r);
  const yamlMethod = str(c.method);
  const yamlEval = str(c.eval);
  return {
    summary: derived.summary,
    method: yamlMethod || derived.method,
    eval: yamlEval || derived.eval,
  };
}
