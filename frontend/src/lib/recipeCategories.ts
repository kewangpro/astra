/** Shared Recipes / Completed task tabs and membership rules. */

export type TaskTab = {
  id: string;
  label: string;
  /** Direct task_type matches. ``post-training`` is classified via stages/name. */
  types?: string[];
};

export const TASK_TABS: TaskTab[] = [
  { id: "all", label: "All Recipes" },
  { id: "environment-rl", label: "Environment RL", types: ["rl"] },
  {
    id: "reinforcement-fine-tuning",
    label: "Reinforcement fine-tuning",
    types: ["grpo", "dpo"],
  },
  { id: "agentic-rl", label: "Agentic RL", types: ["agrpo"] },
  {
    id: "supervised-fine-tuning",
    label: "Supervised fine-tuning",
    types: ["sft", "mlx_lora", "distill", "rft", "star"],
  },
  {
    id: "continued-pre-training",
    label: "Continued pre-training",
    types: ["cpt", "rpt"],
  },
  { id: "on-policy-distillation", label: "On-policy distillation", types: ["opd"] },
  { id: "calibrated-decision", label: "Calibrated decision", types: ["rlcd"] },
  { id: "prompt-edit", label: "Prompt edit", types: ["prompt"] },
  { id: "classical-ml", label: "Classical ML", types: ["ml"] },
  { id: "retrieval", label: "Retrieval", types: ["embed", "rerank"] },
  {
    id: "generative-recommendation",
    label: "Generative recommendation",
    types: ["hstu"],
  },
  {
    id: "time-series-forecasting",
    label: "Time-series forecasting",
    types: ["lstm"],
  },
];

type StageLike = { task?: unknown; recipe?: unknown };

function stageTasks(content: Record<string, unknown> | null | undefined): string[] {
  const stages = content?.stages;
  if (!Array.isArray(stages)) return [];
  return stages
    .map((s) =>
      s && typeof s === "object"
        ? String((s as StageLike).task || "").toLowerCase()
        : "",
    )
    .filter(Boolean);
}

/**
 * Primary category id for a ``post-training`` multi-stage recipe.
 * Every such recipe must land in a real tab (never only under All).
 */
export function postTrainingCategoryId(
  name: string,
  content?: Record<string, unknown> | null,
): string {
  const n = (name || "").toLowerCase();
  const tasks = stageTasks(content);
  if (
    n.includes("decision") ||
    n.includes("rlcd") ||
    tasks.includes("rlcd")
  ) {
    return "calibrated-decision";
  }
  if (
    tasks.includes("grpo") ||
    tasks.includes("dpo") ||
    n.includes("post_training") ||
    n.includes("post-training") ||
    n.includes("grpo") ||
    n.includes(" dpo") ||
    n.includes("-> dpo") ||
    n.includes("→ dpo")
  ) {
    return "reinforcement-fine-tuning";
  }
  if (tasks.includes("cpt") || tasks.includes("rpt")) {
    return "continued-pre-training";
  }
  if (
    tasks.includes("sft") ||
    tasks.includes("distill") ||
    tasks.includes("rft") ||
    tasks.includes("star")
  ) {
    return "supervised-fine-tuning";
  }
  if (tasks.includes("agrpo")) return "agentic-rl";
  if (tasks.includes("opd")) return "on-policy-distillation";
  // Last resort: still a category, not All-only.
  return "supervised-fine-tuning";
}

/** Direct task_type → tab id (first match). Unknown types → null. */
export function categoryIdForTaskType(taskType: string): string | null {
  const tt = (taskType || "").toLowerCase();
  if (!tt || tt === "post-training") return null;
  for (const tab of TASK_TABS) {
    if (tab.id === "all") continue;
    if (tab.types?.includes(tt)) return tab.id;
  }
  return null;
}

/**
 * Whether a recipe belongs on a Recipes tab.
 * ``post-training`` is classified by name/stages into an existing category.
 */
export function recipeBelongsToTab(
  tabId: string,
  opts: {
    taskType?: string | null;
    name?: string | null;
    content?: Record<string, unknown> | null;
  },
): boolean {
  if (tabId === "all") return true;
  const tt = String(opts.taskType || "").toLowerCase();
  const tab = TASK_TABS.find((t) => t.id === tabId);
  if (!tab) return false;

  if (tt === "post-training") {
    return (
      postTrainingCategoryId(String(opts.name || ""), opts.content) === tabId
    );
  }
  return !!tab.types?.includes(tt);
}

/** Primary category for any recipe (never null — falls back to supervised). */
export function primaryRecipeCategoryId(opts: {
  taskType?: string | null;
  name?: string | null;
  content?: Record<string, unknown> | null;
}): string {
  const tt = String(opts.taskType || "").toLowerCase();
  if (tt === "post-training") {
    return postTrainingCategoryId(String(opts.name || ""), opts.content);
  }
  return categoryIdForTaskType(tt) || "supervised-fine-tuning";
}
