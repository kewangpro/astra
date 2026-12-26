const BASE =
  typeof window !== "undefined"
    ? `http://${window.location.hostname}:8200`
    : "http://localhost:8200";

export interface Mission {
  id: string;
  goal: string;
  task_type: string;
  status: string;
  current_iteration: number;
  best_metric_value: string | null;
  best_metric_iteration: number | null;
  current_metric_value: string | null;
  target_metric: Record<string, number> | null;
  host: string | null;    // which node this mission's sandbox is/was running on
  /** Smoke path-verify: complete on artifacts, not promote metric bars. */
  path_verify?: boolean;
  last_checkpoint_path?: string | null;
  error_log?: string | null;
  autonomy_mode?: string;
  created_at: string;
  updated_at: string;
  completed_at: string | null;  // stamped when the mission reaches COMPLETED/FAILED/STALLED
}

/** Stalled is a finished search — start a new mission instead of resuming. */
export function canStartMission(status: string): boolean {
  return status === "pending" || status === "paused" || status === "failed";
}

export interface ManifestRequirement {
  id: string;
  description: string;
  category: string;
  check_type: string;
  metric_name?: string | null;
  threshold?: number | null;
  operator?: string | null;
  path_pattern?: string | null;
  passed: boolean;
  passed_at?: string | null;
  evidence?: string | null;
}

export interface ManifestRecord {
  version: string;
  mission_id: string;
  generated_at?: string | null;
  requirements: ManifestRequirement[];
}

export interface NodeMission {
  mission_id: string;
  sandbox_id: string | null;
}

export interface ExternalJob {
  pid: string;
  script: string;
  model: string | null;
  adapter_out: string | null;
  elapsed: string | null;
  command: string;
}

export interface NodeStatus {
  host: string;
  is_local: boolean;
  alive: boolean;
  real_available_gb: number | null;
  missions: NodeMission[];
  external_jobs?: ExternalJob[];
}

export interface ApprovalGate {
  id: string;
  mission_id: string;
  gate_type: string;
  status: string;
  payload: Record<string, unknown> | null;
  reviewer_note: string | null;
  created_at: string;
  resolved_at: string | null;
}

export interface AutoApproveResult {
  gate_id: string;
  safe: boolean;
  reason: string;
  classifier: string;
  action: "approved" | "blocked";
}

export interface TelemetryEvent {
  type: string;           // "metric" | "log" | "backfill" | "backfill_complete" | "pivot" | …
  mission_id?: string;
  name?: string;
  value?: number;
  step?: number;
  iteration?: number;
  recorded_at?: string;
  reason?: string;
  /** Present on type=log — e.g. "sandbox" for mirrored Mini stdout. */
  source?: string;
}

export interface ModelRecord {
  id: string;
  name: string;
  domain: string;
  framework?: string | null;
  architecture?: string | null;
  weights_path?: string | null;
  checkpoint_path?: string | null;
  best_metric_name?: string | null;
  best_metric_value?: number | null;
  is_champion: boolean;
  extra_metadata: Record<string, unknown>;
  experiment_id?: string | null;
  created_at: string;
  updated_at: string;
}

export interface TournamentEntry {
  model_id: string;
  name: string;
  checkpoint_path: string;
  mean_score: number;
  std_score: number;
  min_score: number;
  max_score: number;
  win_rate: number;
  scores: number[];
  rank: number;
  env_kwargs?: Record<string, unknown>;
}

export interface TournamentResponse {
  env_id: string;
  episodes: number;
  leaderboard: TournamentEntry[];
  champion_id: string | null;
  suite_id?: string | null;
  suite_rev?: number | null;
}

export interface ModelInferRequest {
  prompt: string;
  max_tokens?: number;
  temperature?: number;
}

export interface ModelInspectResponse {
  model_id: string;
  domain: string;
  surface: string;
  title: string;
  summary: string;
  dataset_id?: string | null;
  dataset_rev?: number | null;
  suite_id?: string | null;
  metrics: Record<string, number>;
  hyperparameters: Record<string, unknown>;
  target_metric?: Record<string, number> | null;
  mission_id?: string | null;
}

export interface ModelInferResponse {
  completion: string;
  prompt_used: string;
  model_id: string;
  latency_ms: number;
  adapter?: string | null;
  base_model?: string | null;
}

export interface Recipe {
  name: string;
  filename: string;
  domain?: string | null;
  version?: string | null;
  description?: string | null;
  created_at?: string | null;
  content: Record<string, unknown>;
  /** platform = Astra recipes/; product = ASTRA_PRODUCT_RECIPES pack */
  source?: "platform" | "product" | string;
  /** use_case key from config when source is product (not hardcoded) */
  product?: string | null;
}

export interface RecipePacks {
  platform_path: string;
  products: string[];
}

export interface RecipeRecord {
  id: string;
  name: string;
  version: string;
  domain: string;
  task_type: string;
  description?: string | null;
  hyperparameters: Record<string, unknown>;
  curriculum?: Record<string, unknown> | null;
  reward_shaping?: Record<string, unknown> | null;
  full_content: Record<string, unknown>;
  mission_id?: string | null;
  parent_recipe_id?: string | null;
  score?: number | null;
  target_metric?: Record<string, number> | null;
  generation: number;
  consecutive_wins: number;
  is_golden: boolean;
  created_at: string;
  updated_at: string;
}

export interface RecipeDispatchResponse {
  mission_id: string;
  status: string;
  recipe: string;
  task_type: string;
  goal: string;
}

async function req<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${BASE}${path}`, {
    headers: { "Content-Type": "application/json" },
    ...init,
  });
  if (!res.ok) {
    let detail = "";
    try {
      const err = await res.json();
      detail = err.detail || err.message || "";
    } catch {}
    throw new Error(detail || `${res.status} ${res.statusText}`);
  }
  return res.json() as Promise<T>;
}

export const api = {
  getMissions: (statusFilter?: string) =>
    req<Mission[]>(statusFilter ? `/missions?status_filter=${encodeURIComponent(statusFilter)}` : "/missions"),
  getNodes: () => req<NodeStatus[]>("/nodes"),
  getMission: (id: string) => req<Mission>(`/missions/${id}`),
  getManifest: (missionId: string) => req<ManifestRecord>(`/missions/${missionId}/manifest`),
  createMission: (goal: string, taskType?: string) =>
    req<Mission>("/missions", {
      method: "POST",
      body: JSON.stringify({ goal, ...(taskType ? { task_type: taskType } : {}) }),
    }),
  runMission: (id: string) =>
    req<{ status: string }>(`/agent/missions/${id}/run`, { method: "POST" }),
  resumeMission: (id: string) =>
    req<{ status: string }>(`/agent/missions/${id}/resume`, { method: "POST" }),
  cancelMission: (id: string) =>
    req<{ status: string }>(`/agent/missions/${id}/cancel`, { method: "POST" }),
  getPendingApprovals: (missionId: string) =>
    req<ApprovalGate[]>(`/approvals?pending_only=true&mission_id=${missionId}`),
  getApprovalHistory: (missionId: string) =>
    req<ApprovalGate[]>(`/approvals?pending_only=false&mission_id=${missionId}`),
  resolveApproval: (approvalId: string, decision: "approved" | "rejected") =>
    req<ApprovalGate>(
      `/approvals/${approvalId}/${decision === "approved" ? "approve" : "reject"}`,
      { method: "POST", body: JSON.stringify({}) }
    ),
  autoApprove: (approvalId: string) =>
    req<AutoApproveResult>(`/approvals/${approvalId}/auto-approve`, { method: "POST" }),

  // Model Registry & Tournament
  getModels: (domain?: string, championOnly?: boolean) => {
    const params = new URLSearchParams();
    if (domain) params.set("domain", domain);
    if (championOnly) params.set("champion_only", "true");
    const qs = params.toString();
    return req<ModelRecord[]>(`/registry/models${qs ? `?${qs}` : ""}`);
  },
  getModel: (id: string) => req<ModelRecord>(`/registry/models/${id}`),
  updateModel: (id: string, payload: Partial<ModelRecord>) =>
    req<ModelRecord>(`/registry/models/${id}`, {
      method: "PATCH",
      body: JSON.stringify(payload),
    }),
  deleteModel: (id: string) =>
    req<void>(`/registry/models/${id}`, { method: "DELETE" }),
  inspectModel: (id: string) =>
    req<ModelInspectResponse>(`/registry/models/${id}/inspect`),
  inferModel: (id: string, body: ModelInferRequest) =>
    req<ModelInferResponse>(`/registry/models/${id}/infer`, {
      method: "POST",
      body: JSON.stringify(body),
    }),
  runTournament: (envId: string, modelIds?: string[], nEpisodes = 5, updateChampion = true) =>
    req<TournamentResponse>("/registry/tournament", {
      method: "POST",
      body: JSON.stringify({
        env_id: envId,
        model_ids: modelIds && modelIds.length > 0 ? modelIds : null,
        n_episodes: nEpisodes,
        update_champion: updateChampion,
      }),
    }),

  // Recipes & Lineage
  getRecipes: () => req<Recipe[]>("/recipes"),
  getRecipePacks: () => req<RecipePacks>("/recipes/packs"),
  getDbRecipes: (domain?: string, goldenOnly?: boolean) => {
    const params = new URLSearchParams();
    if (domain) params.set("domain", domain);
    if (goldenOnly) params.set("golden_only", "true");
    const qs = params.toString();
    return req<RecipeRecord[]>(`/recipes/db${qs ? `?${qs}` : ""}`);
  },
  getRecipe: (name: string) => req<Recipe>(`/recipes/${name}`),
  getRecipeLineage: (id: string) => req<RecipeRecord[]>(`/recipes/${id}/lineage`),
  evolveRecipe: (id: string) =>
    req<{ child: RecipeRecord; parent_id: string }>(`/recipes/${id}/evolve`, {
      method: "POST",
    }),
  dispatchRecipe: (recipeName: string, opts?: { use_case?: string; goal?: string }) =>
    req<RecipeDispatchResponse>(`/recipes/${recipeName}/dispatch`, {
      method: "POST",
      body: JSON.stringify({
        ...(opts?.use_case ? { use_case: opts.use_case } : {}),
        ...(opts?.goal ? { goal: opts.goal } : {}),
      }),
    }),
  deleteRecipe: async (id: string) => {
    const res = await fetch(`${BASE}/recipes/${id}`, { method: "DELETE" });
    if (!res.ok) {
      let detail = "";
      try {
        const err = await res.json();
        detail = err.detail || err.message || "";
      } catch {}
      throw new Error(detail || `${res.status} ${res.statusText}`);
    }
  },
};

