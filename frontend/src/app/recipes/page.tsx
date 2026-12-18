"use client";

import { useEffect, useState } from "react";
import { useRouter } from "next/navigation";
import { api, Recipe, RecipeRecord } from "@/lib/api";
import { getRecipeBrief } from "@/lib/recipeBrief";

type SourceFilter = {
  platform: boolean;
  /** Enabled product use_case keys from ASTRA_PRODUCT_RECIPES */
  products: Record<string, boolean>;
};

const TASK_TABS: { id: string; label: string; types?: string[] }[] = [
  { id: "all", label: "All Recipes" },
  { id: "environment-rl", label: "Environment RL", types: ["rl"] },
  { id: "reinforcement-fine-tuning", label: "Reinforcement fine-tuning", types: ["grpo", "dpo"] },
  { id: "agentic-rl", label: "Agentic RL", types: ["agrpo"] },
  {
    id: "supervised-fine-tuning",
    label: "Supervised fine-tuning",
    types: ["sft", "mlx_lora", "distill", "rft", "star"],
  },
  { id: "continued-pre-training", label: "Continued pre-training", types: ["cpt", "rpt"] },
  { id: "on-policy-distillation", label: "On-policy distillation", types: ["opd"] },
  { id: "calibrated-decision", label: "Calibrated decision", types: ["rlcd"] },
  { id: "prompt-edit", label: "Prompt edit", types: ["prompt"] },
  { id: "classical-ml", label: "Classical ML", types: ["ml"] },
  { id: "retrieval", label: "Retrieval", types: ["embed", "rerank"] },
  { id: "generative-recommendation", label: "Generative recommendation", types: ["hstu"] },
];

function recipeAlgorithm(r: Recipe): string {
  const content = (r.content || {}) as Record<string, unknown>;
  const explicit = content.algorithm;
  if (typeof explicit === "string" && explicit.trim()) return explicit.trim();
  const trainer = content.trainer_type;
  if (typeof trainer === "string" && trainer.trim()) {
    return trainer.trim() === "actor_critic" ? "Actor-Critic" : trainer.trim();
  }
  const taskType = String(content.task_type ?? "").toLowerCase();
  const byWorker: Record<string, string> = {
    grpo: "GRPO",
    agrpo: "Agent GRPO",
    dpo: "DPO",
    sft: "SFT",
    mlx_lora: "SFT",
    distill: "distillation",
    rft: "rejection sampling",
    star: "STaR",
    cpt: "CPT",
    rpt: "RPT",
    opd: "OPD",
    rlcd: "RLCD",
    prompt: "rule append",
    ml: "random forest",
    embed: "embedding",
    rerank: "reranker",
    hstu: "HSTU",
  };
  if (byWorker[taskType]) return byWorker[taskType];
  if (taskType === "rl") {
    const name = r.name.toLowerCase();
    if (name.includes("ppo")) return "PPO";
    if (name.includes("a2c")) return "A2C";
    if (name.includes("sac")) return "SAC";
    if (name.includes("td3")) return "TD3";
    if (name.includes("dqn")) return "DQN";
  }
  return taskType || "RL";
}

function isAutoCrystallized(rec?: RecipeRecord | null, description?: string | null) {
  if (rec && rec.generation >= 1) return true;
  const desc = rec?.description || description || "";
  return desc.startsWith("Auto-crystallized");
}

export default function RecipesPage() {
  const router = useRouter();
  const [recipes, setRecipes] = useState<Recipe[]>([]);
  const [dbRecipes, setDbRecipes] = useState<RecipeRecord[]>([]);
  const [searchQuery, setSearchQuery] = useState<string>("");
  const [activeTab, setActiveTab] = useState<string>("all");
  const [goldenOnly, setGoldenOnly] = useState<boolean>(false);
  const [loading, setLoading] = useState<boolean>(true);
  const [dispatching, setDispatching] = useState<string | null>(null);
  const [configuredProducts, setConfiguredProducts] = useState<string[]>([]);
  const [sourceFilter, setSourceFilter] = useState<SourceFilter>({
    platform: true,
    products: {},
  });

  // Modal states
  const [selectedRecipe, setSelectedRecipe] = useState<Recipe | null>(null);
  const [lineageRecipe, setLineageRecipe] = useState<RecipeRecord | null>(null);
  const [lineageChain, setLineageChain] = useState<RecipeRecord[]>([]);
  const [loadingLineage, setLoadingLineage] = useState<boolean>(false);

  const fetchRecipes = async () => {
    try {
      setLoading(true);
      const [allList, dbList, packs] = await Promise.all([
        api.getRecipes().catch(() => [] as Recipe[]),
        api.getDbRecipes().catch(() => [] as RecipeRecord[]),
        api.getRecipePacks().catch(() => ({ platform_path: "", products: [] as string[] })),
      ]);
      setRecipes(allList);
      setDbRecipes(dbList);
      // Prefer /recipes/packs; fall back to distinct recipe.product from the list
      // so checkboxes still appear if packs endpoint is unavailable (old server).
      const fromPacks = packs.products || [];
      const fromRecipes = Array.from(
        new Set(
          allList
            .filter((r) => r.source === "product" && r.product)
            .map((r) => String(r.product)),
        ),
      ).sort();
      const products = fromPacks.length > 0 ? fromPacks : fromRecipes;
      setConfiguredProducts(products);
      setSourceFilter((prev) => {
        const nextProducts: Record<string, boolean> = {};
        for (const p of products) {
          nextProducts[p] = prev.products[p] ?? true;
        }
        return { platform: prev.platform, products: nextProducts };
      });
    } catch (e) {
      console.error("Failed to load recipes:", e);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchRecipes();
  }, []);

  const handleDispatch = async (recipeName: string, taskType?: string) => {
    try {
      setDispatching(recipeName);
      const recipe = recipes.find((r) => r.name === recipeName);
      const tt = (taskType || String(recipe?.content?.task_type || "")).toLowerCase();
      const needsPlugin = tt && !["rl", "ml", "hstu", "embed", "rerank", "mlx_lora"].includes(tt);
      let opts: { use_case?: string } | undefined;
      if (needsPlugin) {
        const defaultUc = (recipe?.product || "").trim();
        const uc = window.prompt(
          "Product use-case plugin module for this mission:",
          defaultUc,
        );
        if (uc === null) {
          setDispatching(null);
          return;
        }
        if (uc.trim()) opts = { use_case: uc.trim() };
      }
      const res = await api.dispatchRecipe(recipeName, opts);
      if (res.mission_id) {
        router.push(`/missions/${res.mission_id}`);
      }
    } catch (e: any) {
      alert(`Failed to dispatch recipe: ${e.message || e}`);
      setDispatching(null);
    }
  };

  const handleViewLineage = async (rec: RecipeRecord) => {
    setLineageRecipe(rec);
    setLoadingLineage(true);
    try {
      const chain = await api.getRecipeLineage(rec.id);
      setLineageChain(chain);
    } catch (e) {
      console.error("Failed to fetch lineage:", e);
      setLineageChain([rec]);
    } finally {
      setLoadingLineage(false);
    }
  };

  const handleDelete = async (rec: RecipeRecord) => {
    if (!confirm(`Delete auto-crystallized recipe "${rec.name}"?`)) return;
    try {
      await api.deleteRecipe(rec.id);
      if (selectedRecipe?.name === rec.name) setSelectedRecipe(null);
      await fetchRecipes();
    } catch (e: any) {
      alert(`Failed to delete recipe: ${e.message || e}`);
    }
  };

  const platformCount = recipes.filter(
    (r) => (r.source || "platform") !== "product",
  ).length;
  const productCounts: Record<string, number> = {};
  for (const r of recipes) {
    if (r.source === "product" && r.product) {
      productCounts[r.product] = (productCounts[r.product] || 0) + 1;
    }
  }

  // Filter recipes
  const filteredRecipes = recipes.filter((r) => {
    const q = searchQuery.toLowerCase();
    const matchesSearch =
      !q ||
      r.name.toLowerCase().includes(q) ||
      (r.description && r.description.toLowerCase().includes(q)) ||
      (() => {
        const b = getRecipeBrief(r);
        return (
          b.method.toLowerCase().includes(q) || b.eval.toLowerCase().includes(q)
        );
      })() ||
      (r.domain && r.domain.toLowerCase().includes(q));

    if (!matchesSearch) return false;

    const source = r.source || "platform";
    const product = (r.product || "").trim();
    if (source === "product") {
      if (!product || sourceFilter.products[product] === false) return false;
    } else if (!sourceFilter.platform) {
      return false;
    }

    if (activeTab === "all") return true;
    const taskType = String(r.content?.task_type ?? "").toLowerCase();
    const tab = TASK_TABS.find((t) => t.id === activeTab);
    return !!tab?.types?.includes(taskType);
  });

  return (
    <div className="max-w-7xl mx-auto px-6 py-8 space-y-8">
      {/* Header */}
      <div>
        <div className="flex items-center gap-2 mb-1">
          <span className="text-xl">📚</span>
          <h1 className="text-lg font-semibold text-[#e2e8f0] tracking-wide">
            Recipe Library & Lineage Visualizer
          </h1>
        </div>
        <p className="text-xs text-[#94a3b8]">
          Browse canonical YAML training blueprints, inspect genetic mutation lineage, and dispatch 1-click missions.
        </p>
      </div>

      {/* Source origin checkboxes — products from ASTRA_PRODUCT_RECIPES, not hardcoded */}
      <div className="flex flex-wrap items-center gap-4 text-xs text-[#94a3b8]">
        <span className="text-[#64748b] uppercase tracking-wide text-[10px]">Source</span>
        <label className="inline-flex items-center gap-2 cursor-pointer select-none hover:text-[#e2e8f0]">
          <input
            type="checkbox"
            checked={sourceFilter.platform}
            onChange={(e) =>
              setSourceFilter((prev) => ({ ...prev, platform: e.target.checked }))
            }
            className="rounded border-[#334155] bg-[#0f172a] text-[#14b8a6] focus:ring-[#14b8a6]"
          />
          Astra built-in
          <span className="text-[#64748b] tabular-nums">({platformCount})</span>
        </label>
        {configuredProducts.length === 0 ? (
          <span className="text-[10px] text-[#64748b]">
            No product packs (set ASTRA_PRODUCT_RECIPES)
          </span>
        ) : (
          configuredProducts.map((uc) => (
            <label
              key={uc}
              className="inline-flex items-center gap-2 cursor-pointer select-none hover:text-[#e2e8f0]"
            >
              <input
                type="checkbox"
                checked={sourceFilter.products[uc] !== false}
                onChange={(e) =>
                  setSourceFilter((prev) => ({
                    ...prev,
                    products: { ...prev.products, [uc]: e.target.checked },
                  }))
                }
                className="rounded border-[#334155] bg-[#0f172a] text-[#14b8a6] focus:ring-[#14b8a6]"
              />
              {uc}
              <span className="text-[#64748b] tabular-nums">
                ({productCounts[uc] || 0})
              </span>
            </label>
          ))
        )}
        <span className="text-[#64748b] tabular-nums ml-auto">
          {filteredRecipes.length} shown
        </span>
      </div>

      {/* Filter Tabs & Search Bar */}
      <div className="flex flex-col md:flex-row items-stretch md:items-center justify-between gap-4 bg-[#1e293b]/70 border border-[#334155] rounded-lg p-4">
        {/* Domain Tabs */}
        <div className="flex items-center gap-1.5 overflow-x-auto pb-1 md:pb-0">
          {TASK_TABS.map((tab) => (
            <button
              key={tab.id}
              onClick={() => setActiveTab(tab.id)}
              className={`px-3 py-1.5 text-xs rounded transition-colors whitespace-nowrap ${
                activeTab === tab.id
                  ? "bg-[#14b8a6] text-[#0f172a] font-semibold"
                  : "bg-[#0f172a] text-[#94a3b8] hover:text-[#e2e8f0] border border-[#334155]"
              }`}
            >
              {tab.label}
            </button>
          ))}
        </div>

        {/* Search */}
        <div className="relative w-full md:w-72">
          <input
            type="text"
            placeholder="Search recipes, domains, algos..."
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
            className="w-full bg-[#0f172a] border border-[#334155] rounded px-3 py-1.5 text-xs text-[#e2e8f0] placeholder-[#64748b] focus:outline-none focus:border-[#14b8a6]"
          />
          {searchQuery && (
            <button
              onClick={() => setSearchQuery("")}
              className="absolute right-2.5 top-1.5 text-xs text-[#64748b] hover:text-[#94a3b8]"
            >
              ✕
            </button>
          )}
        </div>
      </div>

      {/* Recipe Gallery Grid */}
      {loading ? (
        <div className="py-16 text-center text-xs text-[#64748b]">
          Loading recipe library...
        </div>
      ) : filteredRecipes.length === 0 ? (
        <div className="py-16 text-center border border-dashed border-[#334155] rounded-lg space-y-2">
          <span className="text-2xl">🔍</span>
          <p className="text-xs text-[#94a3b8]">No recipes match your filter.</p>
        </div>
      ) : (
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-5">
          {filteredRecipes.map((r) => {
            const dbMatch = dbRecipes.find((dbR) => dbR.name === r.name);
            const targetMetric = (r.content as any)?.target_metric || dbMatch?.target_metric;
            const targetStr = targetMetric
              ? Object.entries(targetMetric)
                  .map(([k, v]) => `${k}: ${v}`)
                  .join(", ")
              : null;
            const isDispatchingThis = dispatching === r.name;
            const autoCrystallized = isAutoCrystallized(
              dbMatch,
              r.description || ((r.content as any)?.description as string | undefined),
            );
            const brief = getRecipeBrief(r);

            return (
              <div
                key={r.name}
                className="bg-[#1e293b]/70 border border-[#334155] rounded-lg p-5 flex flex-col justify-between min-w-0 overflow-hidden hover:border-[#14b8a6]/40 transition-all hover:shadow-lg hover:shadow-[#14b8a6]/5"
              >
                <div className="min-w-0">
                  <h3 className="text-sm font-semibold text-[#e2e8f0] break-all">
                    {r.name}
                  </h3>
                  <div className="flex flex-wrap items-center gap-1.5 mt-2 mb-2">
                    {autoCrystallized && (
                      <span className="text-[10px] bg-[#0f172a] border border-[#64748b]/40 text-[#94a3b8] px-2 py-0.5 rounded shrink-0">
                        Auto-crystallized
                      </span>
                    )}
                    <span className="text-[10px] bg-[#0f172a] border border-[#334155] text-[#64748b] px-2 py-0.5 rounded shrink-0">
                      {r.source === "product" && r.product
                        ? r.product
                        : "Astra built-in"}
                    </span>
                    <span className="text-[10px] bg-[#0f172a] border border-[#334155] text-[#14b8a6] px-2 py-0.5 rounded font-mono break-all max-w-full">
                      {recipeAlgorithm(r)}
                    </span>
                  </div>

                  <p className="text-xs text-[#94a3b8] line-clamp-3 mb-3 leading-relaxed">
                    {brief.summary}
                  </p>

                  <div className="space-y-2 mb-4">
                    <div>
                      <p className="text-[10px] tracking-widest uppercase text-[#64748b] mb-0.5">
                        Method
                      </p>
                      <p className="text-[11px] text-[#94a3b8] line-clamp-3 leading-relaxed">
                        {brief.method}
                      </p>
                    </div>
                    <div>
                      <p className="text-[10px] tracking-widest uppercase text-[#64748b] mb-0.5">
                        Eval
                      </p>
                      <p className="text-[11px] text-[#94a3b8] line-clamp-3 leading-relaxed">
                        {brief.eval}
                      </p>
                    </div>
                  </div>

                  {/* Target metric pill */}
                  {targetStr && (
                    <div className="mb-4 inline-flex items-center gap-1.5 text-[11px] bg-[#0f172a] border border-[#14b8a6]/30 text-[#14b8a6] px-2.5 py-1 rounded max-w-full min-w-0">
                      <span className="text-xs shrink-0">🎯</span>
                      <span className="font-mono break-all">{targetStr}</span>
                    </div>
                  )}
                </div>

                {/* Card footer / Actions */}
                <div className="pt-4 border-t border-[#334155]/60 flex items-center justify-between gap-2">
                  <div className="flex items-center gap-2">
                    <button
                      onClick={() => setSelectedRecipe(r)}
                      className="text-xs text-[#94a3b8] hover:text-[#e2e8f0] transition-colors"
                    >
                      Details
                    </button>
                    {dbMatch && (
                      <button
                        onClick={() => handleViewLineage(dbMatch)}
                        className="text-xs text-[#a855f7] hover:text-[#c084fc] transition-colors"
                      >
                        Lineage
                      </button>
                    )}
                    {autoCrystallized && dbMatch && (
                      <button
                        onClick={() => handleDelete(dbMatch)}
                        className="text-xs text-[#f87171] hover:text-[#fca5a5] transition-colors"
                      >
                        Delete
                      </button>
                    )}
                  </div>

                  <button
                    onClick={() =>
                      handleDispatch(
                        r.name,
                        (r.content as any)?.task_type || dbMatch?.task_type,
                      )
                    }
                    disabled={isDispatchingThis}
                    className={`px-3 py-1.5 rounded text-xs font-semibold tracking-wider transition-all flex items-center gap-1.5 ${
                      isDispatchingThis
                        ? "bg-[#334155] text-[#94a3b8] cursor-not-allowed"
                        : "bg-[#14b8a6] hover:bg-[#0d9488] text-[#0f172a]"
                    }`}
                  >
                    {isDispatchingThis ? (
                      <>
                        <span className="animate-spin inline-block w-3 h-3 border-2 border-[#94a3b8] border-t-transparent rounded-full" />
                        Launching...
                      </>
                    ) : (
                      <>
                        <span>🚀</span> Dispatch
                      </>
                    )}
                  </button>
                </div>
              </div>
            );
          })}
        </div>
      )}

      {/* Details / YAML Modal */}
      {selectedRecipe && (
        <div className="fixed inset-0 z-50 bg-black/75 backdrop-blur-sm flex items-center justify-center p-4">
          <div className="bg-[#1e293b] border border-[#334155] rounded-xl max-w-2xl w-full max-h-[85vh] flex flex-col shadow-2xl">
            <div className="p-4 border-b border-[#334155] flex items-center justify-between">
              <div>
                <h3 className="text-sm font-semibold text-[#e2e8f0]">
                  {selectedRecipe.name}
                </h3>
                <span className="text-[11px] text-[#64748b]">
                  {selectedRecipe.filename} · {recipeAlgorithm(selectedRecipe)}
                </span>
              </div>
              <button
                onClick={() => setSelectedRecipe(null)}
                className="text-xs text-[#94a3b8] hover:text-[#e2e8f0] p-1"
              >
                ✕
              </button>
            </div>

            <div className="p-4 overflow-y-auto flex-1 space-y-4 bg-[#0f172a]/60">
              {(() => {
                const brief = getRecipeBrief(selectedRecipe);
                return (
                  <div className="space-y-3 text-xs text-[#94a3b8] leading-relaxed">
                    <div>
                      <p className="text-[10px] tracking-widest uppercase text-[#14b8a6] mb-1">
                        Summary
                      </p>
                      <p className="text-[#cbd5e1]">{brief.summary}</p>
                    </div>
                    <div>
                      <p className="text-[10px] tracking-widest uppercase text-[#14b8a6] mb-1">
                        Method
                      </p>
                      <p>{brief.method}</p>
                    </div>
                    <div>
                      <p className="text-[10px] tracking-widest uppercase text-[#14b8a6] mb-1">
                        Eval
                      </p>
                      <p>{brief.eval}</p>
                    </div>
                  </div>
                );
              })()}
              <div>
                <p className="text-[10px] tracking-widest uppercase text-[#64748b] mb-2">
                  Recipe YAML
                </p>
                <pre className="whitespace-pre-wrap font-mono text-xs text-[#cbd5e1] bg-[#0f172a] border border-[#334155] rounded-lg p-3">
                  {JSON.stringify(selectedRecipe.content, null, 2)}
                </pre>
              </div>
            </div>

            <div className="p-4 border-t border-[#334155] flex items-center justify-between">
              <div className="flex items-center gap-3">
                <button
                  onClick={() => setSelectedRecipe(null)}
                  className="text-xs text-[#94a3b8] hover:text-[#e2e8f0]"
                >
                  Close
                </button>
                {(() => {
                  const rec = dbRecipes.find((d) => d.name === selectedRecipe.name);
                  if (!rec || !isAutoCrystallized(rec, selectedRecipe.description)) return null;
                  return (
                    <button
                      onClick={() => handleDelete(rec)}
                      className="text-xs text-[#f87171] hover:text-[#fca5a5]"
                    >
                      Delete
                    </button>
                  );
                })()}
              </div>
              <button
                onClick={() => {
                  const name = selectedRecipe.name;
                  const tt =
                    (selectedRecipe.content as any)?.task_type ||
                    dbRecipes.find((d) => d.name === name)?.task_type;
                  setSelectedRecipe(null);
                  handleDispatch(name, tt);
                }}
                className="px-4 py-2 rounded text-xs font-semibold bg-[#14b8a6] hover:bg-[#0d9488] text-[#0f172a] flex items-center gap-1.5"
              >
                <span>🚀</span> Dispatch Mission Now
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Lineage Visualizer Modal */}
      {lineageRecipe && (
        <div className="fixed inset-0 z-50 bg-black/75 backdrop-blur-sm flex items-center justify-center p-4">
          <div className="bg-[#1e293b] border border-[#334155] rounded-xl max-w-2xl w-full max-h-[85vh] flex flex-col shadow-2xl">
            <div className="p-4 border-b border-[#334155] flex items-center justify-between">
              <div>
                <h3 className="text-sm font-semibold text-[#e2e8f0] flex items-center gap-2">
                  <span>🧬</span> Lineage Ancestry DAG: {lineageRecipe.name}
                </h3>
                <span className="text-[11px] text-[#64748b]">
                  Tracking genetic evolution, parameter mutations, and consecutive generation wins.
                </span>
              </div>
              <button
                onClick={() => setLineageRecipe(null)}
                className="text-xs text-[#94a3b8] hover:text-[#e2e8f0] p-1"
              >
                ✕
              </button>
            </div>

            <div className="p-6 overflow-y-auto flex-1 space-y-6">
              {loadingLineage ? (
                <div className="py-8 text-center text-xs text-[#64748b]">
                  Tracing lineage chain...
                </div>
              ) : (
                <div className="relative pl-6 space-y-6 before:absolute before:left-2 before:top-2 before:bottom-2 before:w-0.5 before:bg-[#334155]">
                  {lineageChain.map((node, idx) => (
                    <div key={node.id} className="relative group">
                      {/* Node dot */}
                      <span className="absolute -left-6 top-1.5 w-4 h-4 rounded-full bg-[#1e293b] border-2 border-[#a855f7] flex items-center justify-center text-[9px] text-[#a855f7] font-bold">
                        {idx + 1}
                      </span>

                      <div className="bg-[#0f172a] border border-[#334155] rounded-lg p-4 space-y-2">
                        <div className="flex items-center justify-between">
                          <span className="text-xs font-semibold text-[#e2e8f0]">
                            {node.name} <span className="text-[10px] text-[#a855f7]">v{node.version}</span>
                          </span>
                          <span className="text-[10px] bg-[#a855f7]/10 text-[#a855f7] border border-[#a855f7]/20 px-2 py-0.5 rounded">
                            Gen {node.generation}
                          </span>
                        </div>

                        {node.score !== null && (
                          <div className="text-xs text-[#4ade80]">
                            Score / Reward: <span className="font-mono">{node.score}</span>
                          </div>
                        )}

                        <div className="text-[11px] text-[#94a3b8] font-mono bg-[#1e293b]/60 p-2 rounded max-h-28 overflow-y-auto">
                          {JSON.stringify(node.hyperparameters, null, 2)}
                        </div>
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </div>

            <div className="p-4 border-t border-[#334155] flex justify-end">
              <button
                onClick={() => setLineageRecipe(null)}
                className="px-4 py-1.5 rounded text-xs text-[#e2e8f0] bg-[#334155] hover:bg-[#475569]"
              >
                Close
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
