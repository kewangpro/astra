"use client";

import { useEffect, useMemo, useState } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { api, ModelRecord, TournamentResponse, TournamentEntry } from "@/lib/api";
import { fmtTs, formatRelativeTime } from "@/lib/date";
import { envIdFromDomain, isPlayableEnv } from "@/lib/playWs";

const ALL_ENV_ID = "__all__";

const BASE_ENV_OPTIONS = [
  { id: "Snake-v0", label: "Snake-v0" },
  { id: "Tetris-v0", label: "Tetris-v0" },
  { id: "MultiTurnAgentGym-v0", label: "Agent Gym (Multi-Turn)" },
  { id: "Game2048-v0", label: "2048 (Lookahead)" },
  { id: "RubiksCube-v0", label: "Rubik's Cube" },
  { id: "MinAtar-Breakout-v0", label: "MinAtar Breakout" },
  { id: "MinAtar-SpaceInvaders-v0", label: "MinAtar Space Invaders" },
  { id: "MinAtar-Asteroids-v0", label: "MinAtar Asteroids" },
  { id: "MinAtar-Freeway-v0", label: "MinAtar Freeway" },
  { id: "MinAtar-Seaquest-v0", label: "MinAtar Seaquest" },
  { id: "MinAtar-Asterix-v0", label: "MinAtar Asterix" },
  { id: "GridPacMan-v0", label: "Grid Pac-Man" },
  { id: "routing", label: "Routing (LoRA)" },
  { id: "nlp", label: "NLP / LM (LoRA)" },
];

const DOMAIN_LABELS: Record<string, string> = {
  star: "STaR (LoRA)",
  rlcd: "RLCD (LoRA)",
  agrpo: "Agent GRPO (LoRA)",
  cpt: "CPT (LoRA)",
  rpt: "RPT (LoRA)",
  hstu: "HSTU (Recommender)",
  embed: "Embedding",
  rerank: "Reranker",
  ml: "Classical ML",
  prompt: "Prompt Edit",
};

const METRIC_RANKED_DOMAINS = new Set([
  "routing",
  "star",
  "nlp",
  "language",
  "text",
  "llm",
  "rlcd",
  "agrpo",
  "cpt",
  "rpt",
  "hstu",
  "embed",
  "rerank",
  "ml",
  "prompt",
]);

const LORA_DOMAINS = new Set([
  "routing",
  "star",
  "nlp",
  "language",
  "text",
  "llm",
  "rlcd",
  "agrpo",
  "cpt",
  "rpt",
]);

function isLmArena(envId: string): boolean {
  const d = envId.toLowerCase().trim();
  return METRIC_RANKED_DOMAINS.has(d) || d.startsWith("nlp") || d.includes("routing");
}

function isLoraDomain(domain: string): boolean {
  const d = domain.toLowerCase().trim();
  return LORA_DOMAINS.has(d) || d.startsWith("nlp") || d.includes("routing");
}

function modelMatchesEnv(m: ModelRecord, envId: string): boolean {
  if (envId === ALL_ENV_ID) return true;
  if (isLmArena(envId)) {
    const d = m.domain.toLowerCase().trim();
    const target = envId.toLowerCase().trim();
    if (target === "routing") return d.includes("routing");
    if (target === "nlp") return d.includes("nlp");
    return d === target || d.includes(target);
  }
  return envIdFromDomain(m.domain) === envId;
}

export default function ModelsPage() {
  const router = useRouter();
  const [models, setModels] = useState<ModelRecord[]>([]);
  const [selectedEnv, setSelectedEnv] = useState<string>(ALL_ENV_ID);
  const [episodes, setEpisodes] = useState<number>(5);
  const [loading, setLoading] = useState<boolean>(true);
  const [tournamentRunning, setTournamentRunning] = useState<boolean>(false);
  const [tournamentResult, setTournamentResult] = useState<TournamentResponse | null>(null);
  const [tournamentError, setTournamentError] = useState<string | null>(null);
  const [selectedModelIds, setSelectedModelIds] = useState<string[]>([]);

  const fetchModels = async () => {
    try {
      setLoading(true);
      const data = await api.getModels();
      setModels(data);
    } catch (e) {
      console.error("Failed to load models:", e);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchModels();
  }, []);

  const handleRunTournament = async () => {
    if (selectedEnv === ALL_ENV_ID) return;
    try {
      setTournamentRunning(true);
      setTournamentError(null);
      const res = await api.runTournament(
        selectedEnv,
        selectedModelIds.length > 0 ? selectedModelIds : undefined,
        isLmArena(selectedEnv) ? 1 : episodes,
        true
      );
      setTournamentResult(res);
      fetchModels();
    } catch (e: any) {
      setTournamentError(e.message || "Failed to execute tournament match");
    } finally {
      setTournamentRunning(false);
    }
  };

  const handleSetChampion = async (id: string) => {
    try {
      await api.updateModel(id, { is_champion: true });
      fetchModels();
    } catch (e) {
      console.error("Failed to set champion:", e);
    }
  };

  const handleDeleteModel = async (id: string) => {
    if (!confirm("Delete this model record from the registry?")) return;
    try {
      await api.deleteModel(id);
      fetchModels();
    } catch (e) {
      console.error("Failed to delete model:", e);
    }
  };

  const envOptions = useMemo(() => {
    const extras = new Map<string, string>();
    for (const m of models) {
      const covered = BASE_ENV_OPTIONS.some((opt) => modelMatchesEnv(m, opt.id));
      if (!covered) {
        const canonical = envIdFromDomain(m.domain).trim() || m.domain.trim();
        const key = canonical.toLowerCase();
        if (canonical && !extras.has(key)) {
          extras.set(key, canonical);
        }
      }
    }
    const extraOpts = Array.from(extras.values())
      .sort((a, b) => a.localeCompare(b))
      .map((id) => ({
        id,
        label: DOMAIN_LABELS[id.toLowerCase()] ?? id,
      }));
    const all = [
      { id: ALL_ENV_ID, label: "All Models" },
      ...BASE_ENV_OPTIONS,
      ...extraOpts,
    ];
    return all.map((opt) => ({
      ...opt,
      count: models.filter((m) => modelMatchesEnv(m, opt.id)).length,
    }));
  }, [models]);

  const filteredModels = models.filter((m) => modelMatchesEnv(m, selectedEnv));
  const envLabel =
    envOptions.find((e) => e.id === selectedEnv)?.label ?? selectedEnv;
  const isAllSelected = selectedEnv === ALL_ENV_ID;

  return (
    <div className="max-w-7xl mx-auto px-6 py-8 space-y-8">
      {/* Header */}
      <div>
        <div className="flex items-center gap-2 mb-1">
          <span className="text-xl">🏆</span>
          <h1 className="text-lg font-semibold text-[#e2e8f0] tracking-wide">
            Models
          </h1>
        </div>
        <p className="text-xs text-[#94a3b8]">
          Play and inference. Missions train; models run the checkpoint.
        </p>
      </div>

      {/* Tournament Arena Section */}
      <div className="bg-[#1e293b]/70 border border-[#334155] rounded-lg p-6 space-y-6">
        <div className="flex items-center justify-between">
          <div>
            <h2 className="text-sm font-semibold text-[#e2e8f0] flex items-center gap-2">
              <span className="inline-block w-2 h-2 rounded-full bg-[#14b8a6]" />
              Tournament Head-to-Head Arena
            </h2>
            <p className="text-xs text-[#94a3b8] mt-0.5">
              {isAllSelected
                ? "Select a specific environment or domain below to run a head-to-head tournament."
                : isLmArena(selectedEnv)
                ? "Rank adapters & models by registered suite metrics (pass_rate / reward_rate / eval_loss / brier / hr_at_10)."
                : "Simulate identical fixed environment seeds across candidate policies."}
            </p>
          </div>
          <button
            onClick={handleRunTournament}
            disabled={tournamentRunning || isAllSelected}
            title={isAllSelected ? "Select a specific Target Environment to run a tournament" : undefined}
            className={`px-4 py-2 rounded text-xs font-semibold tracking-wider transition-all flex items-center gap-2 ${
              tournamentRunning || isAllSelected
                ? "bg-[#334155] text-[#94a3b8] cursor-not-allowed"
                : "bg-[#14b8a6] hover:bg-[#0d9488] text-[#0f172a] shadow-lg shadow-[#14b8a6]/20"
            }`}
          >
            {tournamentRunning ? (
              <>
                <span className="animate-spin inline-block w-3.5 h-3.5 border-2 border-[#94a3b8] border-t-transparent rounded-full" />
                Simulating Matches...
              </>
            ) : (
              <>
                <span>⚔️</span> Run Tournament Match
              </>
            )}
          </button>
        </div>

        {/* Controls */}
        <div className="grid grid-cols-1 md:grid-cols-3 gap-4 pt-2 border-t border-[#334155]/50">
          <div>
            <label className="block text-[11px] uppercase tracking-wider text-[#94a3b8] mb-1.5">
              Target Environment
            </label>
            <select
              value={selectedEnv}
              onChange={(e) => {
                setSelectedEnv(e.target.value);
                setTournamentResult(null);
                setTournamentError(null);
                setSelectedModelIds([]);
              }}
              className="w-full bg-[#0f172a] border border-[#334155] rounded px-3 py-2 text-xs text-[#e2e8f0] focus:outline-none focus:border-[#14b8a6]"
            >
              {envOptions.map((env) => (
                <option key={env.id} value={env.id}>
                  {env.label} ({env.count})
                </option>
              ))}
            </select>
          </div>

          <div>
            <label className="block text-[11px] uppercase tracking-wider text-[#94a3b8] mb-1.5">
              {isAllSelected
                ? "Tournament Mode"
                : isLmArena(selectedEnv)
                ? "Scoring"
                : "Evaluation Episodes (Fixed Seeds)"}
            </label>
            {isAllSelected ? (
              <p className="text-xs text-[#64748b] pt-1">
                Pick a specific environment or LM domain to enable tournament matching.
              </p>
            ) : isLmArena(selectedEnv) ? (
              <p className="text-xs text-[#64748b] pt-1">
                One suite score per model from the registry (pass_rate / reward_rate × 100, 100/(1+eval_loss), or 100/(1+brier)).
              </p>
            ) : (
              <div className="flex items-center gap-2">
                {[3, 5, 10, 20].map((num) => (
                  <button
                    key={num}
                    type="button"
                    onClick={() => setEpisodes(num)}
                    className={`flex-1 py-1.5 text-xs rounded border transition-colors ${
                      episodes === num
                        ? "bg-[#14b8a6]/20 border-[#14b8a6] text-[#14b8a6] font-medium"
                        : "bg-[#0f172a] border-[#334155] text-[#94a3b8] hover:text-[#e2e8f0]"
                    }`}
                  >
                    {num} eps
                  </button>
                ))}
              </div>
            )}
          </div>

          <div>
            <label className="block text-[11px] uppercase tracking-wider text-[#94a3b8] mb-1.5">
              Candidate Selection
            </label>
            <p className="text-xs text-[#64748b] pt-1">
              {isAllSelected
                ? <>Showing all <code className="text-[#14b8a6] font-mono">{models.length}</code> registered checkpoints across every environment and domain.</>
                : isLmArena(selectedEnv)
                ? <>Auto-selects registry rows whose domain matches <code className="text-[#14b8a6] font-mono">{selectedEnv}</code> (Mini <code className="text-[#14b8a6] font-mono">adapters/</code> paths OK).</>
                : <>Auto-discovers checkpoints in <code className="text-[#14b8a6] font-mono">data/missions/</code> and registry.</>}
            </p>
          </div>
        </div>

        {/* Tournament Error Message */}
        {tournamentError && (
          <div className="bg-[#f87171]/10 border border-[#f87171]/30 rounded p-3 text-xs text-[#f87171]">
            ⚠️ {tournamentError}
          </div>
        )}

        {/* Tournament Results Leaderboard */}
        {tournamentResult && (
          <div className="space-y-4 pt-4 border-t border-[#334155]/60">
            <div className="flex items-center justify-between">
              <span className="text-xs uppercase tracking-widest text-[#94a3b8]">
                Leaderboard Results ({tournamentResult.env_id} · {tournamentResult.episodes} episodes)
              </span>
              {tournamentResult.champion_id ? (
                <span className="text-xs text-[#fbbf24] bg-[#fbbf24]/10 border border-[#fbbf24]/30 px-2.5 py-0.5 rounded-full flex items-center gap-1.5">
                  <span>👑</span> Champion:{" "}
                  {tournamentResult.leaderboard.find(
                    (e: TournamentEntry) => e.model_id === tournamentResult.champion_id
                  )?.name || tournamentResult.champion_id}
                </span>
              ) : (
                tournamentResult.leaderboard.length > 1 && (
                  <span className="text-xs text-[#94a3b8] bg-[#334155]/40 border border-[#334155] px-2.5 py-0.5 rounded-full">
                    Tie — no champion
                  </span>
                )
              )}
            </div>

            <div className="grid grid-cols-1 gap-3">
              {tournamentResult.leaderboard.map((entry: TournamentEntry) => {
                const isChampion =
                  !!tournamentResult.champion_id &&
                  entry.model_id === tournamentResult.champion_id;
                // Only medal non-tied placement when there is a unique champion.
                const isSecond = !!tournamentResult.champion_id && entry.rank === 2;
                const isThird = !!tournamentResult.champion_id && entry.rank === 3;
                return (
                  <div
                    key={entry.model_id}
                    className={`p-4 rounded-lg border transition-all ${
                      isChampion
                        ? "bg-[#14b8a6]/10 border-[#14b8a6]/40 shadow-md shadow-[#14b8a6]/5"
                        : "bg-[#0f172a]/60 border-[#334155]/60"
                    }`}
                  >
                    <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
                      <div className="flex items-center gap-3">
                        <span
                          className={`w-7 h-7 rounded-full flex items-center justify-center font-bold text-xs ${
                            isChampion
                              ? "bg-[#fbbf24] text-[#0f172a]"
                              : isSecond
                              ? "bg-[#94a3b8] text-[#0f172a]"
                              : isThird
                              ? "bg-[#b45309] text-[#e2e8f0]"
                              : "bg-[#334155] text-[#94a3b8]"
                          }`}
                        >
                          {entry.rank}
                        </span>
                        <div>
                          <div className="flex items-center gap-2">
                            {/^[0-9a-f-]{36}$/i.test(entry.model_id) ? (
                              <Link
                                href={`/models/${entry.model_id}`}
                                className="text-sm font-medium text-[#e2e8f0] hover:text-[#14b8a6]"
                              >
                                {entry.name}
                              </Link>
                            ) : (
                              <span className="text-sm font-medium text-[#e2e8f0]">
                                {entry.name}
                              </span>
                            )}
                            {isChampion && (
                              <span className="text-[10px] bg-[#fbbf24]/20 text-[#fbbf24] px-2 py-0.5 rounded">
                                Winner
                              </span>
                            )}
                          </div>
                          <span className="text-[11px] text-[#64748b] font-mono">
                            {entry.checkpoint_path}
                          </span>
                          {entry.env_kwargs && Object.keys(entry.env_kwargs).length > 0 && (
                            <span className="block text-[10px] text-[#64748b]">
                              env: {Object.entries(entry.env_kwargs).map(([k, v]) => `${k}=${v}`).join(" · ")}
                            </span>
                          )}
                        </div>
                      </div>

                      {/* Stats */}
                      <div className="flex items-center gap-6 text-xs">
                        <div>
                          <span className="text-[#64748b] text-[10px] block uppercase">Mean Score</span>
                          <span className="text-sm font-semibold text-[#14b8a6]">
                            {entry.mean_score.toFixed(1)} <span className="text-[10px] text-[#64748b]">±{entry.std_score.toFixed(1)}</span>
                          </span>
                        </div>
                        <div>
                          <span className="text-[#64748b] text-[10px] block uppercase">Min / Max</span>
                          <span className="text-xs text-[#e2e8f0] font-mono">
                            {entry.min_score.toFixed(0)} - {entry.max_score.toFixed(0)}
                          </span>
                        </div>
                        <div>
                          <span className="text-[#64748b] text-[10px] block uppercase">Win Rate</span>
                          <span className="text-xs font-semibold text-[#a855f7]">
                            {(entry.win_rate * 100).toFixed(0)}%
                          </span>
                        </div>
                      </div>
                    </div>

                    {/* Per-Episode Scores Bar */}
                    <div className="mt-3 pt-2 border-t border-[#334155]/40 flex items-center gap-2">
                      <span className="text-[10px] text-[#64748b] uppercase tracking-wider">Per Seed:</span>
                      <div className="flex items-center gap-1.5 flex-wrap">
                        {entry.scores.map((s, idx) => (
                          <span
                            key={idx}
                            className="text-[11px] font-mono bg-[#1e293b] border border-[#334155] px-1.5 py-0.5 rounded text-[#cbd5e1]"
                          >
                            ep{idx + 1}: {s.toFixed(0)}
                          </span>
                        ))}
                      </div>
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        )}
      </div>

      {/* Model Records Table Section */}
      <div className="bg-[#1e293b]/70 border border-[#334155] rounded-lg p-6 space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
          <div>
            <h2 className="text-sm font-semibold text-[#e2e8f0]">
              Checkpoints
            </h2>
            <p className="text-xs text-[#94a3b8] mt-0.5">
              {isAllSelected
                ? "Showing all registered models across every environment and domain. Open a card to play or infer."
                : `Filtered by Target Environment · ${envLabel}. Open a card to play or infer.`}
            </p>
          </div>
          <span className="text-[11px] text-[#64748b] font-mono">
            {filteredModels.length}/{models.length}
          </span>
        </div>

        {loading ? (
          <div className="py-8 text-center text-xs text-[#64748b]">
            Loading registry models...
          </div>
        ) : filteredModels.length === 0 ? (
          <div className="py-8 text-center border border-dashed border-[#334155] rounded-lg space-y-2">
            <span className="text-2xl">🤖</span>
            <p className="text-xs text-[#94a3b8]">
              No model records for {envLabel}.
            </p>
            <p className="text-[11px] text-[#64748b] max-w-md mx-auto">
              Completed missions automatically register champion checkpoints. Change Target Environment above, or run the Tournament Arena to evaluate checkpoints in <code className="text-[#14b8a6]">runs/</code>.
            </p>
          </div>
        ) : (
          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-3">
            {filteredModels.map((m) => {
              const playable = isPlayableEnv(envIdFromDomain(m.domain));
              const actionLabel = playable
                ? "Play →"
                : isLoraDomain(m.domain)
                ? "Infer →"
                : "Inspect →";
              return (
                <article
                  key={m.id}
                  role="link"
                  tabIndex={0}
                  onClick={() => router.push(`/models/${m.id}`)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" || e.key === " ") {
                      e.preventDefault();
                      router.push(`/models/${m.id}`);
                    }
                  }}
                  className={`block rounded-lg border p-4 cursor-pointer transition-colors hover:border-[#14b8a6]/50 hover:bg-[#0f172a]/50 ${
                    m.is_champion
                      ? "border-[#fbbf24]/40 bg-[#fbbf24]/5"
                      : "border-[#334155]/70 bg-[#0f172a]/40"
                  }`}
                >
                  <div className="flex items-start justify-between gap-2">
                    <div className="min-w-0">
                      <div className="flex items-center gap-2 flex-wrap">
                        <span className="text-sm font-medium text-[#e2e8f0] truncate">
                          {m.name}
                        </span>
                        {m.is_champion && (
                          <span className="text-[10px] bg-[#fbbf24]/20 text-[#fbbf24] border border-[#fbbf24]/30 px-1.5 py-0.5 rounded shrink-0">
                            Champion
                          </span>
                        )}
                      </div>
                      <span className="inline-block mt-1.5 bg-[#0f172a] border border-[#334155] px-2 py-0.5 rounded text-[11px] text-[#14b8a6]">
                        {m.domain}
                      </span>
                    </div>
                    <span className="text-[10px] text-[#64748b] shrink-0">
                      {actionLabel}
                    </span>
                  </div>
                  <div className="mt-3 flex items-end justify-between gap-2">
                    <div>
                      <div className="text-[10px] text-[#64748b]">
                        {m.framework || "PyTorch"} / {m.architecture || "Custom"}
                      </div>
                      {m.best_metric_name ? (
                        <div className="font-mono text-[#4ade80] text-xs mt-0.5">
                          {m.best_metric_name}={m.best_metric_value ?? "-"}
                        </div>
                      ) : (
                        <div className="text-[#64748b] text-xs mt-0.5">No metric yet</div>
                      )}
                      {m.created_at && (
                        <div
                          className="text-[10px] text-[#64748b] mt-1"
                          title={`Trained ${fmtTs(m.created_at)}`}
                        >
                          Trained {formatRelativeTime(m.created_at)}
                        </div>
                      )}
                    </div>
                    <div className="flex gap-2">
                      {!m.is_champion && (
                        <button
                          type="button"
                          onClick={(e) => {
                            e.preventDefault();
                            e.stopPropagation();
                            handleSetChampion(m.id);
                          }}
                          className="text-[11px] text-[#fbbf24] hover:text-[#fde68a]"
                        >
                          Crown
                        </button>
                      )}
                      <button
                        type="button"
                        onClick={(e) => {
                          e.preventDefault();
                          e.stopPropagation();
                          handleDeleteModel(m.id);
                        }}
                        className="text-[11px] text-[#f87171] hover:text-[#fca5a5]"
                      >
                        Delete
                      </button>
                    </div>
                  </div>
                </article>
              );
            })}
          </div>
        )}
      </div>
    </div>
  );
}
