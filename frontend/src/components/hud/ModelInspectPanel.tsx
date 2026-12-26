"use client";

import { useEffect, useState } from "react";
import Link from "next/link";
import { api, ModelRecord } from "@/lib/api";
import { formatRawMetric } from "@/lib/metrics";

interface InspectPayload {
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

const FALLBACK: Record<string, { title: string; summary: string }> = {
  lstm: {
    title: "SPY next-day log-return forecast",
    summary:
      "From-scratch LSTM on frozen SPY daily log returns. Forecasting demo only — not a trading system.",
  },
  hstu: {
    title: "MovieLens-1M next-item recommendation",
    summary:
      "From-scratch HSTU that ranks the next MovieLens item. Held-out Hit Rate@10 is the mission gate.",
  },
  embed: {
    title: "Embedding retrieval",
    summary: "Sentence-transformer checkpoint scored on triplet accuracy.",
  },
  rerank: {
    title: "Cross-encoder reranker",
    summary: "Reranker checkpoint scored on held-out rerank accuracy.",
  },
  ml: {
    title: "Classical ML model",
    summary: "Local scikit-learn checkpoint. Inspect the registered metric and training mission.",
  },
  prompt: {
    title: "Prompt edit artifact",
    summary: "Rule-append prompt variant. There is no weight checkpoint to chat with.",
  },
};

function formatInspectMetric(name: string, value: number): string {
  const n = name.toLowerCase();
  if (
    n.endsWith("_rate") ||
    n.endsWith("_pct") ||
    n.endsWith("_acc") ||
    n.includes("accuracy") ||
    n.startsWith("hr_") ||
    n.startsWith("ndcg_") ||
    n === "precision" ||
    n === "recall" ||
    n === "f1"
  ) {
    return `${(value * 100).toFixed(1)}%`;
  }
  return formatRawMetric(value);
}

function gateMet(name: string, value: number, target: number): boolean {
  const lower =
    name.includes("loss") ||
    name === "mae" ||
    name === "mae_ratio" ||
    name === "brier" ||
    name === "ece" ||
    name === "nll";
  return lower ? value <= target : value >= target;
}

export function ModelInspectPanel({ model }: { model: ModelRecord }) {
  const domain = (model.domain || "").toLowerCase();
  const fallback = FALLBACK[domain] || {
    title: `${domain || "model"} checkpoint`,
    summary: "Inspect the registered metric and training mission. This checkpoint is not a chat model.",
  };
  const [inspect, setInspect] = useState<InspectPayload | null>(null);

  useEffect(() => {
    let cancelled = false;
    api
      .inspectModel(model.id)
      .then((payload) => {
        if (!cancelled) setInspect(payload);
      })
      .catch(() => {
        if (!cancelled) setInspect(null);
      });
    return () => {
      cancelled = true;
    };
  }, [model.id]);

  const title = inspect?.title || fallback.title;
  const summary = inspect?.summary || fallback.summary;
  const metrics = { ...(inspect?.metrics || {}) };
  if (model.best_metric_name && model.best_metric_value != null) {
    metrics[model.best_metric_name] ??= model.best_metric_value;
  }
  const targets = inspect?.target_metric || {};
  const hps = inspect?.hyperparameters || {};
  const missionId =
    inspect?.mission_id ||
    (typeof model.extra_metadata?.mission_id === "string"
      ? model.extra_metadata.mission_id
      : null);
  const dataset =
    inspect?.dataset_id != null
      ? `${inspect.dataset_id}${inspect.dataset_rev != null ? `@${inspect.dataset_rev}` : ""}`
      : null;

  return (
    <div className="bg-[#1e293b] border border-[rgba(20,184,166,0.15)] rounded-lg p-5 space-y-4">
      <div>
        <div className="text-[10px] uppercase tracking-wider text-[#64748b]">Inspect</div>
        <div className="text-sm text-[#e2e8f0] mt-0.5">{title}</div>
        <p className="text-xs text-[#94a3b8] mt-1 leading-relaxed">{summary}</p>
      </div>

      <div className="flex flex-wrap gap-2 text-[10px] text-[#94a3b8]">
        <span className="rounded border border-[#334155] px-2 py-0.5">
          {model.domain} · {model.framework || "local"}
        </span>
        {dataset && (
          <span className="rounded border border-[#334155] px-2 py-0.5 font-mono">
            {dataset}
          </span>
        )}
        {inspect?.suite_id && (
          <span className="rounded border border-[#334155] px-2 py-0.5 font-mono">
            {inspect.suite_id}
          </span>
        )}
      </div>

      {Object.keys(metrics).length > 0 ? (
        <div className="grid grid-cols-2 sm:grid-cols-3 gap-2">
          {Object.entries(metrics).map(([name, value]) => {
            const target = targets[name];
            const met = typeof target === "number" ? gateMet(name, value, target) : null;
            return (
              <div
                key={name}
                className="rounded-md bg-[#0f172a] border border-[#334155] px-3 py-2"
              >
                <div className="text-[10px] uppercase tracking-wider text-[#64748b]">{name}</div>
                <div className="font-mono text-sm text-[#4ade80] mt-0.5">
                  {formatInspectMetric(name, value)}
                </div>
                {typeof target === "number" && (
                  <div className={`text-[10px] mt-0.5 ${met ? "text-[#4ade80]" : "text-[#f87171]"}`}>
                    target {formatInspectMetric(name, target)}
                    {met ? " · met" : " · miss"}
                  </div>
                )}
              </div>
            );
          })}
        </div>
      ) : (
        <div className="text-xs text-[#64748b]">No held-out metrics on this checkpoint yet.</div>
      )}

      {Object.keys(hps).length > 0 && (
        <div>
          <div className="text-[10px] uppercase tracking-wider text-[#64748b] mb-1.5">
            Hyperparameters
          </div>
          <div className="flex flex-wrap gap-1.5">
            {Object.entries(hps).map(([key, value]) => (
              <span
                key={key}
                className="rounded border border-[#334155] bg-[#0f172a] px-2 py-0.5 text-[10px] font-mono text-[#94a3b8]"
              >
                {key} {String(value)}
              </span>
            ))}
          </div>
        </div>
      )}

      {missionId && (
        <Link
          href={`/missions/${missionId}`}
          className="inline-block text-[11px] text-[#14b8a6] hover:underline"
        >
          Open training mission {missionId.slice(0, 8)}
        </Link>
      )}
    </div>
  );
}
