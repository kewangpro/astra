"use client";

import {
  LineChart, Line, ResponsiveContainer, Tooltip, ReferenceLine, YAxis,
} from "recharts";
import type { ManifestRequirement, Mission, TelemetryEvent } from "@/lib/api";
import { useMissionManifest } from "@/lib/hooks/useMissions";

interface Props {
  mission: Mission;
  events?: TelemetryEvent[];
}

function requirementLabel(req: ManifestRequirement): string {
  if (req.check_type === "no_sandbox_error") return "Sandbox clean";
  if (req.check_type === "file_exists") {
    const pat = (req.path_pattern || "").toLowerCase();
    if (pat.includes("experiment_manifest")) return "experiment_manifest";
    if (pat.includes("checkpoint") || pat.includes("best") || pat.includes("model")) {
      return "Checkpoint";
    }
  }
  if (req.check_type === "metric_threshold" && req.metric_name) {
    return req.metric_name;
  }
  return req.description || req.id;
}

function PathVerifyPanel({ mission }: { mission: Mission }) {
  const { data: manifest } = useMissionManifest(mission.id);
  const reqs = manifest?.requirements ?? [];
  const passed = reqs.filter((r) => r.passed).length;
  const total = reqs.length;
  const complete =
    mission.status === "completed" || (total > 0 && passed === total);

  const tm = mission.target_metric;
  const metricHint = (() => {
    if (!tm || Object.keys(tm).length === 0 || mission.best_metric_value == null) {
      return null;
    }
    const [name, targetVal] = Object.entries(tm)[0];
    const raw = parseFloat(mission.best_metric_value);
    if (Number.isNaN(raw)) return null;
    const val = isPercentageMetric(name, Number(targetVal))
      ? `${(raw * 100).toFixed(1)}%`
      : raw.toFixed(3);
    return `${name} ${val} (informational)`;
  })();

  return (
    <div className="bg-[#1e293b] border border-[rgba(20,184,166,0.15)] rounded-lg p-5">
      <div className="flex items-baseline justify-between mb-3 gap-2">
        <span className="text-xs text-[#94a3b8] tracking-widest uppercase">
          Path verify
        </span>
        <span className="text-[#94a3b8] text-[10px] text-right tabular-nums">
          {total > 0 ? `${passed}/${total} requirements` : "waiting for checklist"}
        </span>
      </div>

      <ul className="space-y-2 mb-3">
        {reqs.length > 0 ? (
          reqs.map((req) => (
            <li key={req.id} className="flex items-start gap-2 text-sm">
              <span
                className="mt-0.5 shrink-0 text-xs"
                style={{ color: req.passed ? "#4ade80" : "#64748b" }}
              >
                {req.passed ? "✓" : "○"}
              </span>
              <span className={req.passed ? "text-[#e2e8f0]" : "text-[#94a3b8]"}>
                {requirementLabel(req)}
              </span>
            </li>
          ))
        ) : (
          <li className="text-sm text-[#64748b]">Requirements pending…</li>
        )}
      </ul>

      <div
        className="text-xs font-medium mb-1"
        style={{ color: complete ? "#4ade80" : "#94a3b8" }}
      >
        {complete
          ? `Path verify complete · ${passed || total}/${total || passed || "—"}`
          : "Completion bar is artifacts, not the recipe metric"}
      </div>
      {metricHint && (
        <div className="text-[10px] text-[#64748b] tabular-nums">{metricHint}</div>
      )}
    </div>
  );
}


function ArcGauge({ pct, achieved }: { pct: number; achieved: boolean }) {
  const R = 40;
  const cx = 58;
  const cy = 47;
  const startAngle = 195;
  const totalAngle = 210;

  function polar(angleDeg: number, r = R) {
    const rad = ((angleDeg - 90) * Math.PI) / 180;
    return { x: cx + r * Math.cos(rad), y: cy + r * Math.sin(rad) };
  }

  const start = polar(startAngle);
  const end = polar(startAngle + totalAngle);
  const fillEnd = polar(startAngle + totalAngle * Math.min(pct / 100, 1));
  const largeArc = totalAngle > 180 ? 1 : 0;
  const fillLarge = totalAngle * (pct / 100) > 180 ? 1 : 0;

  const trackPath = `M ${start.x} ${start.y} A ${R} ${R} 0 ${largeArc} 1 ${end.x} ${end.y}`;
  const fillPath =
    pct > 0
      ? `M ${start.x} ${start.y} A ${R} ${R} 0 ${fillLarge} 1 ${fillEnd.x} ${fillEnd.y}`
      : null;

  const strokeColor = achieved ? "#4ade80" : "#14b8a6";
  const glowColor = achieved ? "rgba(74,222,128,0.4)" : "rgba(20,184,166,0.4)";

  return (
    <svg width="128" height="88" viewBox="0 0 128 88" fill="none">
      <defs>
        <filter id="glow">
          <feGaussianBlur stdDeviation="2.5" result="blur" />
          <feMerge>
            <feMergeNode in="blur" />
            <feMergeNode in="SourceGraphic" />
          </feMerge>
        </filter>
      </defs>
      <path
        d={trackPath}
        stroke="rgba(255,255,255,0.05)"
        strokeWidth="6"
        strokeLinecap="round"
        fill="none"
      />
      {fillPath && (
        <path
          d={fillPath}
          stroke={strokeColor}
          strokeWidth="6"
          strokeLinecap="round"
          fill="none"
          filter="url(#glow)"
          style={{ filter: `drop-shadow(0 0 6px ${glowColor})` }}
        />
      )}
      <circle cx={end.x} cy={end.y} r="2" fill="rgba(20,184,166,0.3)" />
    </svg>
  );
}

function isLowerBetterMetric(name: string): boolean {
  const n = name.toLowerCase();
  return n.includes("loss") || n.includes("perplexity") || n.includes("error") || n === "cost"
    || n === "brier" || n === "ece" || n === "nll";
}

function isPercentageMetric(name: string, targetVal: number): boolean {
  const n = name.toLowerCase();
  if (n.endsWith("_rate") || n.endsWith("_pct") || n.includes("accuracy") || n === "precision" || n === "recall" || n === "f1") {
    return true;
  }
  if (isLowerBetterMetric(name) || n.includes("reward") || n.includes("score") || n.includes("cleared") || n.includes("eaten")) {
    return false;
  }
  return targetVal <= 1.0;
}

export function MetricGap({ mission, events = [] }: Props) {
  if (mission.path_verify) {
    return <PathVerifyPanel mission={mission} />;
  }

  const tm = mission.target_metric;
  const [metricName, targetValue] = tm && Object.keys(tm).length > 0
    ? [Object.keys(tm)[0], Object.values(tm)[0] as number]
    : (() => {
        const match = mission.goal?.match(/(\d+(?:\.\d+)?)\s*%/);
        const val = match ? parseFloat(match[1]) / 100 : 1.0;
        return ["metric", val];
      })();

  const isLowerBetter = isLowerBetterMetric(metricName);
  const isPercent = isPercentageMetric(metricName, targetValue);
  const isRaw = !isPercent;

  const best = parseFloat(mission.best_metric_value ?? "0");
  const bestIter = mission.best_metric_iteration ?? null;
  const current = mission.current_metric_value != null
    ? parseFloat(mission.current_metric_value)
    : null;
  const currentIter = mission.current_iteration;

  // For raw positive targets (e.g. lines_cleared=20), clamp best to [0, ∞) so a
  // contaminated mean_reward seed doesn't show -600% of target.
  const displayBest = isLowerBetter ? best : (isRaw ? Math.max(0, best) : best);

  let achieved = false;
  let gap = 0;
  let pct = 0;

  if (mission.best_metric_value == null) {
    achieved = false;
    gap = targetValue;
    pct = 0;
  } else if (isLowerBetter) {
    achieved = displayBest <= targetValue;
    gap = Math.max(0, displayBest - targetValue);
    if (achieved) {
      pct = 100;
    } else if (displayBest <= 0) {
      pct = 100;
    } else {
      pct = Math.min(100, Math.max(0, (targetValue / displayBest) * 100));
    }
  } else {
    achieved = displayBest >= targetValue;
    gap = Math.max(0, targetValue - displayBest);
    pct = targetValue > 0 ? Math.min(100, Math.max(0, (displayBest / targetValue) * 100)) : 0;
  }

  const fmt = (v: number) =>
    isRaw
      ? (Number.isInteger(v) ? v.toFixed(0) : v.toFixed(v >= 10 ? 1 : 2))
      : `${(v * 100).toFixed(1)}%`;
  const formatTarget = isRaw
    ? (Number.isInteger(targetValue) ? targetValue.toFixed(0) : targetValue.toFixed(1))
    : `${(targetValue * 100).toFixed(0)}%`;
  const formatGap = isRaw
    ? (isLowerBetter ? `+${gap.toFixed(gap >= 10 ? 1 : 2)} to close` : `−${gap.toFixed(gap >= 10 ? 1 : 2)} to close`)
    : `−${(gap * 100).toFixed(2)}% to close`;


  // Build sparkline: one point per iteration (best value within that iteration).
  // Raw mean_reward telemetry posts every 2048 steps (~1000 pts/iter), which
  // makes the line look like a filled area. Strict per-iteration aggregation
  // keeps the sparkline clean regardless of metric type.
  const sparkData = (() => {
    const byIter = new Map<number, { step: number; value: number; iteration: number }>();
    for (const e of events) {
      if ((e.type !== "metric" && e.type !== "backfill") || e.name !== metricName) continue;
      const iterCutoff = mission.status === "running" ? currentIter : currentIter + 1;
      if (e.iteration == null || e.value == null || e.iteration >= iterCutoff) continue;
      const iter = e.iteration;
      const val = e.value as number;
      const existing = byIter.get(iter);
      const isBetter = !existing || (isLowerBetter ? val < existing.value : val > existing.value);
      if (isBetter)
        byIter.set(iter, { step: e.step ?? iter, value: val, iteration: iter });
    }
    return Array.from(byIter.values()).sort((a, b) => a.iteration - b.iteration);
  })();

  const hasSparkData = sparkData.length >= 1;

  // Mid-run live eval from WS/telemetry — does not move the arc (DB still owns
  // best/current until iteration bookkeeping). Hint only while running.
  const liveEval = (() => {
    if (mission.status !== "running") return null;
    for (let i = events.length - 1; i >= 0; i--) {
      const e = events[i];
      if (
        (e.type === "metric" || e.type === "backfill") &&
        e.name === metricName &&
        e.value != null
      ) {
        return { value: e.value as number, step: e.step ?? null };
      }
    }
    if (current != null && Number.isFinite(current)) {
      return { value: current, step: null as number | null };
    }
    return null;
  })();

  return (
    <div className="bg-[#1e293b] border border-[rgba(20,184,166,0.15)] rounded-lg p-5">
      {/* Header */}
      <div className="flex items-baseline justify-between mb-3 gap-2">
        <span className="text-xs text-[#94a3b8] tracking-widest uppercase">Metric Gap</span>
        <span className="text-[#94a3b8] text-[10px] text-right">
          {metricName} · target {formatTarget}
          {liveEval && (
            <span className="block text-[#64748b] mt-0.5 tabular-nums">
              live eval {fmt(liveEval.value)}
              {liveEval.step != null ? ` @ step ${liveEval.step}` : ""}
            </span>
          )}
        </span>
      </div>

      <div className="flex items-center gap-4">
        {/* Arc gauge + gap summary below it */}
        <div className="shrink-0 flex flex-col items-center gap-1">
          <div className="relative">
            <ArcGauge pct={pct} achieved={achieved} />
            <div className="absolute inset-0 flex flex-col items-center justify-center pt-1">
              <span
                className="text-2xl font-semibold leading-none"
                style={{ color: achieved ? "#4ade80" : "#e2e8f0" }}
              >
                {fmt(displayBest)}
              </span>
            </div>
          </div>
          {/* Gap summary — below the arc */}
          <div className="text-center">
            {achieved ? (
              <div className="text-xs text-[#4ade80] font-medium">Target achieved</div>
            ) : (
              <div className="text-xs text-[#f87171]">{formatGap}</div>
            )}
            <div className="text-[10px] text-[#64748b]">{pct.toFixed(0)}% of target</div>
          </div>
        </div>

        <div className="flex-1 min-w-0 space-y-2">
          {/* Best iter */}
          <div className="text-[10px] text-[#64748b]">
            best at iter {bestIter != null ? Math.round(Number(bestIter)) : "—"}
          </div>

          <div className="text-[10px] text-[#94a3b8]">
            {`current iter: ${Math.round(Number(currentIter))}`}
          </div>

          {/* Sparkline — target metric history */}
          {hasSparkData && (
            <div className="pt-1">
              <div className="text-[9px] text-[#64748b] mb-1 uppercase tracking-widest">
                {metricName} history
              </div>
              <ResponsiveContainer width="100%" height={52}>
                <LineChart data={sparkData} margin={{ top: 2, right: 4, bottom: 0, left: 0 }}>
                  <YAxis domain={["auto", "auto"]} hide />
                  <Tooltip
                    contentStyle={{
                      background: "#0f172a",
                      border: "1px solid rgba(20,184,166,0.2)",
                      borderRadius: 4,
                      fontSize: 10,
                      color: "#94a3b8",
                      padding: "2px 6px",
                    }}
                    formatter={(v: unknown) => [
                      isRaw
                        ? (v as number).toFixed(1)
                        : `${((v as number) * 100).toFixed(1)}%`,
                      metricName,
                    ]}
                    labelFormatter={(_label, payload) => {
                      const iter = payload?.[0]?.payload?.iteration;
                      return iter != null ? `iter ${iter}` : "";
                    }}
                  />
                  {targetValue > 0 && (
                    <ReferenceLine
                      y={targetValue}
                      stroke="rgba(20,184,166,0.3)"
                      strokeDasharray="3 3"
                    />
                  )}
                  <Line
                    type="monotone"
                    dataKey="value"
                    stroke="#14b8a6"
                    strokeWidth={1.5}
                    dot={false}
                    isAnimationActive={false}
                  />
                </LineChart>
              </ResponsiveContainer>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
