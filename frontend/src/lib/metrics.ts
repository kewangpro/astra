/** Shared metric semantics for the HUD, command center, and completed archive. */

export function isLowerBetterMetric(name: string): boolean {
  const n = name.toLowerCase();
  return (
    n.includes("loss") ||
    n.includes("perplexity") ||
    n.includes("error") ||
    n === "cost" ||
    n === "brier" ||
    n === "ece" ||
    n === "nll" ||
    n === "mae" ||
    n === "mae_ratio"
  );
}

export function isPercentageMetric(name: string, targetVal: number): boolean {
  const n = name.toLowerCase();
  if (
    n.endsWith("_rate") ||
    n.endsWith("_pct") ||
    n.includes("accuracy") ||
    n === "precision" ||
    n === "recall" ||
    n === "f1"
  ) {
    return true;
  }
  if (
    isLowerBetterMetric(name) ||
    n.includes("reward") ||
    n.includes("score") ||
    n.includes("cleared") ||
    n.includes("eaten")
  ) {
    return false;
  }
  return targetVal <= 1.0;
}

/** Raw (non-percent) display. Keeps small lower-is-better values like MAE readable. */
export function formatRawMetric(v: number): string {
  if (!Number.isFinite(v)) return "—";
  const abs = Math.abs(v);
  if (Number.isInteger(v) && abs >= 1) return v.toFixed(0);
  if (abs >= 10) return v.toFixed(1);
  if (abs >= 1) return v.toFixed(2);
  if (abs >= 0.01) return v.toFixed(3);
  return v.toFixed(4);
}

export function formatRawGap(gap: number): string {
  if (!Number.isFinite(gap)) return "—";
  const abs = Math.abs(gap);
  if (abs >= 10) return gap.toFixed(1);
  if (abs >= 1) return gap.toFixed(2);
  if (abs >= 0.01) return gap.toFixed(3);
  return gap.toFixed(4);
}

/** Axis ticks share one precision so 0 and 0.35 do not mix 4 and 3 decimals. */
export function formatRawMetricForScale(v: number, scale: number): string {
  if (!Number.isFinite(v)) return "—";
  const s = Math.abs(scale);
  if (s >= 10) return v.toFixed(s >= 100 ? 0 : 1);
  if (s >= 1) return v.toFixed(2);
  if (s >= 0.01) return v.toFixed(3);
  return v.toFixed(4);
}
