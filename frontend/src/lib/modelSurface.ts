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

export function isLoraDomain(domain: string): boolean {
  const d = domain.toLowerCase().trim();
  return LORA_DOMAINS.has(d) || d.startsWith("nlp") || d.includes("routing");
}

export type ModelSurface = "play" | "infer" | "inspect";

export function modelSurface(domain: string, playable: boolean): ModelSurface {
  if (playable) return "play";
  if (isLoraDomain(domain)) return "infer";
  return "inspect";
}

export function modelSurfaceLabel(surface: ModelSurface): string {
  if (surface === "play") return "Play";
  if (surface === "infer") return "Inference";
  return "Inspect";
}
