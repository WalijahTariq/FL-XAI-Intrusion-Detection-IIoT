import type { VerdictKind } from "./api";

/** 0.9461 -> "94.61%" */
export function pct(value: number | null | undefined, digits = 2): string {
  if (value === null || value === undefined || Number.isNaN(value)) return "—";
  return `${(value * 100).toFixed(digits)}%`;
}

export function verdictTitle(kind: VerdictKind, label: string): string {
  if (kind === "normal") return "Normal traffic";
  if (kind === "unknown") return "Unknown attack";
  return `Attack: ${label}`;
}

/** Text shown under the verdict explaining why. */
export function verdictReason(kind: VerdictKind, predicted: string, confidence: number, threshold: number): string {
  if (kind === "unknown") {
    return `The model is only ${pct(confidence, 1)} sure (best guess: ${predicted}), below the ${pct(threshold, 1)} ` +
      "threshold, so it reports a new kind of traffic instead of guessing.";
  }
  return `Confidence ${pct(confidence, 1)} (threshold ${pct(threshold, 1)}).`;
}

export function correctnessText(correct: boolean | null, trueLabel: string | null): string {
  if (correct === null || !trueLabel) return "";
  return correct ? `Correct (true label: ${trueLabel})` : `Wrong (true label: ${trueLabel})`;
}

/**
 * Turn form text into a record. Values are sent exactly as typed (the ML service
 * parses numbers itself, and text fields such as "0" vs "0.0" must stay as text).
 * Empty fields are left out; the model fills them with typical values.
 */
export function formToRecord(values: Record<string, string>): Record<string, string> {
  const out: Record<string, string> = {};
  for (const [k, v] of Object.entries(values)) {
    const t = v.trim();
    if (t !== "") out[k] = t;
  }
  return out;
}
