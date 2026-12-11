// In-browser attack detector. Repeats exactly what src/detector.py does in
// Python (transform_raw_rows + predict_exported), using detector.json written
// by scripts/run_pipeline.py. No server is needed: the trees run in the page.
//
// This file has no DOM code, so scripts/verify-detector.mjs can run it in Node
// and check it gives the same probabilities as Python.

export type RawValue = string | number | null | undefined;
export type RawRow = Record<string, RawValue>;

export interface FeatureSpec {
  name: string;
  kind: "number" | "text";
  mean: number;
  scale: number;
  median?: number; // number features: used when the value is empty or not a number
  codes?: Record<string, number>; // text features: value -> code (as in Python's LabelEncoder)
}

export interface Tree {
  feature: number[]; // -1 = leaf
  threshold: number[];
  left: number[];
  right: number[];
  value: number[];
}

export interface ExportedModel {
  title: string;
  held_out: string | null;
  classes: string[];
  threshold: number;
  num_class: number;
  trees: Tree[];
  evaluation: {
    test_rows: number;
    accuracy: number;
    macro_f1: number;
    known_sent_to_unknown: number;
    accuracy_on_accepted: number;
    normal_false_alarm: number;
    held_out_rows?: number;
    held_out_flagged_unknown?: number;
    held_out_missed?: number;
  };
}

export interface Sample {
  label: string;
  name: string;
  values: Record<string, string | number>;
}

export interface DetectorExport {
  format_version: number;
  description: string;
  known_accept_rate: number;
  absent_spellings: string[];
  features: FeatureSpec[];
  models: Record<string, ExportedModel>;
  samples: Sample[];
  verification: { probabilities: Record<string, number[][]>; max_difference_vs_lightgbm: number };
}

export type VerdictKind = "normal" | "attack" | "unknown";

export interface Verdict {
  kind: VerdictKind;
  label: string; // "Normal", the attack type, or "Unknown attack"
  predictedClass: string; // the model's best guess, even when the verdict is "unknown"
  confidence: number; // highest class probability
  threshold: number;
  ranking: { cls: string; p: number }[]; // all classes, most likely first
}

export const NORMAL = "Normal";
export const UNKNOWN = "Unknown attack";

function isMissing(v: RawValue): boolean {
  return v === null || v === undefined || (typeof v === "number" && Number.isNaN(v)) || String(v).trim() === "";
}

/** Turn one raw record (column name -> value as in the CSV) into model input. */
export function transformRow(row: RawRow, features: FeatureSpec[], absent: string[]): Float64Array {
  const x = new Float64Array(features.length);
  features.forEach((f, j) => {
    const v = row[f.name];
    let value: number;
    if (f.kind === "text") {
      let s = isMissing(v) ? "missing" : String(v).trim();
      if (absent.includes(s)) s = "0"; // the "0" / "0.0" artifact fix
      const codes = f.codes ?? {};
      value = s in codes ? codes[s] : Object.keys(codes).length; // unseen text -> new code
    } else {
      const n = isMissing(v) ? NaN : Number(String(v).trim());
      value = Number.isFinite(n) ? n : (f.median ?? 0);
    }
    x[j] = (value - f.mean) / f.scale;
  });
  return x;
}

function treeValue(t: Tree, x: Float64Array): number {
  let i = 0;
  while (t.feature[i] >= 0) i = x[t.feature[i]] <= t.threshold[i] ? t.left[i] : t.right[i];
  return t.value[i];
}

/** Class probabilities (softmax of the summed tree outputs, as LightGBM does). */
export function predictProba(model: ExportedModel, x: Float64Array): Float64Array {
  const k = model.num_class;
  const raw = new Float64Array(k);
  model.trees.forEach((t, j) => {
    raw[j % k] += treeValue(t, x);
  });
  let max = -Infinity;
  for (const r of raw) max = Math.max(max, r);
  let sum = 0;
  const p = new Float64Array(k);
  for (let c = 0; c < k; c++) {
    p[c] = Math.exp(raw[c] - max);
    sum += p[c];
  }
  for (let c = 0; c < k; c++) p[c] /= sum;
  return p;
}

/** Normal / attack type / Unknown attack for one raw record. */
export function classify(exp: DetectorExport, modelKey: string, row: RawRow): Verdict {
  const model = exp.models[modelKey];
  const p = predictProba(model, transformRow(row, exp.features, exp.absent_spellings));
  const ranking = model.classes.map((cls, i) => ({ cls, p: p[i] })).sort((a, b) => b.p - a.p);
  const best = ranking[0];
  let kind: VerdictKind;
  let label: string;
  if (best.p < model.threshold) {
    kind = "unknown";
    label = UNKNOWN;
  } else if (best.cls === NORMAL) {
    kind = "normal";
    label = NORMAL;
  } else {
    kind = "attack";
    label = best.cls;
  }
  return { kind, label, predictedClass: best.cls, confidence: best.p, threshold: model.threshold, ranking };
}

/** Minimal CSV reader (handles quotes, "" escapes, commas and newlines in quotes). */
export function parseCsv(text: string): string[][] {
  const rows: string[][] = [];
  let row: string[] = [];
  let field = "";
  let quoted = false;
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (quoted) {
      if (ch === '"') {
        if (text[i + 1] === '"') {
          field += '"';
          i++;
        } else quoted = false;
      } else field += ch;
    } else if (ch === '"') quoted = true;
    else if (ch === ",") {
      row.push(field);
      field = "";
    } else if (ch === "\n" || ch === "\r") {
      if (ch === "\r" && text[i + 1] === "\n") i++;
      row.push(field);
      rows.push(row);
      row = [];
      field = "";
    } else field += ch;
  }
  if (field !== "" || row.length) {
    row.push(field);
    rows.push(row);
  }
  return rows.filter((r) => r.some((c) => c.trim() !== ""));
}

/** CSV text -> header + records keyed by column name. */
export function csvToRows(text: string): { header: string[]; rows: RawRow[] } {
  const [header = [], ...body] = parseCsv(text.replace(/^﻿/, ""));
  const names = header.map((h) => h.trim());
  return {
    header: names,
    rows: body.map((cells) => Object.fromEntries(names.map((h, i) => [h, cells[i] ?? ""]))),
  };
}

/** Write records as CSV (used for the "download example CSV" button). */
export function rowsToCsv(columns: string[], rows: Record<string, RawValue>[]): string {
  const cell = (v: RawValue) => {
    const s = v === null || v === undefined ? "" : String(v);
    return /[",\n\r]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
  };
  return [columns.map(cell).join(","), ...rows.map((r) => columns.map((c) => cell(r[c])).join(","))].join("\n");
}
