// "Detect attacks" view: enter one network-traffic record, pick an example, or
// upload a CSV, and the in-browser detector answers Normal / attack type /
// Unknown attack. detector.json is loaded only when this view is opened.
//
// Two ways to run the model:
//   "api"     -> POST the records to the Flask backend (backend/app.py), used when
//                the page is built with VITE_API_URL (Docker Compose sets it);
//   "browser" -> run the exported trees in this page (GitHub Pages has no backend).
import { classify, csvToRows, NORMAL, rowsToCsv, UNKNOWN } from "./detector";
import type { DetectorExport, RawRow, Sample, Verdict } from "./detector";
import { esc, int, pct } from "./ui";

let exp: DetectorExport | null = null;
let loading: Promise<DetectorExport> | null = null;
let modelKey = "main";
let lastSample: Sample | null = null;
const MAX_TABLE_ROWS = 300;
const API_CHUNK = 500;

const API_URL = ((import.meta.env.VITE_API_URL as string | undefined) ?? "").trim().replace(/\/+$/, "");
type Engine = "browser" | "api";
let engine: Engine = "browser";
let apiStatus: "off" | "checking" | "ok" | "down" = API_URL ? "checking" : "off";
let apiError = "";

interface ApiCall {
  url: string;
  request: unknown;
  status: number | string;
  ms: number;
  response: unknown;
}
let lastCall: ApiCall | null = null;

interface ApiVerdict {
  kind: Verdict["kind"];
  label: string;
  predicted_class: string;
  confidence: number;
  threshold: number;
  ranking: { cls: string; p: number }[];
}

async function checkApi(): Promise<void> {
  if (!API_URL) return;
  try {
    const res = await fetch(`${API_URL}/api/health`, { signal: AbortSignal.timeout(4000) });
    const body = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(body.error ?? `HTTP ${res.status}`);
    apiStatus = "ok";
    engine = "api";
  } catch (error) {
    apiStatus = "down";
    apiError = (error as Error).message;
    engine = "browser";
  }
}

/** Short version of a request/response for the "last API call" panel. */
function preview(value: unknown): string {
  const text = JSON.stringify(value, (key, v) => {
    if (key === "records" && Array.isArray(v) && v.length > 1) return [v[0], `… ${v.length - 1} more records`];
    if (key === "results" && Array.isArray(v) && v.length > 1) return [v[0], `… ${v.length - 1} more results`];
    if (key === "ranking" && Array.isArray(v) && v.length > 3) return [...v.slice(0, 3), `… ${v.length - 3} more`];
    return v;
  }, 2);
  return text.length > 2500 ? `${text.slice(0, 2500)}\n…` : text;
}

function renderApiLog(): void {
  const box = document.getElementById("api-log");
  if (!box || !lastCall) return;
  const c = lastCall;
  box.hidden = false;
  box.innerHTML = `<summary>Last API call: <code>POST ${esc(c.url)}</code> → <strong>${esc(String(c.status))}</strong>
      in ${c.ms.toFixed(0)} ms</summary>
    <div class="api-cols"><div><h3>Request (JSON sent by this page)</h3><pre>${esc(preview(c.request))}</pre></div>
    <div><h3>Response (JSON from Flask)</h3><pre>${esc(preview(c.response))}</pre></div></div>`;
}

async function callApi(records: RawRow[]): Promise<Verdict[]> {
  const url = `${API_URL}/api/detect`;
  const request = { model: modelKey, records };
  const t0 = performance.now();
  let status: number | string = "no response";
  let response: unknown = null;
  try {
    const res = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(request),
    });
    status = res.status;
    response = await res.json().catch(() => null);
    if (!res.ok) throw new Error((response as { error?: string } | null)?.error ?? `HTTP ${res.status}`);
    return (response as { results: ApiVerdict[] }).results.map((r) => ({
      kind: r.kind,
      label: r.label,
      predictedClass: r.predicted_class,
      confidence: r.confidence,
      threshold: r.threshold,
      ranking: r.ranking,
    }));
  } catch (error) {
    if (status === "no response") response = { error: (error as Error).message };
    throw new Error(`Flask API: ${(error as Error).message}`);
  } finally {
    lastCall = { url, request, status, ms: performance.now() - t0, response };
    renderApiLog();
  }
}

/** Classify records with the chosen engine. */
async function classifyMany(rows: RawRow[]): Promise<Verdict[]> {
  if (engine === "api") return callApi(rows);
  return rows.map((row) => classify(exp!, modelKey, row));
}

function engineText(): string {
  return engine === "api"
    ? `Records are sent to the <strong>Flask backend</strong> (<code>${esc(API_URL)}/api/detect</code>), which runs the model and
       returns JSON.`
    : "The model runs <strong>inside this page</strong>, nothing is sent anywhere.";
}

function engineControls(): string {
  if (apiStatus === "off") return "";
  const down = apiStatus === "down"
    ? `<p class="notice">Flask backend at <code>${esc(API_URL)}</code> is not reachable (${esc(apiError)}), so the model runs in
        this browser. Start it with <code>docker compose up -d</code>, then reload the page.</p>`
    : "";
  return `<div class="engine-row"><span class="muted">Run the model:</span>
      <div class="toggle" role="tablist">
        <button type="button" role="tab" data-engine="api" aria-selected="${engine === "api"}" ${apiStatus === "ok" ? "" : "disabled"}>Flask backend (API)</button>
        <button type="button" role="tab" data-engine="browser" aria-selected="${engine === "browser"}">In this browser</button>
      </div></div>${down}`;
}

async function loadDetector(): Promise<DetectorExport> {
  if (exp) return exp;
  loading ??= fetch(`./detector.json?t=${Date.now()}`, { cache: "no-store" }).then(async (res) => {
    if (!res.ok) throw new Error(`detector.json not found (HTTP ${res.status})`);
    return (await res.json()) as DetectorExport;
  });
  try {
    exp = await loading;
  } finally {
    loading = null;
  }
  return exp;
}

const verdictClass = (v: Verdict) => `verdict-${v.kind}`;

function modelInfo(e: DetectorExport): string {
  const m = e.models[modelKey];
  const ev = m.evaluation;
  const parts = [
    `${int(m.trees.length)} trees`,
    `accuracy ${pct(ev.accuracy, 2)} on ${int(ev.test_rows)} real test records`,
    `${pct(ev.known_sent_to_unknown, 1)} of known traffic answered “Unknown”`,
    `threshold ${(m.threshold * 100).toFixed(1)}% confidence`,
  ];
  let demo = "";
  if (m.held_out) {
    demo = `<p class="notice">This model was trained <strong>without any ${esc(m.held_out)} traffic</strong>, so for it
      ${esc(m.held_out)} is a brand-new attack. Pick a “${esc(m.held_out)}” example below: a correct answer is
      “Unknown attack” (or at least an attack, not Normal). On all ${int(ev.held_out_rows)} ${esc(m.held_out)} records it says
      “Unknown attack” ${pct(ev.held_out_flagged_unknown, 1)} of the time and wrongly “Normal” ${pct(ev.held_out_missed, 2)}.
      Not every new attack is this easy: see the Zero-day study for all 12.</p>`;
  }
  return `${demo}<p class="hint">${parts.join(" · ")}</p>`;
}

function sampleOptions(e: DetectorExport): string {
  const held = e.models[modelKey].held_out;
  const groups = new Map<string, Sample[]>();
  for (const s of e.samples) groups.set(s.label, [...(groups.get(s.label) ?? []), s]);
  const labels = [...groups.keys()].sort((a, b) => (a === held ? -1 : b === held ? 1 : a.localeCompare(b)));
  return `<option value="">Choose an example record…</option>` + labels
    .map((l) => `<optgroup label="${esc(l)}${l === held ? " (never seen by this model)" : ""}">${groups.get(l)!
      .map((s) => `<option value="${esc(s.name)}">${esc(s.name)}</option>`).join("")}</optgroup>`)
    .join("");
}

function fieldsForm(e: DetectorExport): string {
  return e.features.map((f, i) => {
    const list = f.kind === "text" ? `list="dl-${i}"` : 'inputmode="decimal"';
    const datalist = f.kind === "text"
      ? `<datalist id="dl-${i}">${Object.keys(f.codes ?? {}).map((c) => `<option value="${esc(c)}"></option>`).join("")}</datalist>`
      : "";
    return `<label class="field"><span>${esc(f.name)}</span><input name="${esc(f.name)}" ${list} autocomplete="off" spellcheck="false" />${datalist}</label>`;
  }).join("");
}

function verdictCard(v: Verdict, truth: string | null): string {
  const title = v.kind === "normal" ? "Normal traffic" : v.kind === "unknown" ? "Unknown attack" : `Attack: ${v.label}`;
  const why = v.kind === "unknown"
    ? `The model is only ${pct(v.confidence, 1)} sure (best guess: ${esc(v.predictedClass)}), below the ${pct(v.threshold, 1)}
       threshold, so it reports this as a new kind of traffic instead of guessing.`
    : `Confidence ${pct(v.confidence, 1)} (threshold ${pct(v.threshold, 1)}).`;
  let check = "";
  if (truth) {
    const held = exp?.models[modelKey].held_out;
    let ok: boolean;
    let note: string;
    if (truth === held) {
      ok = v.kind !== "normal";
      note = v.kind === "unknown" ? "correctly flagged as new" : v.kind === "attack" ? "alert raised, but with a wrong attack type" : "missed: called Normal";
    } else {
      ok = v.kind === "unknown" ? truth !== NORMAL : v.label === truth;
      note = ok ? (v.kind === "unknown" ? "sent for review (it is an attack)" : "correct") : "wrong";
    }
    check = `<p class="truth ${ok ? "ok" : "bad"}">True label of this example: <strong>${esc(truth)}</strong> — ${esc(note)}</p>`;
  }
  const top = v.ranking.slice(0, 5).map((r) =>
    `<div class="bar-row"><span class="bar-label">${esc(r.cls)}</span>
      <span class="bar-track"><span class="bar" style="width:${(r.p * 100).toFixed(1)}%"></span>
      <span class="bar-threshold" style="left:${(v.threshold * 100).toFixed(1)}%"></span></span>
      <span class="bar-value">${pct(r.p, 1)}</span></div>`).join("");
  return `<div class="verdict ${verdictClass(v)}"><div class="verdict-title">${esc(title)}</div><p>${why}</p></div>
    ${check}
    <h3>Most likely classes</h3><div class="bars">${top}</div>
    <p class="hint">The orange line marks the threshold. Below it, the answer is “${UNKNOWN}”.</p>`;
}

function formRow(): RawRow {
  const row: RawRow = {};
  document.querySelectorAll<HTMLInputElement>("#detect-fields input").forEach((inp) => (row[inp.name] = inp.value));
  return row;
}

function fillForm(values: Record<string, string | number>): void {
  document.querySelectorAll<HTMLInputElement>("#detect-fields input").forEach((inp) => {
    const v = values[inp.name];
    inp.value = v === undefined ? "" : String(v);
  });
}

async function checkOne(): Promise<void> {
  if (!exp) return;
  const out = document.getElementById("detect-result")!;
  const truth = lastSample?.label ?? null;
  try {
    const [v] = await classifyMany([formRow()]);
    out.innerHTML = verdictCard(v, truth);
  } catch (error) {
    out.innerHTML = `<p class="status error">${esc((error as Error).message)}</p>`;
  }
}

async function checkCsv(file: File): Promise<void> {
  if (!exp) return;
  const out = document.getElementById("csv-result")!;
  out.innerHTML = `<p class="muted">Reading ${esc(file.name)}…</p>`;
  const { header, rows } = csvToRows(await file.text());
  const missing = exp.features.map((f) => f.name).filter((n) => !header.includes(n));
  if (!rows.length) {
    out.innerHTML = `<p class="notice">No data rows found in ${esc(file.name)}.</p>`;
    return;
  }
  const truthCol = header.includes("Attack_type") ? "Attack_type" : null;
  const results: { v: Verdict; truth: string | null }[] = [];
  const e = exp;
  for (let i = 0; i < rows.length; i += API_CHUNK) {
    const chunk = rows.slice(i, i + API_CHUNK);
    let verdicts: Verdict[];
    try {
      verdicts = await classifyMany(chunk);
    } catch (error) {
      out.innerHTML = `<p class="status error">${esc((error as Error).message)}</p>`;
      return;
    }
    verdicts.forEach((v, j) => results.push({ v, truth: truthCol ? String(chunk[j][truthCol] ?? "") : null }));
    out.innerHTML = `<p class="muted">Checked ${int(results.length)} of ${int(rows.length)} records…</p>`;
    await new Promise((r) => setTimeout(r, 0)); // keep the page responsive
  }

  const counts = new Map<string, number>();
  for (const { v } of results) counts.set(v.label, (counts.get(v.label) ?? 0) + 1);
  const summary = [...counts.entries()].sort((a, b) => b[1] - a[1]).map(([label, n]) => {
    const kind = label === NORMAL ? "normal" : label === UNKNOWN ? "unknown" : "attack";
    return `<span class="chip verdict-${kind}">${esc(label)} <strong>${int(n)}</strong></span>`;
  }).join("");

  let score = "";
  if (truthCol) {
    const held = e.models[modelKey].held_out;
    const known = results.filter((r) => r.truth && r.truth !== held && e.models[modelKey].classes.includes(r.truth));
    const exact = known.filter((r) => r.v.label === r.truth).length;
    const attacks = results.filter((r) => r.truth && r.truth !== NORMAL);
    const missed = attacks.filter((r) => r.v.kind === "normal").length;
    score = `<p class="hint">File has an <code>Attack_type</code> column: exact class correct on ${int(exact)} of ${int(known.length)}
      known-type records (${pct(known.length ? exact / known.length : 0, 1)}); attacks wrongly called Normal: ${int(missed)} of
      ${int(attacks.length)}.</p>`;
  }
  const shown = results.slice(0, MAX_TABLE_ROWS);
  const body = shown.map(({ v, truth }, i) => `<tr><td class="num">${i + 1}</td>
      <td><span class="chip ${verdictClass(v)}">${esc(v.label)}</span></td>
      <td class="num">${pct(v.confidence, 1)}</td>
      ${truthCol ? `<td>${esc(truth)}</td>` : ""}</tr>`).join("");
  out.innerHTML = `<p><strong>${int(results.length)}</strong> records checked${missing.length
      ? ` · ${missing.length} expected column${missing.length > 1 ? "s" : ""} missing (filled with typical values): <code>${esc(missing.slice(0, 6).join(", "))}${missing.length > 6 ? ", …" : ""}</code>`
      : ""}.</p>
    <div class="chips">${summary}</div>${score}
    <div class="table-wrap scroll"><table><thead><tr><th class="num">#</th><th>Answer</th><th class="num">Confidence</th>
      ${truthCol ? "<th>True label (from file)</th>" : ""}</tr></thead><tbody>${body}</tbody></table></div>
    ${results.length > MAX_TABLE_ROWS ? `<p class="hint">Showing the first ${MAX_TABLE_ROWS} records.</p>` : ""}`;
}

function downloadExamples(): void {
  if (!exp) return;
  const cols = [...exp.features.map((f) => f.name), "Attack_type"];
  const csv = rowsToCsv(cols, exp.samples.map((s) => ({ ...s.values, Attack_type: s.label })));
  const url = URL.createObjectURL(new Blob([csv], { type: "text/csv" }));
  const a = Object.assign(document.createElement("a"), { href: url, download: "example-traffic.csv" });
  a.click();
  URL.revokeObjectURL(url);
}

function renderLoaded(holder: HTMLElement, e: DetectorExport): void {
  const keys = Object.keys(e.models);
  holder.innerHTML = `
    <section class="card lead">
      <h2>Detect attacks</h2>
      <p>Enter one network-traffic record (the same columns as the Edge-IIoTset CSV), pick an example, or upload a CSV file.
        <span id="engine-text">${engineText()}</span> It answers <span class="chip verdict-normal">Normal</span>,
        the <span class="chip verdict-attack">attack type</span>, or <span class="chip verdict-unknown">Unknown attack</span> when
        it is not confident enough, which is how a new (zero-day) attack shows up.</p>
      <div class="toggle" role="tablist">${keys.map((k) =>
        `<button type="button" role="tab" data-model="${esc(k)}" aria-selected="${k === modelKey}">${esc(e.models[k].title)}</button>`).join("")}</div>
      <div id="model-info">${modelInfo(e)}</div>
      <div id="engine-controls">${engineControls()}</div>
      <details id="api-log" class="api-log" hidden></details>
    </section>
    <section class="card">
      <h2>Check one record</h2>
      <div class="detect-grid">
        <div>
          <div class="row-controls">
            <select id="sample-select" aria-label="Example record">${sampleOptions(e)}</select>
            <button type="button" class="btn" id="check-one">Check this record</button>
            <button type="button" class="btn ghost" id="clear-one">Clear</button>
          </div>
          <form id="detect-fields" class="fields" autocomplete="off">${fieldsForm(e)}</form>
          <p class="hint">Empty number fields are filled with the typical (median) value. Text fields accept any value; the
            “0” / “0.0” spelling is made the same automatically. Examples are real records from the test set, never used for training.</p>
        </div>
        <div id="detect-result" class="detect-result"><p class="muted">Pick an example or type values, then press
          <strong>Check this record</strong>.</p></div>
      </div>
    </section>
    <section class="card">
      <h2>Check a CSV file</h2>
      <p class="intro">A file with the Edge-IIoTset column names (extra columns are ignored). If it has an <code>Attack_type</code>
        column, the page also shows how many answers were right.</p>
      <div class="row-controls">
        <label class="btn file-btn">Choose CSV file<input type="file" id="csv-file" accept=".csv,text/csv" /></label>
        <button type="button" class="btn ghost" id="download-examples">Download example CSV (${e.samples.length} records)</button>
      </div>
      <div id="csv-result"></div>
    </section>
    <p class="hint method">${esc(e.description)} Python and this page give the same probabilities (largest difference
      ${e.verification.max_difference_vs_lightgbm.toExponential(1)}).</p>`;

  holder.querySelectorAll<HTMLButtonElement>("button[data-model]").forEach((btn) =>
    btn.addEventListener("click", () => {
      modelKey = btn.dataset.model!;
      holder.querySelectorAll<HTMLButtonElement>("button[data-model]").forEach((b) =>
        b.setAttribute("aria-selected", String(b === btn)));
      document.getElementById("model-info")!.innerHTML = modelInfo(e);
      const select = document.getElementById("sample-select") as HTMLSelectElement;
      const current = select.value;
      select.innerHTML = sampleOptions(e);
      select.value = current;
      rerun();
    }));
  const rerun = () => {
    if (lastSample || [...document.querySelectorAll<HTMLInputElement>("#detect-fields input")].some((i) => i.value)) void checkOne();
    const file = (document.getElementById("csv-file") as HTMLInputElement).files?.[0];
    if (file) void checkCsv(file);
  };
  holder.querySelectorAll<HTMLButtonElement>("button[data-engine]").forEach((btn) =>
    btn.addEventListener("click", () => {
      engine = btn.dataset.engine as Engine;
      holder.querySelectorAll<HTMLButtonElement>("button[data-engine]").forEach((b) =>
        b.setAttribute("aria-selected", String(b === btn)));
      document.getElementById("engine-text")!.innerHTML = engineText();
      rerun();
    }));
  renderApiLog();
  const select = document.getElementById("sample-select") as HTMLSelectElement;
  select.addEventListener("change", () => {
    lastSample = e.samples.find((s) => s.name === select.value) ?? null;
    if (lastSample) {
      fillForm(lastSample.values);
      void checkOne();
    }
  });
  document.getElementById("detect-fields")!.addEventListener("input", () => {
    lastSample = null; // edited by hand: no known true label any more
    select.value = "";
  });
  document.getElementById("detect-fields")!.addEventListener("submit", (ev) => {
    ev.preventDefault();
    void checkOne();
  });
  document.getElementById("check-one")!.addEventListener("click", () => void checkOne());
  document.getElementById("clear-one")!.addEventListener("click", () => {
    fillForm({});
    lastSample = null;
    select.value = "";
    document.getElementById("detect-result")!.innerHTML = `<p class="muted">Cleared.</p>`;
  });
  document.getElementById("csv-file")!.addEventListener("change", (ev) => {
    const file = (ev.target as HTMLInputElement).files?.[0];
    if (file) void checkCsv(file);
  });
  document.getElementById("download-examples")!.addEventListener("click", downloadExamples);
}

export async function showDetect(holder: HTMLElement): Promise<void> {
  if (exp && holder.dataset.ready) return;
  holder.innerHTML = `<p class="status">Loading the detector (a few MB, only the first time)…</p>`;
  try {
    const [e] = await Promise.all([loadDetector(), apiStatus === "checking" ? checkApi() : Promise.resolve()]);
    renderLoaded(holder, e);
    holder.dataset.ready = "1";
  } catch (error) {
    holder.innerHTML = `<p class="status error"><strong>Detector not available.</strong> ${esc((error as Error).message)}.<br />
      Run <code>python scripts/run_pipeline.py</code> to create <code>frontend/public/detector.json</code>.</p>`;
  }
}
