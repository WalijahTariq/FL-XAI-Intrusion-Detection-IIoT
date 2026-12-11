// "Zero-day study" view: the novelty results from experiments/zero_day.py,
// copied into results.json by scripts/run_pipeline.py.
import type { DetectorName, MeanStd, Results, ZeroDaySummary } from "./types";
import { esc, int, pct, pm, section, table } from "./ui";

export const DETECTOR_INFO: Record<DetectorName, { label: string; how: string }> = {
  msp: { label: "Confidence (MSP)", how: "Unknown if the highest class probability is low" },
  entropy: { label: "Entropy", how: "Unknown if the probabilities are spread over many classes" },
  margin: { label: "Margin", how: "Unknown if the top two classes are close" },
  knn: { label: "Nearest neighbours", how: "Unknown if the record is far from all known training records" },
  iforest: { label: "Isolation Forest", how: "Unknown if the record looks unusual compared with known traffic" },
  "msp+knn": { label: "Confidence + neighbours", how: "Unknown if either the confidence or the neighbour test says so" },
};
const DETECTORS = Object.keys(DETECTOR_INFO) as DetectorName[];

/** Detector that flags the most unseen attacks as unknown without raising false alarms on
 *  normal traffic noticeably more (within 1 point) than the least-noisy detector.
 *  Every detector accepts the same ~95% of known traffic, so this is a fair comparison. */
export function bestDetector(z: ZeroDaySummary): DetectorName {
  const fa = (d: DetectorName) => z.per_detector[d]?.normal_false_alarm?.mean ?? Infinity;
  const flag = (d: DetectorName) => z.per_detector[d]?.flagged_unknown?.mean ?? -1;
  const lowest = Math.min(...DETECTORS.map(fa));
  const ok = DETECTORS.filter((d) => fa(d) <= lowest + 0.01);
  return ok.reduce((best, d) => (flag(d) > flag(best) ? d : best));
}

const pts = (a: number, b: number) => `${((a - b) * 100).toFixed(2)} pts`;

function headline(z: ZeroDaySummary): string {
  const present = z.protocol.artifact_present;
  const fixed = z.protocol.artifact_fixed;
  const best = bestDetector(z);
  const bestFlag = z.per_detector[best].flagged_unknown;
  const mspFlag = z.per_detector.msp.flagged_unknown;
  const card = (label: string, value: string, note: string) =>
    `<div class="stat"><div class="stat-label">${label}</div><div class="stat-value">${value}</div><div class="stat-note">${note}</div></div>`;
  const cards = [];
  if (present && fixed) {
    const a = present.paper_protocol.accuracy.mean;
    const b = fixed.fair_protocol.accuracy.mean;
    cards.push(card("Accuracy: paper’s way → honest way", `${pct(a, 2)} → ${pct(b, 2)}`,
      `${pts(b, a)} once both leaks are removed`));
  }
  cards.push(card("Unseen attacks the paper’s model calls “Normal”", pct(z.closed_set.missed_as_normal.mean, 2),
    "average over the 12 held-out attacks"));
  cards.push(best === "msp"
    ? card("Unseen attacks reported as “Unknown attack”", pct(bestFlag?.mean, 0),
        "with the confidence test; the paper’s model: 0% (it has no such answer)")
    : card("Unseen attacks reported as “Unknown attack”", `${pct(mspFlag?.mean, 0)} → ${pct(bestFlag?.mean, 0)}`,
        `confidence test → ${esc(DETECTOR_INFO[best].label.toLowerCase())}; the paper’s model: 0% (it has no such answer)`));
  return `<div class="stats">${cards.join("")}</div>`;
}

function protocolTable(z: ZeroDaySummary): string {
  const p = z.protocol;
  if (!p.artifact_present || !p.artifact_fixed) return `<p class="muted">Not run yet.</p>`;
  const row = (what: string, how: string, m: Record<"accuracy" | "macro_f1", MeanStd>, cls = "") =>
    ({ cells: [what, how, pm(m.accuracy, 2), pm(m.macro_f1, 2)], cls });
  const rows = [
    row("<strong>Paper’s setup</strong>", "SMOTE before the split · “0”/“0.0” left in", p.artifact_present.paper_protocol, "row-paper"),
    row("Same model, real test rows only", "drop the synthetic rows from the paper’s test set", p.artifact_present.paper_protocol_real_rows),
    row("Fair split", "split first, SMOTE on training rows only · “0”/“0.0” left in", p.artifact_present.fair_protocol),
    row("Artifact fixed", "SMOTE before the split · “0”/“0.0” made the same", p.artifact_fixed.paper_protocol),
    row("<strong>Honest setup (ours)</strong>", "split first, SMOTE on training rows only · artifact fixed", p.artifact_fixed.fair_protocol, "row-ours"),
  ];
  const share = p.artifact_present.share_of_test_rows_synthetic.mean;
  const cal = z.calibration_check;
  return table(["Evaluation", "What changes", "Accuracy", "Macro-F1"], rows.map((r) => r.cells),
      { numericFrom: 2, rowClass: (i) => rows[i].cls }) +
    `<p class="hint">Hybrid XGB-LGBM with the paper’s Table I settings, mean ± standard deviation over ${z.seeds.length} random seeds
      (${esc(z.seeds.join(", "))}). In the paper’s setup ${pct(share, 1)} of the test rows are synthetic SMOTE rows made
      from the same data the model trains on. Its real test rows alone score just as high, so the gain comes from training on
      synthetic rows built from test rows.${cal ? ` Calibration check (seed ${cal.seed}, honest setup): calibrated
      ${pct(cal.calibrated.accuracy, 2)} vs uncalibrated ${pct(cal.uncalibrated.accuracy, 2)} accuracy, so the
      uncalibrated hybrid is used below (5× faster).` : ""}</p>`;
}

function detectorTable(z: ZeroDaySummary): string {
  const best = bestDetector(z);
  const rows = DETECTORS.map((d) => {
    const m = z.per_detector[d];
    return [
      `${esc(DETECTOR_INFO[d].label)}${d === best ? ' <span class="tag">best</span>' : ""}<div class="sub">${esc(DETECTOR_INFO[d].how)}</div>`,
      pm(m.flagged_unknown, 1),
      pm(m.missed, 2),
      pm(m.normal_false_alarm, 2),
      pm(m.known_test_sent_to_unknown, 1),
      m.auroc ? `${m.auroc.mean.toFixed(3)}<span class="pm"> ± ${m.auroc.std.toFixed(3)}</span>` : "—",
    ];
  });
  const closed = z.closed_set;
  rows.unshift([
    `Paper’s model, no detector<div class="sub">Always answers Normal or a known attack type</div>`,
    "0%", pm(closed.missed_as_normal, 2), pm(closed.normal_false_alarm, 2), "0%", "—",
  ]);
  return table(["Detector", "Unseen attacks → “Unknown”", "Unseen attacks missed", "False alarms on Normal",
      "Known traffic → “Unknown”", "AUROC"], rows, { numericFrom: 1, rowClass: (i) => (i === 0 ? "row-paper" : "") }) +
    `<p class="hint"><strong>Best</strong> = flags the most unseen attacks while keeping false alarms on Normal within
      1 point of the quietest detector. <strong>Missed</strong> = the unseen attack was called “Normal” and not flagged, so no one is alerted.
      Every detector’s threshold is set on a validation split so that ${pct(z.known_accept_rate, 0)} of known traffic is accepted;
      the other ${pct(1 - z.known_accept_rate, 0)} is sent for review as “Unknown”. AUROC (1 = perfect) measures how well the score
      separates unseen attacks from known traffic without choosing a threshold. Averages over 12 attacks, then mean ± std over seeds.</p>`;
}

function attackTable(z: ZeroDaySummary, d: DetectorName): string {
  const rows = z.per_attack.map((a) => {
    const det = a.detectors[d];
    return [
      esc(a.held_out),
      int(a.n_unseen),
      pm(a.missed_closed, 1),
      `${esc(a.most_often_called)} <span class="muted">(${pct(a.most_often_called_share, 0)})</span>`,
      `<span class="meter" style="--v:${(det.flagged_unknown.mean * 100).toFixed(1)}%"></span>${pm(det.flagged_unknown, 1)}`,
      pm(det.missed, 1),
    ];
  });
  return table(["Attack the model never saw", "Rows", "Missed by paper’s model", "Paper’s model calls it",
    "Flagged “Unknown”", "Missed with detector"], rows, { numericFrom: 1 });
}

export function renderZeroDay(r: Results): string {
  const z = r.zero_day;
  if (!z) {
    return section("zd-missing", "Zero-day study", "",
      `<p class="muted">No zero-day results yet. Run <code>python experiments/zero_day.py</code> (about 1–2 hours),
       then <code>python scripts/run_pipeline.py</code>.</p>`);
  }
  const best = bestDetector(z);
  const when = new Date(z.file_modified).toLocaleString();
  return [
    `<section class="card lead">
      <h2>Novelty: does the model catch attacks it has never seen?</h2>
      <p>The paper says its model <em>“improves in zero-day detection”</em> but never tests it on an attack that was left out of
      training: its “Zero_Day” class is Ransomware, which is in the training data. Here each of the 12 attack types is hidden from
      training in turn, and the model is then shown that attack. Two leaks in the paper’s evaluation are also removed first.</p>
      ${z.complete ? "" : `<p class="notice">Partial results: the experiment has not finished all seeds yet.</p>`}
    </section>`,
    headline(z),
    section("zd-protocol", "1. Two leaks make the paper’s scores too high",
      `<strong>SMOTE before the split</strong>: synthetic training rows are built partly from test rows, so the model has
       already “seen” the test set (half the test rows are synthetic too).
       <strong>“0” vs “0.0”</strong>: the dataset writes an empty field as “0” in normal traffic and “0.0” in attacks, so the text
       column <code>mqtt.protoname</code> alone tells Normal from attack.`, protocolTable(z)),
    section("zd-detectors", "2. Adding an “Unknown attack” answer",
      "The paper’s model must pick a class it knows. A detector lets it say “this is new” instead. Six detectors compared:",
      detectorTable(z)),
    section("zd-attacks", "3. Results for each unseen attack", "",
      `<div class="toggle" role="tablist">${DETECTORS.map((d) =>
        `<button type="button" role="tab" data-zd="${d}" aria-selected="${d === best}">${esc(DETECTOR_INFO[d].label)}</button>`).join("")}</div>
       <div id="zd-attack-table">${attackTable(z, best)}</div>
       <p class="hint">“Paper’s model calls it” shows which known class the unseen attack is mistaken for most often.</p>`),
    `<p class="hint method">Source: <code>${esc(z.file)}</code> (last run ${esc(when)}), made by
      <code>python experiments/zero_day.py</code>. ${esc(z.model)}; fair protocol and artifact fix in part 2 and 3;
      seeds ${esc(z.seeds.join(", "))}. It takes over an hour, so CI does not re-run it on every push.</p>`,
  ].join("");
}

export function wireZeroDay(r: Results): void {
  const z = r.zero_day;
  const holder = document.getElementById("zd-attack-table");
  if (!z || !holder) return;
  document.querySelectorAll<HTMLButtonElement>("button[data-zd]").forEach((btn) =>
    btn.addEventListener("click", () => {
      document.querySelectorAll<HTMLButtonElement>("button[data-zd]").forEach((b) =>
        b.setAttribute("aria-selected", String(b === btn)));
      holder.innerHTML = attackTable(z, btn.dataset.zd as DetectorName);
    }),
  );
}
