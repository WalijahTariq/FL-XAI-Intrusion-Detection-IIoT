// Checks that the browser detector (src/detector.ts) gives the same class
// probabilities as Python for the example rows stored in detector.json.
// Run: npm run verify-detector   (needs public/detector.json from the pipeline)
// Node 22.18+ runs the .ts file directly (type stripping).
import { readFileSync, existsSync } from "node:fs";
import { classify, predictProba, transformRow } from "../src/detector.ts";

const path = process.argv[2] ?? new URL("../../artifacts/detector.json", import.meta.url);
if (!existsSync(path)) {
  console.error(`detector.json not found at ${path}. Run python scripts/run_pipeline.py first.`);
  process.exit(1);
}
const exp = JSON.parse(readFileSync(path, "utf8"));
let worst = 0;
let checked = 0;
for (const [key, model] of Object.entries(exp.models)) {
  const expected = exp.verification.probabilities[key];
  exp.samples.forEach((s, i) => {
    const p = predictProba(model, transformRow(s.values, exp.features, exp.absent_spellings));
    p.forEach((v, c) => (worst = Math.max(worst, Math.abs(v - expected[i][c]))));
    checked++;
  });
}
const main = exp.models.main;
const correct = exp.samples.filter((s) => {
  const v = classify(exp, "main", s.values);
  return v.kind === "unknown" || v.predictedClass === s.label;
}).length;
console.log(`checked ${checked} rows on ${Object.keys(exp.models).length} models; ` +
  `max difference vs Python = ${worst.toExponential(2)}; ` +
  `${correct}/${exp.samples.length} examples correct or "unknown" (main model, ${main.trees.length} trees)`);
if (worst > 1e-6) {
  console.error("FAILED: the browser detector does not match Python.");
  process.exit(1);
}
console.log("OK: browser detector matches Python.");
