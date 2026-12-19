// Copies the pipeline outputs (../artifacts/results.json, detector.json) into
// public/ so the results site can load them. Runs before `npm run dev/build`.
import { copyFileSync, existsSync, mkdirSync } from "node:fs";

const src = new URL("../../artifacts/", import.meta.url);
const dst = new URL("../public/", import.meta.url);
mkdirSync(dst, { recursive: true });
for (const f of ["results.json", "detector.json"]) {
  const from = new URL(f, src);
  if (existsSync(from)) copyFileSync(from, new URL(f, dst));
  else console.warn(`artifacts/${f} not found: run python scripts/run_pipeline.py`);
}
