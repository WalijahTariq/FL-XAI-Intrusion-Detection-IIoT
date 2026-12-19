"use client";

import { useSearchParams } from "next/navigation";
import { Suspense, useCallback, useEffect, useMemo, useState, type FormEvent } from "react";
import RequireLogin from "@/components/RequireLogin";
import Verdict from "@/components/Verdict";
import { Api, type Detection, type ModelInfo } from "@/lib/api";
import { formToRecord, pct } from "@/lib/format";

interface SampleRef { id: number; label: string; name: string }

function Detector() {
  const params = useSearchParams();
  const [info, setInfo] = useState<ModelInfo | null>(null);
  const [samples, setSamples] = useState<SampleRef[]>([]);
  const [model, setModel] = useState("main");
  const [sampleId, setSampleId] = useState<number | null>(null);
  const [values, setValues] = useState<Record<string, string>>({});
  const [result, setResult] = useState<Detection | null>(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    Api.model().then(setInfo).catch((e: Error) => setError(e.message));
    Api.samples().then((r) => setSamples(r.samples)).catch(() => undefined);
  }, []);

  const detect = useCallback(async (input: { sample_id?: number; record?: Record<string, string> }, chosenModel: string) => {
    setBusy(true);
    setError("");
    try {
      const r = await Api.detect({ ...input, model: chosenModel });
      const full = await Api.detection(r.result.id); // with ranking and record
      setResult(full.result);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }, []);

  const pickSample = useCallback(async (id: number | null, chosenModel: string) => {
    setSampleId(id);
    setResult(null);
    if (id === null) return;
    try {
      const s = await Api.sample(id);
      setValues(Object.fromEntries(Object.entries(s.values).map(([k, v]) => [k, String(v)])));
      await detect({ sample_id: id }, chosenModel);
    } catch (e) {
      setError((e as Error).message);
    }
  }, [detect]);

  // ?sample=ID from the catalog page
  useEffect(() => {
    const s = params.get("sample");
    if (s !== null && /^\d+$/.test(s)) void pickSample(Number(s), "main");
  }, [params, pickSample]);

  const groups = useMemo(() => {
    const m = new Map<string, SampleRef[]>();
    for (const s of samples) m.set(s.label, [...(m.get(s.label) ?? []), s]);
    return [...m.entries()].sort(([a], [b]) => a.localeCompare(b));
  }, [samples]);

  const current = info?.models[model];

  function submit(e: FormEvent) {
    e.preventDefault();
    // an unchanged example keeps its true label; an edited one is sent as a typed record
    void detect(sampleId !== null ? { sample_id: sampleId } : { record: formToRecord(values) }, model);
  }

  return (
    <>
      <h1>Detect attacks</h1>
      <p className="muted">
        The record goes from this page to the <strong>PHP API</strong>, which asks the <strong>Python ML service</strong> and saves the answer to your account.
      </p>

      <section className="card">
        <div className="row">
          <span className="muted">Model:</span>
          <div className="toggle" role="group" aria-label="Model">
            {Object.entries(info?.models ?? { main: { title: "Detector (all attack types known)" } }).map(([key, m]) => (
              <button key={key} type="button" aria-pressed={model === key}
                onClick={() => { setModel(key); setResult(null); }}>
                {m.title}
              </button>
            ))}
          </div>
        </div>
        {current && (
          <p className="hint">
            {current.n_trees.toLocaleString()} trees · accuracy {pct(current.evaluation.accuracy)} on {current.evaluation.test_rows?.toLocaleString()} real test records ·
            “Unknown attack” below {pct(current.threshold, 1)} confidence
            {current.held_out && <> · <strong>never saw {current.held_out}</strong>: pick a {current.held_out} example to test a brand-new attack</>}
          </p>
        )}
      </section>

      <section className="card">
        <div className="detect-grid">
          <form onSubmit={submit}>
            <div className="row">
              <select aria-label="Example record" value={sampleId ?? ""}
                onChange={(e) => void pickSample(e.target.value === "" ? null : Number(e.target.value), model)}>
                <option value="">Choose an example record…</option>
                {groups.map(([label, list]) => (
                  <optgroup key={label} label={label + (label === current?.held_out ? " (never seen by this model)" : "")}>
                    {list.map((s) => <option key={s.id} value={s.id}>{s.name}</option>)}
                  </optgroup>
                ))}
              </select>
              <button className="btn" type="submit" disabled={busy}>{busy ? "Checking…" : "Check this record"}</button>
              <button className="btn ghost" type="button" onClick={() => { setValues({}); setSampleId(null); setResult(null); }}>Clear</button>
            </div>
            <div className="fields">
              {(info?.features ?? []).map((f) => (
                <label key={f.name}>
                  <span title={f.name}>{f.name}</span>
                  <input name={f.name} value={values[f.name] ?? ""} inputMode={f.kind === "number" ? "decimal" : "text"}
                    onChange={(e) => { setValues({ ...values, [f.name]: e.target.value }); setSampleId(null); }} />
                </label>
              ))}
            </div>
            <p className="hint">Empty fields are filled with typical values. Editing an example turns it into your own record.</p>
          </form>
          <div>
            {error && <p className="error-box" role="alert">{error}</p>}
            {result ? <Verdict result={result} /> : !error && <p className="muted">Pick an example or type values, then press <strong>Check this record</strong>.</p>}
          </div>
        </div>
      </section>
    </>
  );
}

export default function Page() {
  return (
    <RequireLogin>
      <Suspense fallback={<p className="muted">Loading…</p>}>
        <Detector />
      </Suspense>
    </RequireLogin>
  );
}
