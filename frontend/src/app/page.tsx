"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import { Api, API_URL } from "@/lib/api";
import { pct } from "@/lib/format";

interface MeanStd { mean: number; std: number }
interface Metrics {
  paper?: { title: string; venue: string; benchmark_targets: { accuracy: number } };
  final_model?: string;
  models?: { model: string; accuracy: number; f1: number }[];
  dataset?: { rows_after_cleaning: number; n_features: number; classes: string[] };
  federated?: { metrics?: { accuracy: number } } | null;
  detector?: { models: Record<string, { evaluation: { accuracy: number; known_sent_to_unknown: number } }> } | null;
  zero_day?: {
    seeds: number[];
    paper_protocol: { accuracy: MeanStd } | null;
    leak_free_protocol: { accuracy: MeanStd } | null;
    closed_set: { missed_as_normal: MeanStd } | null;
    detectors: Record<string, { missed: MeanStd | null; flagged_unknown: MeanStd | null }> | null;
  } | null;
}
interface Health { status: string; database: string; ml_service: string; version: string; php: string }

export default function Dashboard() {
  const [metrics, setMetrics] = useState<Metrics | null>(null);
  const [health, setHealth] = useState<Health | null>(null);
  const [error, setError] = useState("");

  useEffect(() => {
    Api.health().then(setHealth).catch((e: Error) => setError(e.message));
    Api.metrics().then((m) => setMetrics(m as Metrics)).catch((e: Error) => setError(e.message));
  }, []);

  const final = metrics?.models?.find((m) => m.model === metrics.final_model);
  const zd = metrics?.zero_day;
  const msp = zd?.detectors?.msp;

  return (
    <>
      <h1>IIoT intrusion detection</h1>
      <p className="muted">
        Reproduction of <em>{metrics?.paper?.title ?? "the FL-XAI IIoT paper"}</em> ({metrics?.paper?.venue ?? "ICECTE 2026"}) on Edge-IIoTset,
        with a leak-free re-evaluation and an “Unknown attack” answer for unseen (zero-day) attacks.
      </p>

      <section className="card">
        <h2>System status</h2>
        {health ? (
          <div className="row">
            <span><span className={`status-dot ${health.database === "ok" ? "ok" : "bad"}`} />Database</span>
            <span><span className={`status-dot ${health.ml_service === "ok" ? "ok" : "bad"}`} />Python ML service</span>
            <span className="muted">PHP {health.php} · API {health.version} · <code>{API_URL}</code></span>
          </div>
        ) : (
          <p className={error ? "error-box" : "muted"}>{error || "Checking…"}</p>
        )}
      </section>

      {metrics && (
        <>
          <div className="stats">
            <div className="stat">
              <div className="stat-label">Reproduced accuracy ({metrics.final_model})</div>
              <div className="stat-value">{pct(final?.accuracy)}</div>
              <div className="stat-note">paper reports {pct(metrics.paper?.benchmark_targets.accuracy)}</div>
            </div>
            {zd?.paper_protocol && zd.leak_free_protocol && (
              <div className="stat">
                <div className="stat-label">Accuracy: paper protocol → leak-free</div>
                <div className="stat-value">{pct(zd.paper_protocol.accuracy.mean)} → {pct(zd.leak_free_protocol.accuracy.mean)}</div>
                <div className="stat-note">mean of {zd.seeds.length} seeds; SMOTE leak and “0”/“0.0” artifact removed</div>
              </div>
            )}
            {zd?.closed_set && msp?.missed && (
              <div className="stat">
                <div className="stat-label">Unseen attacks missed (called Normal)</div>
                <div className="stat-value">{pct(zd.closed_set.missed_as_normal.mean)} → {pct(msp.missed.mean)}</div>
                <div className="stat-note">paper model → with the “Unknown attack” answer</div>
              </div>
            )}
          </div>

          <section className="card">
            <h2>Model comparison (paper protocol)</h2>
            <div className="table-wrap">
              <table>
                <thead><tr><th>Model</th><th className="num">Accuracy</th><th className="num">Weighted F1</th></tr></thead>
                <tbody>
                  {metrics.models?.map((m) => (
                    <tr key={m.model}>
                      <td>{m.model === metrics.final_model ? <strong>{m.model}</strong> : m.model}</td>
                      <td className="num">{pct(m.accuracy)}</td>
                      <td className="num">{pct(m.f1)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <p className="hint">
              Dataset: {metrics.dataset?.rows_after_cleaning?.toLocaleString()} records, {metrics.dataset?.n_features} features,{" "}
              {metrics.dataset?.classes?.length} classes. Full results and the zero-day study are on the{" "}
              <a href="https://walijahtariq.github.io/FL-XAI-Intrusion-Detection-IIoT/">research results site</a>.
            </p>
          </section>
        </>
      )}

      <div className="grid">
        <Link className="tile" href="/catalog/">
          <div className="tile-title">Attack catalog →</div>
          <p className="muted">The 13 traffic classes and real example records.</p>
        </Link>
        <Link className="tile" href="/detect/">
          <div className="tile-title">Detect attacks →</div>
          <p className="muted">Send a traffic record to the model: Normal, attack type, or Unknown attack.</p>
        </Link>
        <Link className="tile" href="/history/">
          <div className="tile-title">My results →</div>
          <p className="muted">Every detection you have submitted, with the model’s answer.</p>
        </Link>
      </div>
    </>
  );
}
