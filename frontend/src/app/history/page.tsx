"use client";

import Link from "next/link";
import { useRouter, useSearchParams } from "next/navigation";
import { Suspense, useEffect, useState } from "react";
import RequireLogin from "@/components/RequireLogin";
import Verdict from "@/components/Verdict";
import { Api, type Detection } from "@/lib/api";
import { pct } from "@/lib/format";

function ResultDetail({ id }: { id: number }) {
  const [result, setResult] = useState<Detection | null>(null);
  const [error, setError] = useState("");
  useEffect(() => {
    Api.detection(id).then((r) => setResult(r.result)).catch((e: Error) => setError(e.message));
  }, [id]);

  if (error) return <p className="error-box">{error}</p>;
  if (!result) return <p className="muted">Loading…</p>;
  return (
    <section className="card">
      <p><Link href="/history/">← All my results</Link></p>
      <h1>Result #{result.id}</h1>
      <Verdict result={result} />
      <h3>Input record</h3>
      <div className="table-wrap">
        <table>
          <tbody>
            {Object.entries(result.record ?? {}).map(([k, v]) => (
              <tr key={k}><td><code>{k}</code></td><td>{String(v)}</td></tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}

function ResultList() {
  const router = useRouter();
  const [results, setResults] = useState<Detection[] | null>(null);
  const [error, setError] = useState("");
  useEffect(() => {
    Api.detections().then((r) => setResults(r.results)).catch((e: Error) => setError(e.message));
  }, []);

  if (error) return <p className="error-box">{error}</p>;
  if (!results) return <p className="muted">Loading…</p>;
  const checked = results.filter((r) => r.correct !== null);
  const right = checked.filter((r) => r.correct).length;
  return (
    <>
      <h1>My results</h1>
      <p className="muted">
        {results.length} detection{results.length === 1 ? "" : "s"} saved
        {checked.length > 0 && <> · {right} of {checked.length} examples answered correctly</>}.{" "}
        <Link href="/detect/">New detection →</Link>
      </p>
      <section className="card">
        {results.length === 0 ? (
          <p className="muted">No results yet. Go to <Link href="/detect/">Detect</Link> and check a record.</p>
        ) : (
          <div className="table-wrap">
            <table>
              <thead>
                <tr><th>#</th><th>When</th><th>Model</th><th>Answer</th><th className="num">Confidence</th><th>True label</th><th>Correct?</th></tr>
              </thead>
              <tbody>
                {results.map((r) => (
                  <tr key={r.id} className="clickable" onClick={() => router.push(`/history/?id=${r.id}`)}>
                    <td>{r.id}</td>
                    <td>{new Date(r.created_at).toLocaleString()}</td>
                    <td><code>{r.model}</code></td>
                    <td><span className={`chip chip-${r.kind}`}>{r.label}</span></td>
                    <td className="num">{pct(r.confidence, 1)}</td>
                    <td>{r.true_label ?? "—"}</td>
                    <td>{r.correct === null ? "—" : r.correct ? "✓" : "✗"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </>
  );
}

function HistoryPage() {
  const id = useSearchParams().get("id");
  return id && /^\d+$/.test(id) ? <ResultDetail id={Number(id)} /> : <ResultList />;
}

export default function Page() {
  return (
    <RequireLogin>
      <Suspense fallback={<p className="muted">Loading…</p>}>
        <HistoryPage />
      </Suspense>
    </RequireLogin>
  );
}
