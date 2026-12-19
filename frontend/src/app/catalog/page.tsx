"use client";

import Link from "next/link";
import { useSearchParams } from "next/navigation";
import { Suspense, useEffect, useState } from "react";
import { Api, type TrafficClass } from "@/lib/api";

function CatalogDetail({ id }: { id: string }) {
  const [item, setItem] = useState<TrafficClass | null>(null);
  const [error, setError] = useState("");
  useEffect(() => {
    Api.catalogItem(id).then(setItem).catch((e: Error) => setError(e.message));
  }, [id]);

  if (error) return <p className="error-box">{error}</p>;
  if (!item) return <p className="muted">Loading…</p>;
  const examples = Array.isArray(item.examples) ? item.examples : [];
  return (
    <section className="card">
      <p><Link href="/catalog/">← All classes</Link></p>
      <h1>{item.name}</h1>
      <p>
        <span className="tag">{item.category}</span>
        <span className="tag">{item.protocol}</span>
        <code className="muted">{item.id}</code>
      </p>
      <p>{item.description}</p>
      <h3>Example records (real test-set traffic, never used for training)</h3>
      <div className="table-wrap">
        <table>
          <thead><tr><th>Record</th><th>True label</th><th /></tr></thead>
          <tbody>
            {examples.map((e) => (
              <tr key={e.id}>
                <td>{e.name}</td>
                <td>{e.label}</td>
                <td><Link className="btn small" href={`/detect/?sample=${e.id}`}>Detect this record</Link></td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}

function CatalogList() {
  const [classes, setClasses] = useState<TrafficClass[] | null>(null);
  const [error, setError] = useState("");
  useEffect(() => {
    Api.catalog().then((r) => setClasses(r.classes)).catch((e: Error) => setError(e.message));
  }, []);

  if (error) return <p className="error-box">{error}</p>;
  if (!classes) return <p className="muted">Loading…</p>;
  return (
    <>
      <h1>Attack catalog</h1>
      <p className="muted">The detector knows Normal traffic and 12 attack types from the Edge-IIoTset dataset.</p>
      <div className="grid">
        {classes.map((c) => (
          <Link key={c.id} className="tile" href={`/catalog/?id=${encodeURIComponent(c.id)}`}>
            <div className="tile-title">{c.name}</div>
            <p>
              <span className="tag">{c.category}</span>
              <span className="tag">{c.protocol}</span>
            </p>
            <p className="muted">{c.description}</p>
            <p className="hint">{typeof c.examples === "number" ? c.examples : c.examples.length} example records</p>
          </Link>
        ))}
      </div>
    </>
  );
}

function CatalogPage() {
  const id = useSearchParams().get("id");
  return id ? <CatalogDetail id={id} /> : <CatalogList />;
}

export default function Page() {
  return (
    <Suspense fallback={<p className="muted">Loading…</p>}>
      <CatalogPage />
    </Suspense>
  );
}
