import type { Detection } from "@/lib/api";
import { correctnessText, pct, verdictReason, verdictTitle } from "@/lib/format";

export default function Verdict({ result }: { result: Detection }) {
  const ranking = result.ranking ?? [];
  const check = correctnessText(result.correct, result.true_label);
  return (
    <div className="verdict-block" data-testid="verdict">
      <div className={`verdict verdict-${result.kind}`}>
        <div className="verdict-title">{verdictTitle(result.kind, result.label)}</div>
        <p>{verdictReason(result.kind, result.predicted_class, result.confidence, result.threshold)}</p>
      </div>
      {check && <p className={`truth ${result.correct ? "ok" : "bad"}`}>{check}</p>}
      {ranking.length > 0 && (
        <>
          <h3>Most likely classes</h3>
          <div className="bars">
            {ranking.slice(0, 5).map((r) => (
              <div className="bar-row" key={r.cls}>
                <span className="bar-label">{r.cls}</span>
                <span className="bar-track">
                  <span className="bar" style={{ width: `${(r.p * 100).toFixed(1)}%` }} />
                  <span className="bar-threshold" style={{ left: `${(result.threshold * 100).toFixed(1)}%` }} />
                </span>
                <span className="bar-value">{pct(r.p, 1)}</span>
              </div>
            ))}
          </div>
          <p className="hint">The orange line is the threshold. Below it the answer is “Unknown attack”.</p>
        </>
      )}
      <p className="hint">
        Saved as result #{result.id} · model <code>{result.model}</code> · {new Date(result.created_at).toLocaleString()}
      </p>
    </div>
  );
}
