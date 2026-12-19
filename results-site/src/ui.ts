// Small helpers shared by every view of the page.

export function esc(value: unknown): string {
  return String(value ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

export const pct = (v: number | null | undefined, digits = 2): string =>
  v == null ? "—" : `${(v * 100).toFixed(digits)}%`;
export const num = (v: number | null | undefined, digits = 4): string =>
  v == null ? "—" : v.toFixed(digits);
export const int = (v: number | null | undefined): string =>
  v == null ? "—" : Math.round(v).toLocaleString("en-US");

export function signedPts(diff: number): string {
  const pts = diff * 100;
  return `${pts >= 0 ? "+" : "−"}${Math.abs(pts).toFixed(2)} pts`;
}

export function section(id: string, title: string, intro: string, body: string): string {
  return `<section class="card" id="${id}">
    <h2>${esc(title)}</h2>
    ${intro ? `<p class="intro">${intro}</p>` : ""}
    ${body}
  </section>`;
}

export function table(head: string[], rows: string[][], opts: { numericFrom?: number; rowClass?: (i: number) => string } = {}): string {
  const from = opts.numericFrom ?? 1;
  const th = head.map((h, i) => `<th class="${i >= from ? "num" : ""}">${esc(h)}</th>`).join("");
  const tr = rows
    .map((r, ri) => `<tr class="${opts.rowClass?.(ri) ?? ""}">${r
      .map((c, i) => `<td class="${i >= from ? "num" : ""}">${c}</td>`)
      .join("")}</tr>`)
    .join("");
  return `<div class="table-wrap"><table><thead><tr>${th}</tr></thead><tbody>${tr}</tbody></table></div>`;
}

export const pm = (m: { mean: number; std: number } | null | undefined, digits = 1): string =>
  m == null ? "—" : `${(m.mean * 100).toFixed(digits)}%<span class="pm"> ± ${(m.std * 100).toFixed(digits)}</span>`;
