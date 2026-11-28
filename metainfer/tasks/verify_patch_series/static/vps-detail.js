/** verify-patch-series detail-view body.

  Self-contained: fetches /iterations, /verdict, /gate-report and
  /state-graph from ``/api/verify-patch-series/<taskId>/`` and renders
  the six-gate ladder + verdict summary. No custom widgets — plain html.
*/

import { html } from "htm/preact";
import { useCallback, useEffect, useState } from "preact/hooks";

const API = (taskId, path) => `/api/verify-patch-series/${taskId}/${path}`;
const withTimeout = (p, ms = 8000) =>
  Promise.race([
    p,
    new Promise((_, rej) => setTimeout(() => rej(new Error("timeout")), ms)),
  ]);

const AXES = ["apply", "build", "schema", "function", "regression", "claim"];

function useRuntimeData(taskId) {
  const [data, setData] = useState({
    iterations: [], verdict: null, gates: null, graph: null,
  });
  const refresh = useCallback(async () => {
    if (!taskId) return;
    const [it, v, g, s] = await Promise.all([
      withTimeout(fetch(API(taskId, "iterations")).then((r) => r.ok ? r.json() : [])).catch(() => []),
      withTimeout(fetch(API(taskId, "verdict")).then((r) => (r.ok ? r.json() : null))).catch(() => null),
      withTimeout(fetch(API(taskId, "gate-report")).then((r) => (r.ok ? r.json() : null))).catch(() => null),
      withTimeout(fetch(API(taskId, "state-graph")).then((r) => (r.ok ? r.json() : null))).catch(() => null),
    ]);
    setData({ iterations: it, verdict: v, gates: g, graph: s });
  }, [taskId]);
  useEffect(() => { refresh(); }, [refresh]);
  useEffect(() => {
    if (!taskId) return;
    const id = setInterval(refresh, 5000);
    return () => clearInterval(id);
  }, [taskId, refresh]);
  return { ...data, refresh };
}

function pill(kind) {
  const cls = kind === "pass" || kind === "ok" || kind === "success"
    ? "vps-ok" : (kind === "skipped" ? "vps-skip" : "vps-bad");
  return html`<span class="${cls} vps-pill">${kind}</span>`;
}

export default function VpsDetailView({ taskId, run, status, data }) {
  const rt = useRuntimeData(taskId);
  const verdict = rt.verdict?.verdict;
  const stages = rt.gates?.stages || [];
  const byId = {};
  for (const s of stages) byId[s.id] = s;

  return html`
    <div class="vps-root">
      <section class="vps-card">
        <h3>Verdict</h3>
        ${verdict
          ? html`
            <p class="vps-verdict vps-${verdict.overall}">
              ${verdict.overall.toUpperCase()}
            </p>
            <div class="vps-axes">
              ${AXES.map(
                (a) => html`<span key=${a}>${a}: ${pill(verdict.axes[a] || "missing")}</span>`
              )}
            </div>
            <p class="vps-dim">
              evidence chain: ${verdict.evidence_chain_ok ? "accepted" : "not accepted"}
              — source: ${rt.verdict.source}
            </p>`
          : html`<p class="vps-dim">no verdict yet</p>`}
      </section>

      <section class="vps-card">
        <h3>Gate ladder (iteration ${rt.gates?.iteration ?? "—"})</h3>
        <ul class="vps-gates">
          ${stages.length === 0
            ? html`<li class="vps-dim">no gate report yet</li>`
            : stages.map(
                (s) => html`
                  <li key=${s.id}>
                    ${pill(s.skipped ? "skipped" : s.passed ? "pass" : "fail")}
                    <b>${s.id}</b> ${s.name} —
                    <span class="vps-dim">${s.summary || s.reason || ""}</span>
                  </li>`
              )}
        </ul>
      </section>

      <section class="vps-card">
        <h3>Iterations</h3>
        <table class="vps-table">
          <thead>
            <tr><th>#</th><th>status</th><th>D verdict</th><th>gates</th><th>verdict</th></tr>
          </thead>
          <tbody>
            ${rt.iterations.map(
              (it) => html`
                <tr key=${it.n}>
                  <td>${it.n}</td>
                  <td>${pill(it.status === "success" ? "success" : "fail")}</td>
                  <td>${it.phases?.D_review?.verdict || "—"}</td>
                  <td>${it.phases?.C_verify?.passed ? "pass" : "fail"}</td>
                  <td>${it.verdict?.overall || it.failure_reason || "—"}</td>
                </tr>`
            )}
          </tbody>
        </table>
      </section>
    </div>
  `;
}
