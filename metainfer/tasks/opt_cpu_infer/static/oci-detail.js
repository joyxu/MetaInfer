/** opt-cpu-infer detail-view: ratchet journey + baseline + best candidate. */

import { html } from "htm/preact";
import { useCallback, useEffect, useState } from "preact/hooks";

const API = (taskId, path) => `/api/opt-cpu-infer/${taskId}/${path}`;
const withTimeout = (p, ms = 8000) =>
  Promise.race([p, new Promise((_, rej) => setTimeout(() => rej(new Error("timeout")), ms))]);

function useRuntimeData(taskId) {
  const [data, setData] = useState({ iterations: [], baseline: null, best: null });
  const refresh = useCallback(async () => {
    if (!taskId) return;
    const [it, b, w] = await Promise.all([
      withTimeout(fetch(API(taskId, "iterations")).then((r) => (r.ok ? r.json() : []))).catch(() => []),
      withTimeout(fetch(API(taskId, "baseline")).then((r) => (r.ok ? r.json() : null))).catch(() => null),
      withTimeout(fetch(API(taskId, "best")).then((r) => (r.ok ? r.json() : null))).catch(() => null),
    ]);
    setData({ iterations: it, baseline: b, best: w });
  }, [taskId]);
  useEffect(() => { refresh(); }, [refresh]);
  useEffect(() => {
    if (!taskId) return;
    const id = setInterval(refresh, 6000);
    return () => clearInterval(id);
  }, [taskId, refresh]);
  return { ...data, refresh };
}

export default function OciDetailView({ taskId }) {
  const rt = useRuntimeData(taskId);
  return html`
    <div class="oci-root">
      ${rt.baseline && html`
        <section class="oci-card">
          <h3>Baseline (oracle-measured)</h3>
          <p>
            ppl ${rt.baseline.ppl} · primary ${rt.baseline.primary_ts} t/s
            ${rt.baseline.secondary_ts != null ? ` · secondary ${rt.baseline.secondary_ts} t/s` : ""}
          </p>
        </section>
      `}
      ${rt.best && html`
        <section class="oci-card oci-best">
          <h3>Best candidate</h3>
          <p>iter ${rt.best.iteration} · +${rt.best.gain_pct}% (${rt.best.baseline_ts} → ${rt.best.primary_ts} t/s) via ${rt.best.change_kinds.join(", ")}</p>
        </section>
      `}
      <section class="oci-card">
        <h3>Ratchet iterations</h3>
        <table class="oci-table">
          <thead><tr><th>#</th><th>mechanism</th><th>result</th><th>gain</th></tr></thead>
          <tbody>
            ${rt.iterations.map((it) => html`
              <tr key=${it.n}>
                <td>${it.n}</td>
                <td>${(it.hypothesis || {}).mechanism || it.failure_reason || "—"}</td>
                <td>${it.accepted ? "ACCEPTED" : (it.status === "success" ? "rejected/recorded" : "chain failed")}</td>
                <td>${it.gain_pct != null ? `${it.gain_pct}%` : "—"}</td>
              </tr>`)}
          </tbody>
        </table>
      </section>
    </div>
  `;
}
