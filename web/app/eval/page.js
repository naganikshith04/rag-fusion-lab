"use client";
import { useEffect, useMemo, useState } from "react";
import { request, describeError } from "../../lib/api.js";
import { buildTicks, filterTicks, countTicks, deltaLabel, formatInterval } from "../../lib/evalhelpers.js";

const TICK_WORD = { hit: "hit", miss: "miss", rescued: "rescued by fusion", broken: "broken by fusion" };

export default function EvalPage() {
  const [runs, setRuns] = useState(null);
  const [runId, setRunId] = useState("");
  const [report, setReport] = useState(null);
  const [error, setError] = useState(null);
  const [loading, setLoading] = useState(false);
  const [mode, setMode] = useState("all");
  const [style, setStyle] = useState("all");
  const [fusionArm, setFusionArm] = useState("C");
  const [open, setOpen] = useState(null);

  useEffect(() => {
    request("/eval/runs").then((b) => { setRuns(b.runs); if (b.runs[0]) setRunId(b.runs[0].run_id); }).catch(setError);
  }, []);

  useEffect(() => {
    if (!runId) return;
    setLoading(true); setReport(null); setOpen(null);
    request(`/eval/runs/${encodeURIComponent(runId)}`).then(setReport).catch(setError).finally(() => setLoading(false));
  }, [runId]);

  const arms = report ? Object.keys(report.arms) : [];
  const rows = useMemo(() => {
    if (!report) return [];
    return arms.map((arm) => {
      const all = buildTicks(report.questions, arm);
      // Rescued/broken are judged for the chosen fusion arm; the filter hides questions in every row alike.
      const keep = new Set(filterTicks(buildTicks(report.questions, fusionArm), { mode, style }).map((t) => t.id));
      const shown = all.filter((t) => keep.has(t.id));
      return { arm, ticks: shown, counts: countTicks(shown) };
    });
  }, [report, mode, style, fusionArm]);

  const n = report?.header.n_questions ?? 0;
  const openQ = report?.questions.find((q) => q.id === open);

  return (
    <>
      <h1>Eval notebook</h1>
      <p className="lead">Per-question outcomes for every retrieval arm. Differences are paired against the single-query baseline.</p>

      {error && !report && (
        <div className="state error" role="alert"><p><strong>Could not load runs.</strong> {describeError(error)}</p></div>
      )}
      {runs && runs.length === 0 && (
        <div className="state"><p>No runs yet. <code className="mono">make eval</code> logs one.</p></div>
      )}
      {runs && runs.length > 0 && (
        <div className="controls">
          <label htmlFor="run">Run</label>
          <select id="run" value={runId} onChange={(e) => setRunId(e.target.value)}>
            {runs.map((r) => <option key={r.run_id} value={r.run_id}>{r.run_id}</option>)}
          </select>
        </div>
      )}
      {loading && <div className="state" role="status"><p>Loading run.</p><div className="skeleton" style={{ width: "70%" }} /><div className="skeleton" style={{ width: "50%" }} /></div>}

      {report && (
        <>
          <div className="run-header">
            <span>seed <b>{report.header.seed}</b></span>
            <span>RRF k <b>{report.header.rrf_k}</b></span>
            <span>model <b>{report.header.model}</b></span>
            <span>digest <b>{String(report.header.model_digest).slice(0, 12)}</b></span>
            <span>corpus <b>{report.header.corpus_hash.slice(0, 12)}</b></span>
            <span>docs <b>{report.header.n_docs}</b></span>
            <span>questions <b>{n}</b></span>
            <span>expansion fallback <b>{(report.header.fallback_rate * 100).toFixed(1)}%</b></span>
          </div>

          <div className="table-scroll">
            <table>
              <caption className="muted">Mean with 95% bootstrap CI. Paired delta is against arm A.</caption>
              <thead><tr><th>Arm</th><th className="num">recall@5</th><th className="num">recall@20</th><th className="num">MRR@10</th><th>Paired delta (recall@5)</th><th className="num">rescued / broken / tie</th><th className="num">P50 / P95 ms</th><th className="num">LLM calls</th></tr></thead>
              <tbody>
                {arms.map((arm) => {
                  const e = report.arms[arm];
                  return (
                    <tr key={arm}>
                      <td>{arm}: {e.label}</td>
                      <td className="num">{formatInterval(e["recall@5"])}</td>
                      <td className="num">{formatInterval(e["recall@20"])}</td>
                      <td className="num">{formatInterval(e["mrr@10"])}</td>
                      <td>{arm === "A" ? <span className="muted">baseline</span> : deltaLabel("recall@5", e.delta_vs_A["recall@5"], n)}</td>
                      <td className="num">{e.counts.rescued} / {e.counts.broken} / {e.counts.tie}</td>
                      <td className="num">{e.latency_ms.p50.toFixed(1)} / {e.latency_ms.p95.toFixed(1)}</td>
                      <td className="num">{e.llm_calls_mean.toFixed(2)}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>

          <h2>Question strip</h2>
          <div className="controls" role="group" aria-label="Filters">
            <label htmlFor="farm">Fusion arm</label>
            <select id="farm" value={fusionArm} onChange={(e) => setFusionArm(e.target.value)}>
              {arms.filter((a) => a !== "A").map((a) => <option key={a} value={a}>{a}</option>)}
            </select>
            {["all", "rescued", "broken"].map((m) => (
              <button key={m} className="ghost" aria-pressed={mode === m} onClick={() => setMode(m)}>
                {m === "all" ? "All questions" : m === "rescued" ? "Rescued by fusion" : "Broken by fusion"}
              </button>
            ))}
            {["all", "terse", "well-formed"].map((s) => (
              <button key={s} className="ghost" aria-pressed={style === s} onClick={() => setStyle(s)}>
                {s === "all" ? "Any style" : s === "terse" ? "Terse" : "Well-formed"}
              </button>
            ))}
          </div>
          <div className="legend" aria-hidden="true"><span>filled grey: hit in top 5</span><span>dotted: miss</span><span style={{ color: "var(--accent)" }}>mint, tall: rescued</span><span style={{ color: "var(--accent2)" }}>amber, tall: broken</span></div>

          {rows.map(({ arm, ticks, counts }) => (
            <div key={arm} className="strip-row">
              <div>{arm}: <span className="muted">{report.arms[arm].label}</span></div>
              <div className="ticks" role="list" aria-label={`Outcomes for arm ${arm}`}>
                {ticks.map((t) => (
                  <button key={t.id} role="listitem" className={`tick ${t.tick}`} aria-expanded={open === t.id}
                    aria-label={`Question ${t.id}, ${TICK_WORD[t.tick]}`} title={`${t.id}: ${TICK_WORD[t.tick]}`}
                    onClick={() => setOpen(open === t.id ? null : t.id)} />
                ))}
              </div>
              <div className="counts">{counts.hit} hit, {counts.miss} miss, {counts.rescued} rescued, {counts.broken} broken of {counts.total}</div>
            </div>
          ))}

          {openQ && (
            <div className="panel detail" aria-live="polite">
              <h3>{openQ.id}: {openQ.text}</h3>
              <p className="muted">Style {openQ.style}. Gold {openQ.gold.join(", ")}.</p>
              <div className="table-scroll">
                <table>
                  <thead><tr><th>Arm</th><th className="num">Gold rank</th><th className="num">recall@5</th></tr></thead>
                  <tbody>
                    {arms.map((a) => (
                      <tr key={a}><td>{a}</td><td className="num">{openQ.arms[a].gold_rank ?? "not found"}</td><td className="num">{openQ.arms[a]["recall@5"].toFixed(2)}</td></tr>
                    ))}
                  </tbody>
                </table>
              </div>
              {openQ.variants.length > 0 ? (
                <div className="table-scroll">
                  <table>
                    <thead><tr><th>Variant</th><th className="num">Cosine to original</th><th>Gold found only by this variant</th><th>Gold it lost</th></tr></thead>
                    <tbody>
                      {openQ.variants.map((v, i) => (
                        <tr key={i}><td>{v.text}</td><td className="num">{v.cosine.toFixed(3)}</td><td className="mono">{v.unique_found.join(", ") || "-"}</td><td className="mono">{v.lost.join(", ") || "-"}</td></tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              ) : <p className="muted">No variants were used for this question.</p>}
            </div>
          )}
        </>
      )}
    </>
  );
}
