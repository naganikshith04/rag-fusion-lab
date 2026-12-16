"use client";
import { useEffect, useMemo, useState } from "react";
import { request, describeError } from "../lib/api.js";
import { rrfFuse, arithmetic } from "../lib/rrf.js";
import { layoutLoom, THREAD_COLORS } from "../lib/loom.js";
import { rankChangeSentence, rankOf } from "../lib/sentence.js";

function useReducedMotion() {
  const [reduced, setReduced] = useState(false);
  useEffect(() => {
    const mq = window.matchMedia("(prefers-reduced-motion: reduce)");
    setReduced(mq.matches);
    const on = (e) => setReduced(e.matches);
    mq.addEventListener("change", on);
    return () => mq.removeEventListener("change", on);
  }, []);
  return reduced;
}

export default function SearchPage() {
  const reduced = useReducedMotion();
  const [questions, setQuestions] = useState([]);
  const [qid, setQid] = useState("");
  const [text, setText] = useState("");
  const [nVariants, setNVariants] = useState(4);
  const [k, setK] = useState(60);
  const [status, setStatus] = useState("idle");
  const [error, setError] = useState(null);
  const [data, setData] = useState(null);
  const [gold, setGold] = useState([]);
  const [revealed, setRevealed] = useState(0);
  const [hover, setHover] = useState(null);
  const [tableView, setTableView] = useState(false);

  useEffect(() => {
    request("/questions").then((b) => setQuestions(b.questions)).catch(() => {});
  }, []);

  useEffect(() => {
    if (!data) return;
    const total = data.lists.length + 1;
    if (reduced) { setRevealed(total); return; }
    setRevealed(0);
    let n = 0;
    const timer = setInterval(() => { n += 1; setRevealed(n); if (n >= total) clearInterval(timer); }, 220);
    return () => clearInterval(timer);
  }, [data, reduced]);

  function pick(id) {
    setQid(id);
    const q = questions.find((x) => x.id === id);
    if (q) { setText(q.text); setGold(q.gold); }
    else setGold([]);
  }

  async function run(variants = nVariants) {
    if (!text.trim()) return;
    setStatus("loading"); setError(null); setData(null); setRevealed(0);
    try {
      const body = await request("/search", {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ query: text, strategy: "C", k: 20, n_variants: variants }),
      });
      setData(body); setStatus("ready");
    } catch (e) {
      setError(e); setStatus("error");
    }
  }

  const lists = data?.lists ?? [];
  const fused = useMemo(() => (data ? rrfFuse(lists.map((l) => l.ranking), k) : []), [data, k]);
  const loom = useMemo(
    () => (data ? layoutLoom(lists, fused, { width: Math.max(560, 140 * (lists.length + 1)) }) : null),
    [data, fused],
  );
  const hovered = fused.find((e) => e.id === hover);
  const goldSet = new Set(gold);
  const baseRank = data ? rankOf(lists[0]?.ranking ?? [], gold) : null;
  const fusedRank = data ? rankOf(fused.map((e) => e.id), gold) : null;
  const title = (id) => data?.titles?.[id] || id;

  return (
    <>
      <h1>Rank Loom</h1>
      <p className="lead">Each paraphrase of a query retrieves its own ranking. Reciprocal rank fusion weaves them into one. Scrub k to see how the order changes.</p>
      <div className="search-grid">
        <section aria-label="Query and variants">
          <div className="panel">
            <div className="field">
              <label htmlFor="fixture">Fixture question</label>
              <select id="fixture" value={qid} onChange={(e) => pick(e.target.value)}>
                <option value="">Type your own</option>
                {questions.map((q) => <option key={q.id} value={q.id}>{q.id}: {q.text.slice(0, 48)}</option>)}
              </select>
            </div>
            <div className="field">
              <label htmlFor="query">Query (max 500 characters)</label>
              <textarea id="query" maxLength={500} value={text} onChange={(e) => { setText(e.target.value); setQid(""); setGold([]); }} />
            </div>
            <div className="field">
              <label htmlFor="nv">Variants (0-6)</label>
              <input id="nv" type="number" min={0} max={6} value={nVariants} onChange={(e) => setNVariants(Math.min(6, Math.max(0, Number(e.target.value) || 0)))} />
            </div>
            <button onClick={() => run()} disabled={status === "loading" || !text.trim()}>
              {status === "loading" ? "Weaving..." : "Weave threads"}
            </button>
          </div>
          {data && (
            <div className="panel">
              <h3>Query and variants</h3>
              <ul className="chips">
                <li className="chip"><span className="swatch" style={{ background: THREAD_COLORS[0] }} /><span>{text}</span><span className="muted mono">original</span></li>
                {data.variants.map((v, i) => (
                  <li key={i} className="chip enter" style={{ animationDelay: `${i * 40}ms` }}>
                    <span className="swatch" style={{ background: THREAD_COLORS[(i + 1) % THREAD_COLORS.length] }} />
                    <span>{v.text}</span>
                    <span className="muted mono" title="cosine to original">{v.cosine.toFixed(2)}</span>
                  </li>
                ))}
              </ul>
              {data.fallback && <p className="muted">Expansion fell back to the original query only.</p>}
            </div>
          )}
        </section>

        <section aria-label="Loom">
          {status === "idle" && (
            <div className="state">
              <p>No query on the loom. Pick a fixture question or type one.</p>
            </div>
          )}
          {status === "loading" && (
            <div className="state" role="status" aria-live="polite">
              <p>Weaving: expanding the query, embedding, searching, fusing.</p>
              <div className="skeleton" style={{ width: "80%" }} /><div className="skeleton" style={{ width: "55%" }} /><div className="skeleton" style={{ width: "68%" }} />
            </div>
          )}
          {status === "error" && (
            <div className="state error" role="alert">
              <p><strong>Thread snapped{error?.stage ? ` at ${error.stage}` : ""}.</strong> {describeError(error)}</p>
              {error?.stage === "ollama_unreachable" && <button onClick={() => { setNVariants(0); run(0); }}>Search with 0 variants</button>}
              {error?.stage !== "ollama_unreachable" && <button onClick={() => run()}>Try again</button>}
            </div>
          )}
          {status === "ready" && loom && (
            <>
              <div className="controls">
                <button className="ghost" aria-pressed={tableView} onClick={() => setTableView((v) => !v)}>{tableView ? "Show loom" : "Show table view"}</button>
              </div>
              {tableView ? (
                <div className="table-scroll">
                  <table>
                    <caption className="muted">Top 10 fused documents with their rank in each list (k = {k})</caption>
                    <thead><tr><th className="num">Fused</th><th>Doc</th>{lists.map((l) => <th key={l.label} className="num">{l.label}</th>)}<th className="num">Score</th></tr></thead>
                    <tbody>
                      {fused.slice(0, 10).map((e, i) => (
                        <tr key={e.id}>
                          <td className="num">{i + 1}</td>
                          <td>{goldSet.has(e.id) ? "Answer: " : ""}{title(e.id)} <span className="muted mono">{e.id}</span></td>
                          {lists.map((l, li) => { const t = e.terms.find((x) => x.list === li); return <td key={li} className="num">{t ? t.rank : "-"}</td>; })}
                          <td className="num">{e.score.toFixed(4)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              ) : (
                <div className="loom-scroll">
                  <svg viewBox={`0 0 ${loom.width} ${loom.height + 30}`} width={loom.width} role="group" aria-label={`Rank loom: ${lists.length} lists fused with k = ${k}`}>
                    {loom.columns.concat([loom.fused]).map((c, i) => (
                      <g key={c.label} className={`reveal ${i < revealed || c === loom.fused && revealed >= lists.length ? "" : "hidden"}`}>
                        <line className="guide" x1={c.x} x2={c.x} y1={20} y2={loom.height} />
                        <text className="col-label" x={c.x} y={14}>{c.label}</text>
                      </g>
                    ))}
                    {loom.threads.map((t) => {
                      const lit = hover === t.docId;
                      const isGold = goldSet.has(t.docId);
                      return (
                        <path key={`${t.listIndex}-${t.docId}`} d={t.d}
                          className={`thread ${lit ? "lit" : hover ? "dim" : ""} ${isGold ? "gold-thread" : ""} reveal ${t.listIndex < revealed ? "" : "hidden"}`}
                          style={{ stroke: THREAD_COLORS[t.listIndex % THREAD_COLORS.length] }} />
                      );
                    })}
                    {loom.columns.map((c, ci) => c.nodes.map((n) => (
                      <g key={`${c.label}-${n.id}`} className={`node reveal ${goldSet.has(n.id) ? "gold" : ""} ${hover === n.id ? "lit" : ""} ${ci < revealed ? "" : "hidden"}`}
                        style={{ transform: `translate(${n.x}px, ${n.y}px)` }}
                        onMouseEnter={() => setHover(n.id)} onMouseLeave={() => setHover(null)}>
                        <circle r={6} tabIndex={0} role="img" onFocus={() => setHover(n.id)} onBlur={() => setHover(null)}
                          aria-label={`Rank ${n.rank} in ${c.label}: ${title(n.id)}${goldSet.has(n.id) ? ", the labeled answer" : ""}`} />
                        <text className="node-id" x={10} y={4}>{n.id}</text>
                      </g>
                    )))}
                    {loom.fused.nodes.map((n) => (
                      <g key={`fused-${n.id}`} className={`node reveal ${goldSet.has(n.id) ? "gold" : ""} ${hover === n.id ? "lit" : ""} ${revealed > lists.length - 1 ? "" : "hidden"}`}
                        style={{ transform: `translate(${n.x}px, ${n.y}px)` }}
                        onMouseEnter={() => setHover(n.id)} onMouseLeave={() => setHover(null)}>
                        <circle r={7} tabIndex={0} role="img" onFocus={() => setHover(n.id)} onBlur={() => setHover(null)}
                          aria-label={`Fused rank ${n.rank}: ${title(n.id)}, score ${n.score.toFixed(4)}${goldSet.has(n.id) ? ", the labeled answer" : ""}`} />
                        <text className="node-id" x={-10} y={4} textAnchor="end">{n.id}</text>
                      </g>
                    ))}
                  </svg>
                </div>
              )}
              <div className="slider">
                <label htmlFor="k">RRF k</label>
                <input id="k" type="range" min={1} max={200} step={1} value={k} onChange={(e) => setK(Number(e.target.value))} aria-valuetext={`k equals ${k}`} />
                <span className="num" style={{ minWidth: 36, textAlign: "right" }}>{k}</span>
              </div>
              <div className="arith" aria-live="polite">
                {hovered ? `${title(hovered.id)}: ${arithmetic(hovered, k)}` : <span className="muted">Hover or focus a node to see its RRF arithmetic.</span>}
              </div>
            </>
          )}
        </section>

        <section aria-label="Answer and timings">
          <div className="panel">
            <h3>Labeled answer</h3>
            {status === "ready" && gold.length > 0 ? (
              <>
                {gold.map((g) => (
                  <div key={g} className="gold-pin"><span className="mark" aria-hidden="true" /><div><strong>{title(g)}</strong><div className="muted mono">{g}</div></div></div>
                ))}
                <p className="sentence">{rankChangeSentence(baseRank, fusedRank)}</p>
              </>
            ) : (
              <p className="muted">Choose a fixture question to pin its labeled answer here.</p>
            )}
          </div>
          {data && (
            <div className="panel">
              <h3>Stage timings</h3>
              <div className="timers">
                {Object.entries(data.timings_ms).map(([s, ms]) => <span key={s}>{s} {ms.toFixed(1)} ms</span>)}
                <span>LLM calls {data.llm_calls}</span>
              </div>
            </div>
          )}
        </section>
      </div>
    </>
  );
}
