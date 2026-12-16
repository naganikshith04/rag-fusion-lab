// Pure helpers for the /eval page.
export const CUTOFF = 5;

const isHit = (rank, cutoff) => rank != null && rank <= cutoff;

// hit | miss | rescued | broken, comparing an arm against the single-query baseline.
export function classifyTick(rankBase, rankArm, cutoff = CUTOFF, isBase = false) {
  const arm = isHit(rankArm, cutoff);
  if (isBase) return arm ? "hit" : "miss";
  const base = isHit(rankBase, cutoff);
  if (!base && arm) return "rescued";
  if (base && !arm) return "broken";
  return arm ? "hit" : "miss";
}

export function buildTicks(questions, arm, base = "A") {
  return questions.map((q) => {
    const rankBase = q.arms[base]?.gold_rank ?? null;
    const rankArm = q.arms[arm]?.gold_rank ?? null;
    return { id: q.id, style: q.style, rankBase, rankArm, tick: classifyTick(rankBase, rankArm, CUTOFF, arm === base) };
  });
}

// mode: all | rescued | broken ; style: all | terse | well-formed
export function filterTicks(ticks, { mode = "all", style = "all" } = {}) {
  return ticks.filter((t) => (mode === "all" || t.tick === mode) && (style === "all" || t.style === style));
}

export function countTicks(ticks) {
  const c = { hit: 0, miss: 0, rescued: 0, broken: 0, total: ticks.length };
  for (const t of ticks) c[t.tick] += 1;
  return c;
}

// d = { mean, lo, hi }. Mirrors ragfusion.eval.delta_label.
export function deltaLabel(metric, d, n) {
  const sign = d.mean > 0 ? "+" : d.mean < 0 ? "-" : "";
  const verdict = d.lo <= 0 && 0 <= d.hi ? "Within noise" : "Outside noise";
  return `${sign}${Math.abs(d.mean).toFixed(2)} ${metric}. ${verdict} on ${n} questions.`;
}

export const formatInterval = (d) => `${d.mean.toFixed(3)} [${d.lo.toFixed(3)}, ${d.hi.toFixed(3)}]`;
