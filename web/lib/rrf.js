// Client-side reciprocal rank fusion. Mirrors backend/ragfusion/fusion.py.
export function rrfFuse(lists, k = 60) {
  if (!(k > 0)) throw new RangeError("k must be > 0");
  const acc = new Map();
  lists.forEach((list, li) => {
    const seen = new Set();
    let rank = 0;
    for (const id of list) {
      if (seen.has(id)) continue;
      seen.add(id);
      rank += 1;
      const entry = acc.get(id) ?? { id, score: 0, terms: [] };
      const term = 1 / (k + rank);
      entry.score += term;
      entry.terms.push({ list: li, rank, term });
      acc.set(id, entry);
    }
  });
  return [...acc.values()].sort((a, b) => {
    if (Math.abs(b.score - a.score) > 1e-12) return b.score - a.score;
    return a.id < b.id ? -1 : a.id > b.id ? 1 : 0;
  });
}

// "1/61 + 1/62 = 0.0325"
export function arithmetic(entry, k) {
  const parts = entry.terms.map((t) => `1/${k + t.rank}`);
  return `${parts.join(" + ")} = ${entry.score.toFixed(4)}`;
}
