// Pure layout for the Rank Loom: one node column per list, threads into a fused column.
export function layoutLoom(lists, fused, opts = {}) {
  const { width = 720, rowH = 34, padX = 70, padY = 36, topN = 10 } = opts;
  const cols = lists.length + 1;
  const colX = (i) => (cols === 1 ? width / 2 : padX + i * ((width - 2 * padX) / (cols - 1)));
  const nodeY = (rank) => padY + (rank - 1) * rowH;

  const columns = lists.map((list, i) => ({
    label: list.label,
    index: i,
    x: colX(i),
    nodes: list.ranking.slice(0, topN).map((id, j) => ({ id, rank: j + 1, x: colX(i), y: nodeY(j + 1) })),
  }));
  const fusedColumn = {
    label: "fused",
    index: lists.length,
    x: colX(lists.length),
    nodes: fused.slice(0, topN).map((e, j) => ({ id: e.id, rank: j + 1, score: e.score, x: colX(lists.length), y: nodeY(j + 1) })),
  };
  const fusedY = new Map(fusedColumn.nodes.map((n) => [n.id, n.y]));
  const threads = [];
  for (const col of columns) {
    for (const n of col.nodes) {
      const y2 = fusedY.get(n.id);
      if (y2 === undefined) continue;
      const x2 = fusedColumn.x;
      const mid = (n.x + x2) / 2;
      threads.push({ docId: n.id, listIndex: col.index, x1: n.x, y1: n.y, x2, y2, d: `M ${n.x} ${n.y} C ${mid} ${n.y}, ${mid} ${y2}, ${x2} ${y2}` });
    }
  }
  return { width, height: padY * 2 + (topN - 1) * rowH, columns, fused: fusedColumn, threads };
}

export const THREAD_COLORS = ["#5B9BD5", "#9DB4FF", "#4FC3C7", "#C792EA", "#8FB8DE", "#7AA2F7", "#A5C8E4"];
