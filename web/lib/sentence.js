// Plain-language statement of how the gold doc's rank moved. Ranks are 1-based or null (not retrieved).
export function rankChangeSentence(baseRank, fusedRank) {
  if (baseRank == null && fusedRank == null) return "Neither the single query nor fusion retrieved the answer.";
  if (baseRank == null) return `Fusion found the answer at #${fusedRank}; the single query missed it.`;
  if (fusedRank == null) return `Fusion lost the answer the single query had at #${baseRank}.`;
  if (fusedRank < baseRank) return `Fusion moved the answer from #${baseRank} to #${fusedRank}.`;
  if (fusedRank > baseRank) return `Fusion moved the answer from #${baseRank} to #${fusedRank}. Fusion hurt here.`;
  return "Fusion did not help here.";
}

export function rankOf(ids, goldIds) {
  const gold = new Set(goldIds);
  const i = ids.findIndex((id) => gold.has(id));
  return i === -1 ? null : i + 1;
}
