import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { rrfFuse, arithmetic } from "../lib/rrf.js";
import { layoutLoom } from "../lib/loom.js";
import { rankChangeSentence, rankOf } from "../lib/sentence.js";
import { classifyTick, buildTicks, filterTicks, countTicks, deltaLabel } from "../lib/evalhelpers.js";
import { contrastRatio } from "../lib/contrast.js";

const vectors = JSON.parse(readFileSync(new URL("../../fixtures/rrf_vectors.json", import.meta.url), "utf8"));

test("client RRF matches the shared Python reference vectors", () => {
  for (const c of vectors.cases) {
    const got = rrfFuse(c.lists, c.k);
    assert.deepEqual(got.map((e) => e.id), c.expected.map(([id]) => id), c.name);
    got.forEach((e, i) => assert.ok(Math.abs(e.score - c.expected[i][1]) < vectors.tolerance, c.name));
  }
  assert.throws(() => rrfFuse([["a"]], 0), RangeError);
});

test("arithmetic string", () => {
  const [b] = rrfFuse([["B", "C"], ["A", "B"]], 60);
  assert.equal(arithmetic(b, 60), "1/61 + 1/62 = 0.0325");
});

test("layout is deterministic and threads join list nodes to fused nodes", () => {
  const lists = [{ label: "original", ranking: ["a", "b", "c"] }, { label: "variant 1", ranking: ["c", "a", "z"] }];
  const fused = rrfFuse(lists.map((l) => l.ranking), 60);
  const one = layoutLoom(lists, fused, { width: 600 });
  const two = layoutLoom(lists, fused, { width: 600 });
  assert.deepEqual(one, two);
  assert.equal(one.columns.length, 2);
  assert.equal(one.columns[0].nodes[0].x, 70);
  assert.equal(one.fused.x, 530);
  assert.equal(one.columns[0].nodes[1].y, one.columns[0].nodes[0].y + 34);
  assert.ok(one.threads.every((t) => t.x2 === one.fused.x && t.d.startsWith("M ")));
  assert.equal(one.threads.filter((t) => t.docId === "a").length, 2);
});

test("rank change sentences", () => {
  assert.equal(rankChangeSentence(4, 1), "Fusion moved the answer from #4 to #1.");
  assert.equal(rankChangeSentence(1, 3), "Fusion moved the answer from #1 to #3. Fusion hurt here.");
  assert.equal(rankChangeSentence(2, 2), "Fusion did not help here.");
  assert.match(rankChangeSentence(null, 3), /single query missed it/);
  assert.match(rankChangeSentence(3, null), /Fusion lost the answer/);
  assert.equal(rankOf(["x", "g", "y"], ["g"]), 2);
  assert.equal(rankOf(["x"], ["g"]), null);
});

test("tick classification, filters and counts", () => {
  assert.equal(classifyTick(8, 2), "rescued");
  assert.equal(classifyTick(2, null), "broken");
  assert.equal(classifyTick(1, 1), "hit");
  assert.equal(classifyTick(null, 9), "miss");
  assert.equal(classifyTick(null, 3, 5, true), "hit");
  const qs = [
    { id: "1", style: "terse", arms: { A: { gold_rank: 9 }, C: { gold_rank: 1 } } },
    { id: "2", style: "well-formed", arms: { A: { gold_rank: 1 }, C: { gold_rank: null } } },
    { id: "3", style: "terse", arms: { A: { gold_rank: 2 }, C: { gold_rank: 2 } } },
  ];
  const ticks = buildTicks(qs, "C");
  assert.deepEqual(countTicks(ticks), { hit: 1, miss: 0, rescued: 1, broken: 1, total: 3 });
  assert.equal(filterTicks(ticks, { mode: "broken" }).length, 1);
  assert.equal(filterTicks(ticks, { style: "terse" }).length, 2);
  assert.equal(filterTicks(ticks, { mode: "rescued", style: "well-formed" }).length, 0);
});

test("delta formatter says within noise when the CI spans zero", () => {
  assert.equal(deltaLabel("recall@5", { mean: 0.03, lo: -0.05, hi: 0.11 }, 60), "+0.03 recall@5. Within noise on 60 questions.");
  assert.match(deltaLabel("recall@5", { mean: -0.1, lo: -0.2, hi: -0.03 }, 60), /^-0\.10 recall@5\. Outside noise/);
});

test("contrast helper meets AA for ink and muted on bg", () => {
  assert.ok(contrastRatio("#E4ECF3", "#04060D") >= 4.5);
  assert.ok(contrastRatio("#6A8AA6", "#04060D") >= 4.5);
});
