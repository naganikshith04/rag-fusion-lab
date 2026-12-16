import json
import re
from pathlib import Path

import pytest

from ragfusion.eval import aggregate, question_metrics

ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {".git", "node_modules", ".next", "data", "__pycache__", ".pytest_cache", ".venv"}


def tracked_files():
    for p in ROOT.rglob("*"):
        if p.is_file() and not (set(p.relative_to(ROOT).parts) & SKIP_DIRS) and ".egg-info" not in str(p):
            yield p


def test_no_dataset_files_or_large_files():
    assert "data/" in (ROOT / ".gitignore").read_text()
    for p in tracked_files():
        assert p.name not in ("corpus.jsonl", "queries.jsonl"), p
        assert "qrels" not in p.relative_to(ROOT).parts, p
        assert p.stat().st_size < 2_000_000, f"{p} is too large"


def test_ci_workflow_runs_offline_pytest():
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text()
    assert "python -m pytest" in ci and "3.12" in ci and "corpus" in ci and "npm test" in ci


def test_requirements_fully_pinned():
    lines = [l for l in (ROOT / "requirements.txt").read_text().splitlines() if l.strip()]
    assert lines and all("==" in l for l in lines)


def test_env_example_lists_every_env_var():
    example = (ROOT / ".env.example").read_text()
    names = set()
    for p in (ROOT / "backend").rglob("*.py"):
        names |= set(re.findall(r'(?:environ\.get|_env)\(\s*"([A-Z_]+)"', p.read_text(encoding="utf-8")))
    assert names
    for n in names:
        assert n + "=" in example, n


def reports():
    return sorted((ROOT / "reports").glob("*.json"))


def test_committed_reports_replay_to_stored_aggregates():
    files = reports()
    if not files:
        pytest.skip("no committed run yet; results are added after the first real eval")
    for f in files:
        rep = json.loads(f.read_text(encoding="utf-8"))
        for q in rep["questions"]:
            for arm, got in q["arms"].items():
                m = question_metrics(got["ranking"], q["gold"])
                for key in ("recall@5", "recall@20", "mrr@10"):
                    assert got[key] == pytest.approx(m[key], abs=1e-6)
        again = aggregate(rep["questions"], list(rep["arms"]), rep["header"]["seed"])
        assert again == rep["arms"]


def test_readme_sections_and_links():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for heading in ("What it does", "Quickstart", "Architecture", "Beyond the original", "Evaluation", "Limitations"):
        assert re.search(rf"^#+\s+{heading}", readme, re.M), heading
    assert "Built with AI assistance." in readme
    for target in re.findall(r"\]\(([^)#]+)\)", readme):
        if not target.startswith("http"):
            assert (ROOT / target).exists(), target


def test_readme_results_table_matches_reports():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    m = re.search(r"<!-- results:start -->(.*?)<!-- results:end -->", readme, re.S)
    assert m
    files = reports()
    if not files:
        assert "No committed run yet" in m.group(1)
        return
    rep = json.loads(files[-1].read_text(encoding="utf-8"))
    nums = [float(x) for x in re.findall(r"\d+\.\d+", m.group(1))]
    for entry in rep["arms"].values():
        for metric in ("recall@5", "recall@20", "mrr@10"):
            assert any(abs(n - entry[metric]["mean"]) < 0.0006 for n in nums), metric
