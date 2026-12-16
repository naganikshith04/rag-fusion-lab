import json

from ragfusion.eval import DEFAULT_ARMS, delta_label, main, render_markdown, run_dry_fixture
from ragfusion.store import Store


def test_fixture_end_to_end_is_deterministic(tmp_path):
    s1, s2 = Store(), Store()
    r1 = run_dry_fixture(s1, tmp_path)
    r2 = run_dry_fixture(s2)
    assert json.dumps(r1, sort_keys=True) == json.dumps(r2, sort_keys=True)
    run_id = r1["header"]["run_id"]
    assert set(r1["arms"]) == set(DEFAULT_ARMS)
    assert s1.count("runs") == 1 and s1.count("results") == 10 * len(DEFAULT_ARMS) and s1.count("variants") > 0
    assert s1.list_runs()[0]["run_id"] == run_id
    assert (tmp_path / f"{run_id}.json").is_file() and (tmp_path / f"{run_id}.md").is_file()
    md = render_markdown(r1)
    assert all(f"| {arm}:" in md for arm in DEFAULT_ARMS)
    assert r1["arms"]["A"]["counts"] == {"rescued": 0, "broken": 0, "tie": 10}
    assert r1["header"]["model_digest"] == "fake-digest" and r1["header"]["seed"] == 1337


def test_rerun_into_same_store_replaces_rows():
    store = Store()
    run_dry_fixture(store)
    run_dry_fixture(store)
    assert store.count("runs") == 1 and store.count("results") == 10 * len(DEFAULT_ARMS)


def test_within_noise_label():
    assert delta_label("recall@5", 0.03, -0.05, 0.11, 60) == "+0.03 recall@5. Within noise on 60 questions."
    assert delta_label("recall@5", -0.12, -0.2, -0.04, 60).startswith("-0.12 recall@5. Outside noise")
    assert "Within noise" in delta_label("mrr@10", 0.0, 0.0, 0.0, 10)


def test_fixture_report_has_every_metric_and_ci(tmp_path):
    rep = run_dry_fixture()
    for entry in rep["arms"].values():
        for m in ("recall@5", "recall@20", "mrr@10"):
            assert entry[m]["lo"] <= entry[m]["mean"] <= entry[m]["hi"]
        assert entry["latency_ms"]["p95"] >= entry["latency_ms"]["p50"]


def test_cli_dry_fixture(tmp_path, capsys):
    code = main(["--dry-fixture", "--db", str(tmp_path / "x.sqlite"), "--out", str(tmp_path / "r")])
    assert code == 0 and "fixture" in capsys.readouterr().out


def test_cli_missing_questions_is_clear_error(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    code = main(["--dataset", "scifact", "--data-dir", str(tmp_path / "none"), "--db", str(tmp_path / "x.sqlite")])
    assert code == 1 and "missing" in capsys.readouterr().err
