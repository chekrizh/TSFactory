"""zero_run.main: a family's zero run stopped part way (Ctrl-C, a killed `tsf train`) keeps the table of its finished
models, marked "k of n", and is still not done: no results.json (what tsf, pool.py and D-wabi read as done), so
neither a best model, nor pool members, nor a skipped rest on restart. A fake validate.py, no models (dev test, not
copied)."""
import json
import sys

import pool
import pytest
import yaml
import zero_run as zr

MODELS = {"M1": {"model": {"class": "A"}}, "M2": {"model": {"class": "B"}}, "M3": {"model": {"class": "C"}},
          "M4": {"model": {"class": "D"}}}


@pytest.fixture
def task(tmp_path, monkeypatch):
    """A task folder (data/task.json) and a kit (zero_models.yaml with family fam = MODELS, train_config.yaml)."""
    kit = tmp_path / "kit"
    kit.mkdir()
    (kit / "zero_models.yaml").write_text(yaml.safe_dump({"fam": MODELS}))
    (kit / "train_config.yaml").write_text(yaml.safe_dump({"seed": 0, "covariates": {"past": True, "future": True}}))
    (tmp_path / "data").mkdir()
    (tmp_path / "data/task.json").write_text(json.dumps({"horizon": 3, "seasonality": 1, "metric": "MASE"}))
    monkeypatch.setattr(zr, "ROOT", tmp_path)
    monkeypatch.setattr(zr, "HERE", kit)
    monkeypatch.setattr(sys, "argv", ["zero_run.py", "fam"])
    return tmp_path


def fake_run(t, scores, fail=(), stop_after=None):
    """zero_run.run: validate.py's files for the model in the recipe's name (score from scores), 'failed' for the
    names in fail, KeyboardInterrupt (the run stopped) once stop_after runs have finished."""
    calls = []

    def run(recipe, log, env=None, pool=None, args=()):
        if stop_after is not None and len(calls) >= stop_after:
            raise KeyboardInterrupt
        name = recipe.stem
        calls.append(name)
        if name in fail:
            return "failed: RuntimeError: boom", 0.0
        s = scores[name.split("-")[0]] + (0.5 if name.endswith("-off") else 0)
        (t / "output").mkdir(exist_ok=True)
        (t / "output/valid_results.json").write_text(json.dumps({
            "valid_score": s, "spread_over_windows": 0.1, "windows": 2, "window_plan": {"cuts": ["2024-01-01"]},
            "metric": "MASE", "simple_baselines": {"seasonal_naive": 2.0}, "fallback_share": 0.0}))
        (pool or (t / recipe).parent.parent / "runs" / f"{name}.pool.csv").write_text(f"{name}\n")
        return "ok", 0.0
    return run, calls


SCORES = {"M1": 1.3, "M2": 1.1, "M3": 1.2, "M4": 1.4}


def interrupted(task, monkeypatch, k, **kw):
    run, _ = fake_run(task, SCORES, stop_after=k, **kw)
    monkeypatch.setattr(zr, "run", run)
    with pytest.raises(KeyboardInterrupt):
        zr.main()
    return task / "zero" / "fam"


@pytest.mark.parametrize("k", [0, 1, 2, 3])  # stopped after 0, 1, k and n-1 of n = 4 models
def test_a_stopped_family_keeps_its_finished_models_and_is_not_done(task, monkeypatch, k):
    out = interrupted(task, monkeypatch, k)
    assert not (out / "results.json").exists()  # not done: no best, no pool members, no D-wabi; it runs again
    assert not (task / "recipes" / "fam.yaml").exists()  # no branch start
    if k == 0:
        assert not (out / "progress.json").exists()
        return
    p = json.loads((out / "progress.json").read_text())
    assert (p["done"], p["of"]) == (k, 4)
    assert [r["model"] for r in p["models"]] == list(MODELS)[:k]
    md = (out / "RESULTS.md").read_text()
    assert f"In progress: {k} of 4 models done" in md
    assert "| M1 | A | 1.3 |" in md
    assert "best of them" not in md  # no best model picked


def test_a_stopped_family_gives_the_pool_and_dwabi_no_members(task, monkeypatch):
    interrupted(task, monkeypatch, 2)
    assert not [c for c in pool.candidates(task) if c[0].startswith("zero-")]  # D-wabi takes its members from here


def test_a_restart_wipes_the_partial_family_and_runs_every_model(task, monkeypatch):
    out = interrupted(task, monkeypatch, 2)
    (out / "runs" / "stale.pool.csv").write_text("x\n")
    run, calls = fake_run(task, SCORES)
    monkeypatch.setattr(zr, "run", run)
    zr.main()
    assert calls == list(MODELS)  # every model again, none skipped
    assert not (out / "runs" / "stale.pool.csv").exists()
    assert not (out / "progress.json").exists()  # done: results.json is the record
    res = json.loads((out / "results.json").read_text())
    assert res["best"] == "M2" and len(res["models"]) == 4


def test_a_full_run_writes_what_it_wrote_before(task, monkeypatch):
    run, _ = fake_run(task, SCORES)
    monkeypatch.setattr(zr, "run", run)
    zr.main()
    out = task / "zero" / "fam"
    assert sorted(p.name for p in out.iterdir()) == ["RESULTS.md", "logs", "recipes", "results.json", "runs"]
    res = json.loads((out / "results.json").read_text())
    assert "done" not in res and "of" not in res
    md = (out / "RESULTS.md").read_text()
    assert "In progress" not in md and "Your recipe file starts as the best of them: M2." in md


def test_failed_and_skipped_models_count_as_done_and_the_family_finishes(task, monkeypatch):
    (task / "settings.yaml").write_text("exclude: [M3]\n")
    run, calls = fake_run(task, SCORES, fail=("M1",))
    monkeypatch.setattr(zr, "run", run)
    zr.main()
    res = json.loads((task / "zero/fam/results.json").read_text())
    assert res["best"] == "M2" and calls == ["M1", "M2", "M4"]
    assert not (task / "zero/fam/progress.json").exists()


def test_a_stop_after_a_failed_model_counts_it_as_done(task, monkeypatch):
    out = interrupted(task, monkeypatch, 2, fail=("M1",))
    p = json.loads((out / "progress.json").read_text())
    assert p["done"] == 2 and p["models"][0]["status"].startswith("failed")


def test_every_model_failed_is_done_and_unscored_as_before(task, monkeypatch):
    run, _ = fake_run(task, SCORES, fail=tuple(MODELS))
    monkeypatch.setattr(zr, "run", run)
    zr.main()
    res = json.loads((task / "zero/fam/results.json").read_text())
    assert res["best"] is None and res["start"] == "M1"  # tsf runs it again (zero_best None), as before
    assert not (task / "zero/fam/progress.json").exists()


def test_a_stop_in_the_best_models_runs_without_covariates_is_not_done(task, monkeypatch):
    meta = json.loads((task / "data/task.json").read_text())
    (task / "data/task.json").write_text(json.dumps({**meta, "past_dynamic_columns": ["x"]}))
    out = interrupted(task, monkeypatch, 4)  # all 4 models, then the best one without covariates is stopped
    p = json.loads((out / "progress.json").read_text())
    assert (p["done"], p["of"]) == (4, 4)
    assert not (out / "results.json").exists()
    assert "In progress: 4 of 4 models done" in (out / "RESULTS.md").read_text()
    run, _ = fake_run(task, SCORES)
    monkeypatch.setattr(zr, "run", run)
    zr.main()
    res = json.loads((out / "results.json").read_text())
    assert res["covariates_off"] == {"model": "M2", "score": 1.6, "status": "ok"}
    assert not (out / "progress.json").exists()
