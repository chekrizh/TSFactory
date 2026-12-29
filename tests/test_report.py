"""tsf report: which recipe is the champion, and when there is none (a plain baseline forecasts better)."""
import json
import subprocess

import pytest
import yaml

from tsfactory import cli


def make_task(t, zero, runs, baselines):
    """A task folder with zero-run results ({family: (model, score)}), branch runs ({family: [scores of accepted
    iterations after the baseline]}) and the simple baselines; no models are run."""
    for d in ("data", "recipes", "autohelix", "kit/stages"):
        (t / d).mkdir(parents=True)
    (t / "data/task.json").write_text(json.dumps({"task_name": "x"}))
    (t / "prep.py").write_text("# written\n")
    for f in ("forecast.py", "metrics.py"):
        (t / "kit" / f).write_text("")
    (t / "kit/zero_models.yaml").write_text((cli.RECIPE / "zero_models.yaml").read_text())
    for fam, (model, score) in zero.items():
        z = t / "zero" / fam
        (z / "recipes").mkdir(parents=True)
        (z / "recipes" / f"{model}.yaml").write_text(yaml.safe_dump({"model": {"class": f"Zero{model}"}}))
        (t / "recipes" / f"{fam}.yaml").write_text(yaml.safe_dump({"model": {"class": f"Branch{fam}"}}))
        (z / "results.json").write_text(json.dumps({"metric": "MASE", "best": model, "simple_baselines": {
            "metric": "MASE", **baselines}, "models": [{"model": model, "score": score}]}))
    for k, (fam, scores) in enumerate(runs.items()):
        d = t / ".autohelix/runs" / f"r{k}-{fam}"
        d.mkdir(parents=True)
        (d / "run.json").write_text(json.dumps({"id": f"r{k}", "config_path": f"autohelix/{fam}/config.yaml",
                                                "created_at": k}))
        hist = [{"iteration": 0, "accepted": True, "metrics": {"valid_score": zero[fam][1]}}]
        hist += [{"iteration": i + 1, "accepted": True, "metrics": {"valid_score": s}} for i, s in enumerate(scores)]
        (d / "history.jsonl").write_text("\n".join(map(json.dumps, hist)) + "\n")
    subprocess.run(["git", "init", "-q", str(t)], check=True)
    return t


def champion(t):
    return json.loads((t / "champion/score.json").read_text()), yaml.safe_load((t / "champion/recipe.yaml").read_text())


def test_branch_worse_than_zero_run_keeps_zero_run(tmp_path):
    # a branch without the metric gate accepted a worse step (1.29 -> 1.295): the zero run's model stays
    t = make_task(tmp_path / "t", {"statistical": ("AutoTheta", 1.29), "trees": ("RF", 1.71)},
                  {"statistical": [1.295]}, {"seasonal_naive": 1.68})
    out = cli.report(t)
    s, r = champion(t)
    assert (s["source"], s["valid_score"], r["model"]["class"]) == ("zero", 1.29, "ZeroAutoTheta")
    assert "idle: no iteration improved on the zero run" in out


def test_branch_better_than_zero_run_is_champion(tmp_path):
    t = make_task(tmp_path / "t", {"statistical": ("AutoTheta", 1.29), "trees": ("RF", 1.71)},
                  {"trees": [1.39, 1.2]}, {"seasonal_naive": 1.68})
    cli.report(t)
    s, r = champion(t)
    assert (s["source"], s["valid_score"], r["model"]["class"]) == ("branch", 1.2, "Branchtrees")
    assert s["beats_best_simple_baseline"] is True


def test_table_shows_the_baseline_row_and_each_result_against_it(tmp_path):
    t = make_task(tmp_path / "t", {"statistical": ("AutoTheta", 1.6), "trees": ("RF", 1.71)},
                  {"trees": [1.39, 1.2]}, {"seasonal_naive": 1.68, "moving_average": 1.5})
    cli.report(t)
    md = (t / "RESULT.md").read_text()
    assert "| simple baseline | moving_average | 1.5 |" in md and "the champion only when none does" in md
    assert "| trees |" in md and "20.0% better" in md  # 1.2 against 1.5
    assert "6.7% WORSE" in md  # statistical 1.6 against 1.5


def test_no_model_beats_the_best_baseline_fails_and_the_baseline_is_the_champion(tmp_path):
    t = make_task(tmp_path / "t", {"statistical": ("AutoTheta", 1.9)}, {}, {"seasonal_naive": 1.68, "mean": 5.4})
    with pytest.raises(cli.Failed, match="seasonal_naive"):
        cli.report(t)
    md = (t / "RESULT.md").read_text()
    assert "NOT ACCEPTED: nothing better was found" in md and "Champion: seasonal_naive simple baseline" in md
    s = json.loads((t / "champion/score.json").read_text())
    assert (s["beats_best_simple_baseline"], s["accepted"], s["source"], s["valid_score"]) == (
        False, False, "simple baseline", 1.68)
    assert s["script"] == "champion/forecast.py" and s["best_result"]["score"] == 1.9
    assert 'NAME = "seasonal_naive"' in (t / "champion/forecast.py").read_text()
    assert (t / "champion/baselines.py").exists()


def add_pool(t, honest, in_sample=0.9):
    """pool/ and recipes/pool.yaml as kit/pool.py writes them (two members)."""
    (t / "pool/members").mkdir(parents=True)
    for n in ("m1", "m2"):
        (t / "pool/members" / f"{n}.yaml").write_text(yaml.safe_dump({"model": {"class": f"Pool{n}"}}))
    (t / "recipes/pool.yaml").write_text(yaml.safe_dump({"blend": [
        {"recipe": "../pool/members/m1.yaml", "weight": 0.7}, {"recipe": "../pool/members/m2.yaml", "weight": 0.3}]}))
    (t / "pool/pool.json").write_text(json.dumps({
        "honest_score": honest, "in_sample_score": in_sample, "members": [{"name": "m1"}, {"name": "m2"}],
        "best_single": {"name": "m1", "score": 1.2}}))


def test_pool_blend_is_champion_on_its_honest_score_and_runs_standalone(tmp_path):
    t = make_task(tmp_path / "t", {"statistical": ("AutoTheta", 1.29)}, {"statistical": [1.2]}, {"seasonal_naive": 1.68})
    add_pool(t, honest=1.1)
    out = cli.report(t)
    s, r = champion(t)
    assert (s["source"], s["valid_score"], s["honest_score"]) == ("pool", 0.9, 1.1)  # reproduce reruns in-sample
    assert [m["recipe"] for m in r["blend"]] == ["members/m1.yaml", "members/m2.yaml"]
    assert yaml.safe_load((t / "champion/members/m2.yaml").read_text())["model"]["class"] == "Poolm2"
    assert "leaving one window out" in out


def test_pool_loses_when_its_honest_score_is_worse(tmp_path):
    # in-sample 0.9 would win; the honest 1.25 does not
    t = make_task(tmp_path / "t", {"statistical": ("AutoTheta", 1.29)}, {"statistical": [1.2]}, {"seasonal_naive": 1.68})
    add_pool(t, honest=1.25)
    cli.report(t)
    s, _ = champion(t)
    assert (s["source"], s["valid_score"]) == ("branch", 1.2)


def test_report_says_each_pretrained_models_context_and_why(tmp_path):
    t = make_task(tmp_path / "t", {"foundation": ("Chronos-2", 0.9)}, {}, {"seasonal_naive": 1.68})
    res = json.loads((t / "zero/foundation/results.json").read_text())
    res["models"][0].update(context=4096, context_why="8192 failed (OutOfMemoryError)")
    (t / "zero/foundation/results.json").write_text(json.dumps(res))
    out = cli.report(t)
    assert "- Chronos-2: context 4096, because 8192 failed (OutOfMemoryError)" in out


def test_train_flag_keeps_the_foundation_context_for_the_task(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "commit", lambda *a, **k: None)
    t = tmp_path / "t"
    t.mkdir()

    class A:
        foundation_context = "long"
    assert cli.settings_from_flags(t, A())["foundation_context"] == "long"
    assert yaml.safe_load((t / "settings.yaml").read_text())["foundation_context"] == "long"
    assert cli.task_settings.load(tmp_path)["foundation_context"] == "auto"  # the default


def test_status_says_how_far_a_stopped_zero_run_got_and_that_it_is_not_done(tmp_path, capsys):
    # trees' zero run was stopped after 2 of its 5 models (kit/zero_run.py progress.json, no results.json)
    t = make_task(tmp_path / "t", {"statistical": ("AutoTheta", 1.29)}, {}, {"seasonal_naive": 1.68})
    (t / "zero/trees").mkdir(parents=True)
    (t / "zero/trees/progress.json").write_text(json.dumps({"done": 2, "of": 5, "models": []}))
    cli.cmd_status(type("A", (), {"dir": str(t)}))
    out = capsys.readouterr().out
    assert "trees: zero run not done (2 of 5 models done); branch" in out
    assert "neural: zero run not done; branch" in out  # never started: as before
    assert "statistical: zero best AutoTheta 1.29" in out
    assert cli.zero_best(t, "trees") is None  # not done: `tsf train` runs it again
