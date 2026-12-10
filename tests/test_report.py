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


def test_no_model_beats_the_best_baseline_fails(tmp_path):
    t = make_task(tmp_path / "t", {"statistical": ("AutoTheta", 1.9)}, {}, {"seasonal_naive": 1.68, "mean": 5.4})
    with pytest.raises(cli.Failed, match="seasonal_naive"):
        cli.report(t)
    assert "NOT ACCEPTED" in (t / "RESULT.md").read_text()
    assert champion(t)[0]["beats_best_simple_baseline"] is False
