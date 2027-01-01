"""The custom baseline (tsf custom-baseline): put into a task from a folder or an earlier task's champion, scored by the
zero run before the families, its branch custom-baseline-branch started from a copy, and in the report a bar every
result must beat and the champion when none does (AutoHelix, validate.py and the zero run mocked)."""
import argparse
import json
import subprocess

import pytest
import yaml
from test_free import family_config
from test_report import make_task

from tsfactory import cli

GIT = ["git", "-c", "user.name=t", "-c", "user.email=t@t"]


def task(tmp_path, zero=None, runs=None, bases=None):
    t = make_task(tmp_path / "t", zero or {"statistical": ("AutoTheta", 1.29)}, runs or {},
                  bases or {"seasonal_naive": 1.68})
    (t / "kit/zero_run.py").write_text("# --custom\n")
    subprocess.run([*GIT, "-C", str(t), "add", "-A"], check=True)
    subprocess.run([*GIT, "-C", str(t), "commit", "-qm", "task"], check=True)
    return t


def scored(t, score, reproduction=None):
    """zero/custom_baseline/ as kit/zero_run.py --custom writes it, and custom_baseline/."""
    (t / "custom_baseline").mkdir(exist_ok=True)
    (t / "custom_baseline/forecast.py").write_text("# the person's own\n")
    z = t / "zero/custom_baseline"
    z.mkdir(parents=True, exist_ok=True)
    (z / "results.json").write_text(json.dumps({"best": "custom_baseline", "reproduction": reproduction, "models": [
        {"model": "custom_baseline", "score": score}]}))


def add(t, src, monkeypatch, fail=False, **kw):
    seen = {}

    def sh(*cmd, env=None, **_):
        if "validate.py" in " ".join(map(str, cmd)):
            seen.update(env)
            if fail:
                raise cli.Failed("exit 1")
        else:
            subprocess.run(list(map(str, cmd)), check=True)

    monkeypatch.setattr(cli, "sh", sh)
    monkeypatch.setattr(cli, "ensure_env", lambda: t)
    cli.cmd_custom_baseline(argparse.Namespace(dir=str(t), src=str(src), note=kw.get("note"),
                                               replace=kw.get("replace", False)))
    return seen


def test_a_folder_becomes_the_custom_baseline_after_one_window(tmp_path, monkeypatch):
    t = task(tmp_path)
    src = tmp_path / "mine"
    src.mkdir()
    (src / "forecast.py").write_text("# mine\n")
    seen = add(t, src, monkeypatch, note="our SARIMA")
    assert seen["FORECAST"] == ".tsf/custom_baseline.new/forecast.py"
    assert (t / "custom_baseline/forecast.py").read_text() == "# mine\n"
    assert "our SARIMA" in (t / "custom_baseline/SOURCE.md").read_text()
    assert not subprocess.run(["git", "-C", str(t), "status", "--porcelain", "--", ".", ":!.tsf"], capture_output=True,
                              text=True, check=True).stdout.strip()  # committed
    with pytest.raises(cli.Failed, match="--replace"):
        add(t, src, monkeypatch)
    (src / "forecast.py").write_text("# mine, v2\n")
    (t / "zero/custom_baseline").mkdir(parents=True)
    (t / "custom_baseline_branch").mkdir()
    add(t, src, monkeypatch, replace=True)
    assert (t / "custom_baseline/forecast.py").read_text() == "# mine, v2\n"
    assert not (t / "zero/custom_baseline").exists() and not (t / "custom_baseline_branch").exists()


def test_a_folder_that_fails_or_has_no_forecast_is_refused_and_nothing_kept(tmp_path, monkeypatch):
    t = task(tmp_path)
    src = tmp_path / "mine"
    src.mkdir()
    with pytest.raises(cli.Failed, match="neither a folder with forecast.py"):
        add(t, src, monkeypatch)
    (src / "forecast.py").write_text("raise SystemExit(1)\n")
    with pytest.raises(cli.Failed, match="nothing kept"):
        add(t, src, monkeypatch, fail=True)
    assert not (t / "custom_baseline").exists() and not (t / ".tsf/custom_baseline.new").exists()


def test_an_earlier_tasks_champion_is_wrapped_with_its_own_kit(tmp_path, monkeypatch):
    old = make_task(tmp_path / "old", {"trees": ("RF", 1.1)}, {}, {"seasonal_naive": 1.68})
    (old / "zero/trees/results.json").write_text(json.dumps({"window_plan": {"cuts": ["2024-01-01"]}}))
    (old / "champion").mkdir()
    (old / "champion/recipe.yaml").write_text("model: {class: Old}\n")
    (old / "champion/score.json").write_text(json.dumps({"family": "trees", "metric": "MASE", "valid_score": 1.1,
                                                         "from": "zero run, model RF"}))
    t = task(tmp_path)
    add(t, old, monkeypatch)
    cb = t / "custom_baseline"
    assert (cb / "champion/recipe.yaml").exists() and (cb / "kit/zero_models.yaml").exists()
    assert (cb / "forecast.py").read_text() == (cli.RECIPE / "custom_forecast.py").read_text()
    assert json.loads((cb / "source.json").read_text()) == {"score": 1.1, "metric": "MASE", "cuts": ["2024-01-01"],
                                                             "champion": "zero run, model RF"}


def test_the_custom_baseline_is_scored_first_and_its_branch_starts_from_a_copy(tmp_path, monkeypatch):
    t = task(tmp_path)
    family_config(t)
    (t / "custom_baseline").mkdir()
    (t / "custom_baseline/forecast.py").write_text("# the person's own\n")
    calls = []

    def sh(*cmd, **kw):
        if "--custom" in cmd:
            calls.append("zero custom")
            scored(t, 1.4)
            return None
        return subprocess.run(list(map(str, cmd)), check=True, **kw)

    monkeypatch.setattr(cli, "sh", sh)
    monkeypatch.setattr(cli, "autohelix_run", lambda _t, _e, config, _a, **_: calls.append(config) or 0)
    a = argparse.Namespace(family=None, iterations=None, time=None, cost=None, parallel=False, no_free=True,
                           no_ensemble=True)
    cli.train(t, tmp_path, a)
    assert calls == ["zero custom", "custom-baseline-branch", "statistical"]
    assert (t / "custom_baseline_branch/forecast.py").read_text() == "# the person's own\n"
    cfg = yaml.safe_load((t / "autohelix/custom-baseline-branch/config.yaml").read_text())
    assert cfg["scope"]["editable"] == ["custom_baseline_branch/"] and "copy of the custom baseline" in cfg["goal"]
    calls.clear()  # scored once; --no-custom and --family: no branch
    for flags in ({"no_custom": True}, {"family": ["statistical"]}):
        cli.train(t, tmp_path, argparse.Namespace(**{**vars(a), **flags}))
        assert "custom-baseline-branch" not in calls and "zero custom" not in calls


def test_a_result_must_beat_the_custom_baseline_too(tmp_path):
    t = task(tmp_path, runs={"statistical": [1.2]})
    scored(t, 1.3, "same score as in the earlier task (1.3)")
    out = cli.report(t)  # 1.2 beats the custom baseline 1.3 and seasonal naive 1.68
    s = json.loads((t / "champion/score.json").read_text())
    assert (s["source"], s["valid_score"], s["accepted"], s["custom_baseline"]) == ("branch", 1.2, True, 1.3)
    assert "Ladder (MASE): best simple baseline seasonal_naive 1.68 -> custom baseline 1.3 (22.6% better)" in out
    assert "best result 1.2 (7.7% better than the custom baseline)" in out and "same score as in the earlier" in out
    assert "| custom baseline | custom_baseline/ | 1.3 |" in out


def test_when_nothing_beats_the_custom_baseline_it_is_the_champion(tmp_path):
    t = task(tmp_path, runs={"statistical": [1.2]})
    scored(t, 1.1)
    with pytest.raises(cli.Failed, match="custom baseline"):
        cli.report(t)
    s = json.loads((t / "champion/score.json").read_text())
    assert (s["source"], s["valid_score"], s["accepted"], s["script"]) == ("custom", 1.1, False,
                                                                          "champion/forecast.py")
    assert s["best_result"]["score"] == 1.2 and s["beats_best_simple_baseline"] is True
    assert (t / "champion/forecast.py").read_text() == "# the person's own\n"
    md = (t / "RESULT.md").read_text()
    assert "NOT ACCEPTED: nothing better was found. No result beats the custom baseline" in md
    assert "Champion: the custom baseline" in md


def test_a_custom_baseline_worse_than_a_simple_one_leaves_the_simple_one_as_the_bar(tmp_path):
    t = task(tmp_path, zero={"statistical": ("AutoTheta", 1.9)})
    scored(t, 1.8)
    with pytest.raises(cli.Failed, match="seasonal_naive"):
        cli.report(t)
    s = json.loads((t / "champion/score.json").read_text())
    assert (s["source"], s["family"], s["valid_score"]) == ("simple baseline", "seasonal_naive", 1.68)
