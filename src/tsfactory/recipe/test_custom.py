"""The custom baseline in the kit (dev test, not copied to tasks): zero_run.py --custom scores custom_baseline/ as
validate.py scores the recipe inside it, says whether an earlier task's champion reproduces, and pool.py takes it as a
script member; baseline_forecast.py (champion/ when no result beats the best simple baseline) scores what validate.py
reports for that baseline."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pool
from test_free import RECIPE, score
from test_validate_windows import first_days

HERE = Path(__file__).parent


def results(d):
    return json.loads((d / "output/valid_results.json").read_text())


def test_an_earlier_champion_as_custom_baseline_is_scored_reproduced_and_pooled(tmp_path):
    first_days(tmp_path, n_ids=2, cuts=2, recipe=RECIPE)
    want = results(tmp_path)
    (tmp_path / "kit").symlink_to(HERE)
    cb = tmp_path / "custom_baseline"
    (cb / "champion").mkdir(parents=True)
    for f in ("forecast.py", "metrics.py", "settings.py", "stages", "foundation_models.py"):  # a recipe champion, as tsf report writes it
        (shutil.copytree if (HERE / f).is_dir() else shutil.copy)(HERE / f, cb / "champion" / f)
    (cb / "champion/recipe.yaml").write_text(RECIPE)
    shutil.copy(HERE / "custom_forecast.py", cb / "forecast.py")
    (cb / "source.json").write_text(json.dumps({"score": want["valid_score"], "metric": want["metric"],
                                                "cuts": want["window_plan"]["cuts"]}))
    r = subprocess.run([sys.executable, str(HERE / "zero_run.py"), "--custom"], cwd=tmp_path, capture_output=True,
                       text=True, env=os.environ, check=False)
    assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-1500:]
    res = json.loads((tmp_path / "zero/custom_baseline/results.json").read_text())
    assert res["best"] == "custom_baseline" and res["models"][0]["score"] == want["valid_score"]
    assert res["reproduction"].startswith("same score"), res["reproduction"]
    assert "Reproduction of the earlier task's champion: same score" in (
        tmp_path / "zero/custom_baseline/RESULTS.md").read_text()
    for cmd in (["init", "-q"], ["add", "-A"], ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "x"]):
        subprocess.run(["git", "-C", str(tmp_path), *cmd], check=True)
    assert ("zero-custom_baseline", ("custom_baseline", "HEAD")) in [c[:2] for c in pool.candidates(tmp_path)]


def test_the_baseline_champion_scores_what_validate_reports_for_its_baseline(tmp_path):
    first_days(tmp_path, n_ids=2, cuts=2)
    bases = results(tmp_path)["simple_baselines"]
    (tmp_path / "champion").mkdir()
    shutil.copy(HERE / "baselines.py", tmp_path / "champion")
    for name in ("seasonal_naive", "drift"):
        (tmp_path / "champion/forecast.py").write_text(
            (HERE / "baseline_forecast.py").read_text().replace('NAME = "seasonal_naive"', f'NAME = "{name}"'))
        assert abs(score(tmp_path, FORECAST="champion/forecast.py") - bases[name]) <= 1e-6, name
