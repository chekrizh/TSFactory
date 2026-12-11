"""The task folder's layout (the tool's files in kit/) and the plain errors before a step that cannot work."""
import json

from tsfactory import cli
from test_background import env, tsf  # noqa: F401 (env is a fixture)
from test_report import make_task


def test_init_puts_the_kit_in_a_subfolder(tmp_path, env):
    raw = tmp_path / "sales.csv"
    raw.write_text("date,y\n2020-01-01,1\n")
    t = tmp_path / "t"
    assert tsf("init", str(t), str(raw), "-m", "forecast y", env=env).returncode == 0
    top = {p.name for p in t.iterdir()} - {".git", ".gitignore"}
    assert top == {"raw", "REQUEST.md", "PREP.md", "README.md", "prep.py", "settings.yaml", "autohelix", "kit"}
    assert {p.name for p in (t / "kit").iterdir()} == set(cli.RECIPE_FILES) | set(cli.PREP_FILES)
    cfg = (t / "autohelix/statistical/config.yaml").read_text()
    assert "pytest kit/test_train.py" in cfg and "bash kit/run_pipeline.sh" in cfg
    assert "bash kit/check_prep.sh" in (t / "autohelix/prep/config.yaml").read_text()


def test_train_of_an_unprepared_task_is_refused_at_once(tmp_path, env):
    raw = tmp_path / "sales.csv"
    raw.write_text("date,y\n2020-01-01,1\n")
    t = tmp_path / "t"
    tsf("init", str(t), str(raw), "-m", "forecast y", env=env)
    r = tsf("train", str(t), env=env)
    assert r.returncode != 0 and "run `tsf prep" in r.stderr
    assert not (t / ".tsf").exists()  # nothing went to the background


def test_reproduce_and_forecast_without_a_champion_say_what_to_run(tmp_path, env):
    t = make_task(tmp_path / "t", {"statistical": ("AutoTheta", 1.29)}, {}, {"seasonal_naive": 1.68})
    for cmd in (("reproduce", str(t)), ("forecast", str(t), str(tmp_path), str(tmp_path / "o.csv"))):
        r = tsf(*cmd, env=env)
        assert r.returncode != 0 and "no champion yet: run `tsf report" in r.stderr and "Traceback" not in r.stderr


def test_forecast_names_a_missing_raw_file(tmp_path, env):
    t = make_task(tmp_path / "t", {"statistical": ("AutoTheta", 1.29)}, {}, {"seasonal_naive": 1.68})
    (t / "raw").mkdir()
    (t / "raw/sales.csv").write_text("x\n")
    (t / "champion").mkdir()
    (t / "champion/score.json").write_text(json.dumps({"metric": "MASE", "valid_score": 1.0}))
    new = tmp_path / "new"
    new.mkdir()
    (new / "data.csv").write_text("x\n")
    r = tsf("forecast", str(t), str(new), str(tmp_path / "o.csv"), env=env)
    assert r.returncode != 0 and "lacks sales.csv" in r.stderr and "same names" in r.stderr


def test_check_prep_without_scratch_writes_inside_the_task(tmp_path):
    # the prep agent's sandbox blocks mktemp: without AUTOHELIX_SCRATCH the fresh output goes to .check_prep/task
    import os
    import subprocess
    (tmp_path / "kit").mkdir()
    (tmp_path / "kit/check_prep.sh").write_text((cli.PREP / "check_prep.sh").read_text())
    (tmp_path / "kit/check_passport.py").write_text("import sys, pathlib; assert pathlib.Path(sys.argv[1], 'ok').exists()\n")
    (tmp_path / "prep.py").write_text("import sys, pathlib; p = pathlib.Path(sys.argv[1]); p.mkdir(); (p / 'ok').touch()\n")
    (tmp_path / ".check_prep/task").mkdir(parents=True)  # a stale one from the last check: cleaned first
    env = {k: v for k, v in os.environ.items() if k != "AUTOHELIX_SCRATCH"}
    r = subprocess.run(["bash", "kit/check_prep.sh"], cwd=tmp_path, env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert (tmp_path / ".check_prep/task/ok").exists()
    assert ".check_prep/" in (cli.RECIPE / "gitignore.txt").read_text()
