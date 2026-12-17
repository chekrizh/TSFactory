"""Long commands run in the background: a caller's time limit (an agent's shell tool kills a command after 10 minutes)
cannot stop them, and `tsf status` tells running, finished and killed apart."""
import json
import os
import subprocess
import sys
import time

import pytest

from tsfactory import cli
from test_report import make_task


def tsf(*args, env):
    return subprocess.run([sys.executable, "-m", "tsfactory.cli", *args], capture_output=True, text=True, env=env)


@pytest.fixture
def env(tmp_path, monkeypatch):
    """A shared environment that counts as built, so no test builds the real one."""
    monkeypatch.setenv("TSF_HOME", str(tmp_path / "home"))
    e = cli.env_dir()
    (e / "bin").mkdir(parents=True)
    (e / ".ready").write_text("test\n")
    return {**os.environ, "TSF_HOME": str(tmp_path / "home")}


def test_train_returns_at_once_and_status_shows_how_it_ended(tmp_path, env):
    t = make_task(tmp_path / "t", {"statistical": ("AutoTheta", 1.29)}, {}, {"seasonal_naive": 1.68})
    r = tsf("train", str(t), "--family", "trees", env=env)  # trees has no zero run: it starts and fails (no zero_run.py)
    assert r.returncode == 0 and "runs in the background" in r.stdout
    for _ in range(100):
        if "exit" in json.loads((t / ".tsf/train.json").read_text()):
            break
        time.sleep(0.1)
    out = tsf("status", str(t), env=env).stdout
    assert "train: finished" in out and "FAILED (exit 1)" in out
    assert "zero_run.py" in (t / ".tsf/train.log").read_text()  # the failure is in the log, for the agent to read


def test_second_start_while_running_is_refused(tmp_path, env):
    t = make_task(tmp_path / "t", {"statistical": ("AutoTheta", 1.29)}, {}, {"seasonal_naive": 1.68})
    (t / ".tsf").mkdir()
    (t / ".tsf/train.json").write_text(json.dumps({"pid": os.getpid(), "started": "now", "log": "x"}))
    r = tsf("train", str(t), env=env)
    assert r.returncode != 0 and "already running" in r.stderr


def test_killed_run_shows_as_stopped(tmp_path, env):
    t = make_task(tmp_path / "t", {"statistical": ("AutoTheta", 1.29)}, {}, {"seasonal_naive": 1.68})
    p = subprocess.Popen(["true"])
    p.wait()  # a pid that is gone, and no exit recorded: killed, or the machine restarted
    (t / ".tsf").mkdir()
    (t / ".tsf/train.json").write_text(json.dumps({"pid": p.pid, "started": "then", "log": str(t / "x.log")}))
    assert "train: STOPPED before it finished" in tsf("status", str(t), env=env).stdout


def test_zero_only_stops_before_the_branches(tmp_path, env):
    # the zero run is done (results.json), so --zero-only must end without starting any AutoHelix run
    t = make_task(tmp_path / "t", {"statistical": ("AutoTheta", 1.29)}, {}, {"seasonal_naive": 1.68})
    r = tsf("train", str(t), "--family", "statistical", "--zero-only", "--foreground", env=env)
    assert r.returncode == 0 and "zero run done" in r.stdout, r.stderr


def test_failed_init_leaves_no_folder(tmp_path, env):
    r = tsf("init", str(tmp_path / "t"), str(tmp_path / "missing.csv"), "-m", "x", env=env)
    assert r.returncode != 0 and "not found" in r.stderr
    assert not (tmp_path / "t").exists()  # so the next `tsf init` of the same name works


def test_zero_run_without_a_scored_model_is_not_done(tmp_path):
    t = make_task(tmp_path / "t", {"statistical": ("AutoTheta", 1.29)}, {}, {"seasonal_naive": 1.68})
    assert cli.zero_best(t, "statistical") == "AutoTheta"
    res = json.loads((t / "zero/statistical/results.json").read_text())
    (t / "zero/statistical/results.json").write_text(json.dumps({**res, "best": None}))
    assert cli.zero_best(t, "statistical") is None  # `tsf train` runs it again
    assert cli.zero_best(t, "neural") is None


def test_flags_are_kept_in_settings_and_a_ruled_out_family_is_skipped(tmp_path, env):
    t = make_task(tmp_path / "t", {"statistical": ("AutoTheta", 1.29)}, {}, {"seasonal_naive": 1.68})
    r = tsf("train", str(t), "--family", "neural", "--exclude", "XGBoost,CatBoost", "--cores", "2",
            "--target-score", "0.5", "--foreground", env=env)
    assert "neural: every model of this family is ruled out" in r.stdout, r.stdout + r.stderr
    assert "Not run, slow" in r.stdout
    s = cli.yaml.safe_load((t / "settings.yaml").read_text())
    assert s["exclude"] == ["CatBoost", "XGBoost"] and s["cores"] == 2 and s["target_score"] == 0.5
    assert not s["allow_slow"]


def test_zero_only_fails_when_a_family_scored_nothing(tmp_path, monkeypatch, capsys):
    import argparse, pytest
    monkeypatch.setattr(cli, "task", lambda d: tmp_path)
    monkeypatch.setattr(cli, "ensure_env", lambda: None)
    monkeypatch.setattr(cli, "train", lambda t, env, a: ["statistical"])
    with pytest.raises(SystemExit) as e:
        cli.cmd_train(argparse.Namespace(dir="t", zero_only=True))
    assert e.value.code == 1 and "failed: statistical" in capsys.readouterr().out


CHILD = """
import os, subprocess, sys, time
from pathlib import Path
# a zero run's model training: validate.py -> forecast.py, and a forecast started in a session of its own (as the
# agents' score server starts them); each records its pid, then trains for a long time
kids = [subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"]),
        subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"], start_new_session=True)]
Path(".tsf/kids").write_text(" ".join(str(p) for p in [os.getpid(), *(k.pid for k in kids)]))
time.sleep(600)
"""


def test_stopping_a_run_stops_what_it_started(tmp_path, env):
    """`kill <pid>` of a background `tsf train` (the pid `tsf status` shows) stops its zero run's model training too,
    not only the tsf process; `tsf status` then says the run was stopped."""
    t = make_task(tmp_path / "t", {"statistical": ("AutoTheta", 1.29)}, {}, {"seasonal_naive": 1.68})
    (t / "kit/zero_run.py").write_text(CHILD)
    (cli.env_dir() / "bin/python").symlink_to(sys.executable)  # `python` of the shared environment runs the zero run
    r = tsf("train", str(t), "--family", "trees", "--zero-only", env=env)
    assert r.returncode == 0, r.stderr
    for _ in range(200):
        if (t / ".tsf/kids").exists() and (t / ".tsf/kids").read_text():
            break
        time.sleep(0.1)
    kids = [int(x) for x in (t / ".tsf/kids").read_text().split()]
    run = json.loads((t / ".tsf/train.json").read_text())["pid"]
    os.kill(run, 15)
    left = kids
    for _ in range(100):
        left = [p for p in kids if cli.alive(p) and not zombie(p)]
        if not left and not cli.alive(run):
            break
        time.sleep(0.1)
    for p in left:
        os.kill(p, 9)  # the test's own cleanup
    assert not left, f"still running after the run was stopped: {left}"
    assert "train: STOPPED before it finished" in tsf("status", str(t), env=env).stdout


def zombie(pid):
    """Gone but not yet reaped by its parent: counts as stopped."""
    out = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
    return out.startswith("Z")
