"""A family's branch starts as soon as its own zero run is done, not after every family's; free-par after all of them;
each run's accepted code is merged into the task's branch; one `tsf train` at a time per task."""
import fcntl
import subprocess
import threading
import time
from argparse import Namespace

import pytest

from tsfactory import cli


def args(**kw):
    return Namespace(**{"family": None, "no_free": False, "parallel": False, **kw})


def fake(monkeypatch, slow: str):
    """zero_run and autohelix_run that only log what happened when; `slow`'s zero run takes 1 s."""
    log, lock = [], threading.Lock()

    def note(x):
        with lock:
            log.append(x)

    def zero_run(t, env, f, lk=None):
        note(f"zero {f} start")
        time.sleep(1.0 if f == slow else 0.05)
        note(f"zero {f} end")
        return True

    def autohelix_run(t, env, f, a, **kw):
        assert kw["land_manual"]  # zero runs commit meanwhile: an automatic landing could not fast-forward
        note(f"branch {f} start")
        time.sleep(0.2)
        note(f"branch {f} end")
        return 0

    monkeypatch.setattr(cli, "zero_run", zero_run)
    monkeypatch.setattr(cli, "autohelix_run", autohelix_run)
    monkeypatch.setattr(cli, "free_start", lambda *x: True)
    return log


@pytest.mark.parametrize("parallel", [False, True])
def test_a_branch_starts_before_a_slow_zero_run_ends(tmp_path, monkeypatch, parallel):
    log = fake(monkeypatch, slow="neural")
    (tmp_path / ".tsf").mkdir()
    todo, failed = cli.branches(tmp_path, tmp_path, args(parallel=parallel), ["foundation", "neural", "trees"], "MASE")
    at = {x: i for i, x in enumerate(log)}
    assert at["branch foundation start"] < at["zero neural end"]  # did not wait for the slow family
    assert at["zero foundation end"] < at["branch foundation start"]  # but for its own zero run
    assert at["branch free-par start"] > at["zero trees end"]  # free-par: after every zero run
    assert sorted(todo) == ["foundation", "free-par", "neural", "trees"] and failed == []
    if not parallel:  # one branch at a time
        starts = [x for x in log if x.startswith("branch")]
        assert all(starts[i].split()[1] == starts[i + 1].split()[1] for i in range(0, len(starts), 2))


def test_an_unscored_family_gets_no_branch_and_counts_as_failed(tmp_path, monkeypatch):
    log = fake(monkeypatch, slow="")
    monkeypatch.setattr(cli, "zero_run", lambda t, env, f, lk=None: f != "trees")
    (tmp_path / ".tsf").mkdir()
    todo, failed = cli.branches(tmp_path, tmp_path, args(), ["foundation", "trees"], "MASE")
    assert todo == ["foundation", "free-par"] and failed == ["trees"]
    assert "branch trees start" not in log


def git(t, *a):
    return subprocess.run(["git", "-C", str(t), *a], capture_output=True, text=True, check=True).stdout.strip()


def test_a_run_is_merged_beside_commits_made_while_it_ran(tmp_path):
    t = tmp_path / "t"
    (t / "recipes").mkdir(parents=True)
    git(tmp_path, "init", "-q", "t")
    for k, v in (("user.email", "t@t"), ("user.name", "t")):
        git(t, "config", k, v)
    (t / "recipes/trees.yaml").write_text("zero\n")
    git(t, "add", "-A")
    git(t, "commit", "-qm", "zero run: trees")
    base = git(t, "rev-parse", "HEAD")
    git(t, "checkout", "-q", "-b", "side")  # what the run accepted, from where it started
    (t / "recipes/trees.yaml").write_text("tuned\n")
    git(t, "commit", "-qam", "accepted step")
    git(t, "update-ref", "refs/autohelix/r1-trees", "HEAD")
    git(t, "checkout", "-q", "-")
    (t / "recipes/neural.yaml").write_text("zero\n")  # a zero run committed while the branch ran
    git(t, "add", "-A")
    git(t, "commit", "-qm", "zero run: neural")
    assert cli.merge_run(t, "trees", t / ".autohelix/runs/r1-trees") == 0
    assert (t / "recipes/trees.yaml").read_text() == "tuned\n" and (t / "recipes/neural.yaml").exists()
    assert git(t, "merge-base", "--is-ancestor", base, "HEAD") == ""
    assert cli.merge_run(t, "trees", None) == 0  # no run: nothing to merge


def test_a_second_train_in_the_same_task_is_refused(tmp_path):
    (tmp_path / ".tsf").mkdir()
    with open(tmp_path / ".tsf/train.lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(cli.Failed, match="already running"):
            cli.train(tmp_path, tmp_path, args())


def test_plan_of_reads_the_windows_a_score_was_computed_on(tmp_path):
    from tsfactory.cli import plan_of
    r = tmp_path / "valid_results.json"
    r.write_text('{"window_plan": {"cuts": ["2024-01-01 00:00:00"], "weights": null}}')
    assert plan_of(r) == (("2024-01-01 00:00:00",), ())
    r.write_text('{"valid_score": 1.0}')  # a result from before the window plan: unknown, never a mismatch
    assert plan_of(r) is None and plan_of(tmp_path / "missing.json") is None


@pytest.mark.parametrize("parallel", [False, True])
def test_after_zero_only_no_commit_lands_while_a_run_starts(tmp_path, monkeypatch, parallel):
    """Issue #13: every zero run already done (`tsf train --zero-only` before), so the free branches' folders and
    configs are committed at once. AutoHelix refuses a run whose checkout moved between the run's start and its
    baseline: every such commit has to land before the first run starts."""
    t = tmp_path / "t"
    git(tmp_path, "init", "-q", "t")
    for k, v in (("user.email", "t@t"), ("user.name", "t")):
        git(t, "config", k, v)
    (t / ".tsf").mkdir()
    (t / "f").write_text("0\n")
    git(t, "add", "-A")
    git(t, "commit", "-qm", "task")

    def free_start(t_, branch, metric):
        (t / f"{branch}.yaml").write_text("config\n")
        cli.commit(t, f"Free branch {branch}: its folder and config", f"{branch}.yaml")
        return True

    def autohelix_run(t_, env, f, a, **kw):  # AutoHelix: the tip at the run's start must still be HEAD at its baseline
        with kw["lock"]:
            tip = git(t, "rev-parse", "HEAD")
        time.sleep(0.3)
        return int(git(t, "rev-parse", "HEAD") != tip)

    monkeypatch.setattr(cli, "custom_zero_run", lambda *x: True)
    monkeypatch.setattr(cli, "zero_best", lambda t_, f: "done")
    monkeypatch.setattr(cli, "zero_run", lambda t_, env, f, lk=None: time.sleep(0.05) or True)  # reads its results
    monkeypatch.setattr(cli, "free_start", free_start)
    monkeypatch.setattr(cli, "autohelix_run", autohelix_run)
    todo, failed = cli.branches(t, t, args(parallel=parallel), ["foundation", "trees"], "MASE")
    assert todo == [cli.CUSTOM_BRANCH, "foundation", "trees", "free-par"] and failed == []
