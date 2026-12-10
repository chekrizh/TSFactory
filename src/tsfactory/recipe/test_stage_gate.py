"""stage_gate.py on a fake run: the next untried stage must be touched; tried counts rejected tries (dev test)."""
import json
import os
import subprocess
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).parent


def git(d, *a):
    return subprocess.run(["git", "-C", str(d), "-c", "user.name=t", "-c", "user.email=t@t", *a], check=True,
                          capture_output=True, text=True).stdout.strip()


def commit(d, recipe):
    (d / "r.yaml").write_text(yaml.safe_dump(recipe))
    git(d, "add", "-A")
    git(d, "commit", "-qm", "x", "--allow-empty")
    return git(d, "rev-parse", "HEAD"), git(d, "rev-parse", "HEAD^{tree}")


def gate(d, run, base, candidate):
    (d / "r.yaml").write_text(yaml.safe_dump(candidate))
    env = {**os.environ, "AUTOHELIX_RUN_DIR": str(run), "AUTOHELIX_BASE": base, "AUTOHELIX_ITERATION": "3",
           "AUTOHELIX_PROJECT": str(d)}
    r = subprocess.run([sys.executable, str(HERE / "stage_gate.py"), "r.yaml"], cwd=d, env=env, capture_output=True,
                       text=True, check=False)
    return r.returncode, r.stdout


def test_stage_order(tmp_path):
    d, run = tmp_path / "p", tmp_path / "run"
    d.mkdir(), run.mkdir()
    git(d, "init", "-q")
    r0 = {"model": {"class": "A"}, "target": [], "covariates": {}, "ensemble": None, "post": [], "tune": None}
    base, _ = commit(d, r0)
    _, t1 = commit(d, {**r0, "target": [{"log1p": {}}]})  # iteration 1 tried target (rejected by the metric gate)
    git(d, "reset", "-q", "--hard", base)
    hist = [{"iteration": 0}, {"iteration": 1, "base": base, "tree": t1, "accepted": False,
                               "reason": "metric gate: valid_score 1.6 does not improve on 1.07"}]
    (run / "history.jsonl").write_text("\n".join(map(json.dumps, hist)) + "\n")
    code, out = gate(d, run, base, {**r0, "model": {"class": "B"}})  # a model change only: covariates is next
    assert code == 1 and "next untried stage is covariates" in out
    code, _ = gate(d, run, base, {**r0, "covariates": {"steps": [{"fourier": {"period": 7}}]}})
    assert code == 0
    # a covariates try that changed no forecast (the model ignores covariates) does not count as tried
    _, tc = commit(d, {**r0, "covariates": {"past": False}})
    git(d, "reset", "-q", "--hard", base)
    hist2 = hist + [{"iteration": 2, "base": base, "tree": tc, "accepted": False,
                     "reason": "metric gate: forecast_changed 0 is 100.0% worse than 1 (regress: 0% allowed)"}]
    (run / "history.jsonl").write_text("\n".join(map(json.dumps, hist2)) + "\n")
    code, out = gate(d, run, base, {**r0, "model": {"class": "B"}})
    assert code == 1 and "next untried stage is covariates" in out
    # nor one that failed and gave no forecast (a failed test, or no score)
    for why in ("gate failed: FAMILY=x RECIPE=r.yaml python -m pytest kit/test_train.py -q",
                "metric gate: valid_score was not measured"):
        hist3 = hist + [{"iteration": 2, "base": base, "tree": tc, "accepted": False, "reason": why}]
        (run / "history.jsonl").write_text("\n".join(map(json.dumps, hist3)) + "\n")
        code, out = gate(d, run, base, {**r0, "model": {"class": "B"}})
        assert code == 1 and "next untried stage is covariates" in out
    (run / "history.jsonl").write_text("\n".join(map(json.dumps, hist)) + "\n")
    # every stage tried: anything passes
    _, t2 = commit(d, {**r0, "covariates": {"x": 1}, "ensemble": {"models": []}, "post": [{"clip_nonneg": {}}],
                       "tune": {"space": {}}})
    git(d, "reset", "-q", "--hard", base)
    hist.append({"iteration": 2, "base": base, "tree": t2, "accepted": True})
    (run / "history.jsonl").write_text("\n".join(map(json.dumps, hist)) + "\n")
    code, out = gate(d, run, base, {**r0, "model": {"class": "C"}})
    assert code == 0 and "every stage was tried" in out


def test_agent_copy_gets_the_same_answer(tmp_path):
    # in the agent's copy AutoHelix sets no run dir, base or project, only the iteration; the history is seeded in
    # .autohelix-iteration/ and HEAD is the base. Before, the gate passed there and failed in AutoHelix (empty steps).
    d = tmp_path / "copy"
    d.mkdir()
    git(d, "init", "-q")
    r0 = {"model": {"class": "A"}, "target": [], "covariates": {}, "ensemble": None, "post": [], "tune": None}
    commit(d, r0)  # HEAD = the base
    (d / ".autohelix-iteration").mkdir()
    (d / ".autohelix-iteration/history.jsonl").write_text(json.dumps({"iteration": 0}) + "\n")
    env = {k: v for k, v in os.environ.items() if not k.startswith("AUTOHELIX_")} | {"AUTOHELIX_ITERATION": "1"}
    (d / "r.yaml").write_text(yaml.safe_dump({**r0, "covariates": {"past": False}}))
    r = subprocess.run([sys.executable, str(HERE / "stage_gate.py"), "r.yaml"], cwd=d, env=env, capture_output=True,
                       text=True, check=False)
    assert r.returncode == 1 and "next untried stage is target" in r.stdout
