"""The free branches: tsf train runs the family branches and free-par, then the pool, then free-seq (AutoHelix
mocked); tsf report takes free-seq's accepted tip as a champion candidate and copies its folder; a pool champion keeps
its script members' folders; reproduce runs a script champion."""
import argparse
import json

import yaml
from test_report import add_pool, make_task

from tsfactory import cli

ZERO = {"foundation": ("Chronos-2", 1.4), "trees": ("RF", 1.71), "statistical": ("AutoTheta", 1.29)}


def family_config(t):
    (t / "autohelix/trees").mkdir()
    (t / "autohelix/trees/config.yaml").write_text(cli.render(
        cli.RECIPE / "config.yaml.tmpl", family="trees", agent="claude-code", agent_timeout="2h", model="m",
        pipeline_timeout="12h", extra_args='  extra_args: ["--settings", "{}"]\n'))


def add_run(t, name, scores, k=9):
    """An AutoHelix run of config `name`: iteration 0 at 1.0, then accepted iterations with these scores."""
    d = t / ".autohelix/runs" / f"r{k}-{name}"
    d.mkdir(parents=True)
    (d / "run.json").write_text(json.dumps({"id": f"r{k}", "config_path": f"autohelix/{name}/config.yaml",
                                            "created_at": k}))
    hist = [{"iteration": i, "accepted": True, "metrics": {"valid_score": s}} for i, s in enumerate([1.0, *scores])]
    (d / "history.jsonl").write_text("\n".join(map(json.dumps, hist)) + "\n")


def test_train_order_families_and_free_par_then_pool_then_free_seq(tmp_path, monkeypatch):
    t = make_task(tmp_path / "t", ZERO, {}, {"seasonal_naive": 1.68})
    family_config(t)
    (t / "kit/pool.py").write_text("")
    calls, real_sh = [], cli.sh

    def sh(*cmd, **kw):
        if f"{cli.KIT}/pool.py" in cmd:  # the pool: one member, as kit/pool.py writes it
            calls.append("pool")
            (t / "pool/members").mkdir(parents=True, exist_ok=True)
            (t / "pool/members/m1.yaml").write_text("model: {class: Pooled}\n")
            (t / "recipes/pool.yaml").write_text("blend: [{recipe: ../pool/members/m1.yaml, weight: 1}]\n")
            return None
        return real_sh(*cmd, **kw)

    monkeypatch.setattr(cli, "sh", sh)
    monkeypatch.setattr(cli, "autohelix_run", lambda _t, _e, config, _a, n=None, **_: calls.append((config, n)) or 0)
    a = argparse.Namespace(family=None, iterations=None, time=None, cost=None, parallel=False, no_free=False,
                           free_seq_iterations=5)
    assert cli.train(t, tmp_path, a) == []
    assert calls == [("foundation", None), ("trees", None), ("statistical", None), ("free-par", None), "pool",
                     ("free-seq", 5)]
    assert yaml.safe_load((t / "free_par/recipe.yaml").read_text())["model"]["class"] == "ZeroAutoTheta"  # best zero
    assert yaml.safe_load((t / "free_seq/recipe.yaml").read_text())["blend"][0]["recipe"] == "members/m1.yaml"
    assert (t / "free_seq/members/m1.yaml").exists() and (t / "free_seq/forecast.py").exists()
    cfg = yaml.safe_load((t / "autohelix/free-par/config.yaml").read_text())
    assert cfg["scope"]["editable"] == ["free_par/"] and cfg["agent"]["model"] == "m"
    assert not any("stage_gate" in str(g) for g in cfg["gates"])
    assert "FORECAST=free_par/forecast.py" in cfg["gates"][0]["command"] and "MASE" in cfg["goal"]
    calls.clear()  # --no-free: the families only
    cli.train(t, tmp_path, argparse.Namespace(**{**vars(a), "no_free": True}))
    assert "pool" in calls and not any(c[0].startswith("free") for c in calls if isinstance(c, tuple))


def test_free_seq_tip_is_champion_and_its_folder_is_copied(tmp_path):
    t = make_task(tmp_path / "t", {"statistical": ("AutoTheta", 1.29)}, {"statistical": [1.2]},
                  {"seasonal_naive": 1.68})
    add_pool(t, honest=1.1)
    (t / "free_seq").mkdir()
    (t / "free_seq/forecast.py").write_text("URL = 'https://example.com/holidays.csv'\n")
    (t / "free_seq/recipe.yaml").write_text("model: {class: FreeModel}\n")
    add_run(t, "free-seq", [0.99, 0.85])
    out = cli.report(t)
    s = json.loads((t / "champion/score.json").read_text())
    assert (s["family"], s["source"], s["valid_score"], s["script"]) == ("free-seq", "free", 0.85,
                                                                       "champion/forecast.py")
    assert "example.com" in (t / "champion/forecast.py").read_text()
    assert "optimistic" in out and "https://example.com/holidays.csv" in out


def test_free_seq_without_an_accepted_step_is_no_candidate(tmp_path):
    t = make_task(tmp_path / "t", {"statistical": ("AutoTheta", 1.29)}, {"statistical": [1.2]},
                  {"seasonal_naive": 1.68})
    add_pool(t, honest=1.1)
    (t / "free_seq").mkdir()
    (t / "free_seq/forecast.py").write_text("")
    add_run(t, "free-seq", [])  # its start, the pool's blend in-sample (1.0), is not an honest score
    cli.report(t)
    assert json.loads((t / "champion/score.json").read_text())["source"] == "pool"


def test_pool_champion_copies_its_script_members_folders(tmp_path):
    t = make_task(tmp_path / "t", {"statistical": ("AutoTheta", 1.29)}, {}, {"seasonal_naive": 1.68})
    add_pool(t, honest=1.1)
    m = t / "pool/members/free-par-abcd-i2"
    m.mkdir()
    (m / "forecast.py").write_text("")
    (m / "recipe.yaml").write_text("model: {class: FreePar}\n")
    rec = yaml.safe_load((t / "recipes/pool.yaml").read_text())
    rec["blend"][1] = {"script": "../pool/members/free-par-abcd-i2/forecast.py", "weight": 0.3}
    (t / "recipes/pool.yaml").write_text(yaml.safe_dump(rec))
    cli.report(t)
    ch = yaml.safe_load((t / "champion/recipe.yaml").read_text())
    assert ch["blend"][1]["script"] == "members/free-par-abcd-i2/forecast.py"
    assert (t / "champion/members/free-par-abcd-i2/recipe.yaml").exists()


def test_reproduce_runs_a_script_champion(tmp_path, monkeypatch):
    t = make_task(tmp_path / "t", {"statistical": ("AutoTheta", 1.29)}, {}, {"seasonal_naive": 1.68})
    (t / "champion").mkdir()
    (t / "champion/score.json").write_text(json.dumps({"metric": "MASE", "valid_score": 0.85,
                                                       "script": "champion/forecast.py"}))
    seen = {}

    def sh(*cmd, env=None, **_):
        seen.update(env)
        (t / "output").mkdir()
        (t / "output/valid_results.json").write_text(json.dumps({"valid_score": 0.85}))

    monkeypatch.setattr(cli, "sh", sh)
    monkeypatch.setattr(cli, "ensure_env", lambda: tmp_path)
    try:
        cli.cmd_reproduce(argparse.Namespace(dir=str(t)))
    except SystemExit as e:
        assert e.code == 0
    assert seen["FORECAST"] == "champion/forecast.py"
