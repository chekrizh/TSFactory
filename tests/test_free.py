"""The free and ensemble branches: tsf train runs the family branches and free-par, then the pool and D-wabi-TSF, then
the ensemble branch (AutoHelix mocked); a pool champion keeps its script members' folders; reproduce runs a script
champion; the ensemble branch's accepted step competes as a branch."""
import argparse
import json

import yaml
from test_report import add_pool, make_task

from tsfactory import cli

ZERO = {"foundation": ("Chronos-2", 1.4), "trees": ("RF", 1.71), "statistical": ("AutoTheta", 1.29)}


def family_config(t):
    (t / "autohelix/trees").mkdir()
    (t / "autohelix/trees/config.yaml").write_text(cli.render(
        cli.RECIPE / "config.yaml.tmpl", family="trees", agent="claude-code", agent_timeout="2h",
        pipeline_timeout="12h", extra_args='  extra_args: ["--settings", "{}"]\n'))
    cli.task_settings.save(t, {**cli.task_settings.DEFAULT, "agents": {"default": {"model": "m"}}})  # as tsf init
    cli.set_agent(t, "trees")


def add_run(t, name, scores, k=9):
    """An AutoHelix run of config `name`: iteration 0 at 1.0, then accepted iterations with these scores."""
    d = t / ".autohelix/runs" / f"r{k}-{name}"
    d.mkdir(parents=True)
    (d / "run.json").write_text(json.dumps({"id": f"r{k}", "config_path": f"autohelix/{name}/config.yaml",
                                            "created_at": k}))
    hist = [{"iteration": i, "accepted": True, "metrics": {"valid_score": s}} for i, s in enumerate([1.0, *scores])]
    (d / "history.jsonl").write_text("\n".join(map(json.dumps, hist)) + "\n")


def add_dwabi(t, honest):
    (t / "recipes/dwabi_tsf.yaml").write_text(yaml.safe_dump({"blend": [
        {"recipe": "../pool/members/m1.yaml", "weight": 3}, {"recipe": "../pool/members/m2.yaml", "weight": 1}],
        "combine": "median"}))
    (t / "pool/dwabi_tsf.json").write_text(json.dumps({"honest_score": honest, "in_sample_score": 0.8,
                                                  "members": [{"name": "m1"}, {"name": "m2"}]}))


def test_train_order_families_and_free_par_then_pool_dwabi_then_ensemble(tmp_path, monkeypatch):
    t = make_task(tmp_path / "t", ZERO, {}, {"seasonal_naive": 1.68})
    family_config(t)
    (t / "kit/pool.py").write_text("")
    (t / "kit/dwabi_tsf.py").write_text("")
    calls, real_sh = [], cli.sh

    def sh(*cmd, **kw):
        if f"{cli.KIT}/pool.py" in cmd:
            calls.append("pool")
            if not (t / "pool").exists():
                add_pool(t, honest=1.1)
            return None
        if f"{cli.KIT}/dwabi_tsf.py" in cmd:
            calls.append("dwabi")
            add_dwabi(t, honest=1.05)  # better than the pool's 1.1: the ensemble branch starts from it
            return None
        return real_sh(*cmd, **kw)

    monkeypatch.setattr(cli, "sh", sh)
    monkeypatch.setattr(cli, "autohelix_run", lambda _t, _e, config, _a, **_: calls.append(config) or 0)
    a = argparse.Namespace(family=None, iterations=None, time=None, cost=None, parallel=False, no_free=False)
    assert cli.train(t, tmp_path, a) == []
    assert calls == ["foundation", "trees", "statistical", "free-par", "pool", "dwabi", "ensemble"]
    assert yaml.safe_load((t / "free_par/recipe.yaml").read_text())["model"]["class"] == "ZeroAutoTheta"  # best zero
    assert (t / "free_par/forecast.py").exists()
    cfg = yaml.safe_load((t / "autohelix/free-par/config.yaml").read_text())
    assert cfg["scope"]["editable"] == ["free_par/"] and cfg["agent"]["model"] == "m"
    assert not any("stage_gate" in str(g) for g in cfg["gates"])
    assert "FORECAST=free_par/forecast.py" in cfg["gates"][0]["command"] and "MASE" in cfg["goal"]
    assert (t / "recipes/ensemble.yaml").read_text() == (t / "recipes/dwabi_tsf.yaml").read_text()
    cfg = yaml.safe_load((t / "autohelix/ensemble/config.yaml").read_text())
    assert cfg["scope"]["editable"] == ["recipes/ensemble.yaml"] and cfg["agent"]["model"] == "m"
    assert "FAMILY=ensemble" in cfg["gates"][0]["command"] and "D-wabi-TSF" in cfg["goal"] and "{start}" not in cfg["goal"]
    calls.clear()  # --no-free: no free-par, the ensemble branch still runs
    cli.train(t, tmp_path, argparse.Namespace(**{**vars(a), "no_free": True}))
    assert "pool" in calls and "free-par" not in calls and calls[-1] == "ensemble"
    calls.clear()  # --no-ensemble
    cli.train(t, tmp_path, argparse.Namespace(**{**vars(a), "no_ensemble": True}))
    assert calls[-2:] == ["pool", "dwabi"]


def test_ensemble_branch_step_is_champion_else_its_start(tmp_path):
    t = make_task(tmp_path / "t", {"statistical": ("AutoTheta", 1.29)}, {"statistical": [1.2]},
                  {"seasonal_naive": 1.68})
    add_pool(t, honest=1.1)
    add_dwabi(t, honest=1.15)
    cli.report(t)  # no ensemble run: its start, the better blend (the pool), on its honest score
    s = json.loads((t / "champion/score.json").read_text())
    assert (s["family"], s["source"], s["honest_score"]) == ("ensemble", "pool", 1.1)
    (t / "recipes/ensemble.yaml").write_text((t / "recipes/dwabi_tsf.yaml").read_text())
    add_run(t, "ensemble", [0.95])
    out = cli.report(t)
    s = json.loads((t / "champion/score.json").read_text())
    assert (s["family"], s["source"], s["valid_score"]) == ("ensemble", "ensemble", 0.95)
    assert yaml.safe_load((t / "champion/recipe.yaml").read_text())["combine"] == "median"
    assert "optimistic" in out and "D-wabi-TSF" in out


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
