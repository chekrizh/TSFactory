"""Every agent tsf starts (prep, family branches, free branches, ensemble) takes its model and reasoning effort from
one place, settings.yaml `agents`: `default`, then the role's own entry; `tsf init --model/--prep-model/--effort`
write them. The agent block of each autohelix/<role>/config.yaml follows it at every run, so a change reaches tasks
made earlier; a task made before `agents` existed gets it from its configs once (their models kept)."""
import subprocess
import sys
import types

import yaml
from test_background import env, tsf  # noqa: F401 (fixture)
from test_report import make_task

from tsfactory import cli
from tsfactory.recipe import settings as task_settings

ROLES = ["prep", *cli.FAMILIES]


def init(tmp_path, env, *flags, name="t"):
    raw = tmp_path / "raw.csv"
    raw.write_text("date,y\n2020-01-01,1\n")
    t = tmp_path / name
    r = tsf("init", str(t), str(raw), "-m", "forecast y", *flags, env=env)
    assert r.returncode == 0, r.stderr
    return t


def agent(t, role):
    return yaml.safe_load((t / "autohelix" / role / "config.yaml").read_text())["agent"]


def test_init_defaults_sonnet_effort_high_opus_for_prep(tmp_path, env):
    t = init(tmp_path, env)
    assert yaml.safe_load((t / "settings.yaml").read_text())["agents"] == {
        "default": {"model": "claude-sonnet-5-5", "effort": "high"}, "prep": {"model": "claude-opus-5-5"}}
    assert {r: (agent(t, r)["model"], agent(t, r)["effort"]) for r in ROLES} == {
        r: ("claude-opus-5-5" if r == "prep" else "claude-sonnet-5-5", "high") for r in ROLES}


def test_init_flags_write_the_one_place(tmp_path, env):
    t = init(tmp_path, env, "--model", "mx", "--prep-model", "my", "--effort", "low")
    assert yaml.safe_load((t / "settings.yaml").read_text())["agents"] == {
        "default": {"model": "mx", "effort": "low"}, "prep": {"model": "my"}}
    assert (agent(t, "prep")["model"], agent(t, "prep")["effort"]) == ("my", "low")
    assert all(agent(t, f)["model"] == "mx" and agent(t, f)["effort"] == "low" for f in cli.FAMILIES)


def test_other_cli_keeps_its_own_defaults(tmp_path, env):
    t = init(tmp_path, env, "--agent", "opencode")
    assert yaml.safe_load((t / "settings.yaml").read_text())["agents"] == {"default": {}}
    assert all("model" not in agent(t, r) and "effort" not in agent(t, r) for r in ROLES)


def test_a_role_overrides_default_and_the_rest_inherit(tmp_path, env):
    t = init(tmp_path, env)
    s = task_settings.load(t)
    s["agents"]["trees"] = {"model": "claude-opus-5-5"}
    s["agents"]["default"]["effort"] = "max"
    task_settings.save(t, s)
    for r in ROLES:
        cli.set_agent(t, r)
    assert agent(t, "trees") == {**agent(t, "trees"), "model": "claude-opus-5-5", "effort": "max"}
    assert agent(t, "statistical")["model"] == "claude-sonnet-5-5" and agent(t, "statistical")["effort"] == "max"
    assert agent(t, "prep")["model"] == "claude-opus-5-5" and agent(t, "prep")["effort"] == "max"


def test_set_agent_changes_only_model_and_effort(tmp_path, env):
    t = init(tmp_path, env)
    before = {r: (t / "autohelix" / r / "config.yaml").read_text() for r in ROLES}
    for r in ROLES:
        cli.set_agent(t, r)
    assert {r: (t / "autohelix" / r / "config.yaml").read_text() for r in ROLES} == before  # nothing to change


def old_task(tmp_path):
    """A task made before settings.yaml `agents`: models only in the configs, one changed by hand, no effort."""
    t = make_task(tmp_path / "old", {"statistical": ("AutoTheta", 1.29)}, {}, {"seasonal_naive": 1.68})
    for role, model in (("prep", "claude-opus-5-5"), ("statistical", "claude-sonnet-5-5"),
                        ("trees", "claude-sonnet-5-5"), ("free-par", "claude-opus-5-5")):
        (t / "autohelix" / role).mkdir(parents=True)
        (t / "autohelix" / role / "config.yaml").write_text(
            f"goal: g\nagent:\n  cli: claude-code\n  model: {model}\n  timeout: 2h\n  extra_args: [\"--x\"]\n")
    task_settings.save(t, {k: v for k, v in task_settings.DEFAULT.items() if k != "agents"})
    return t


def test_old_task_gets_agents_from_its_configs_and_effort_high(tmp_path):
    t = old_task(tmp_path)
    cli.migrate_agents(t)
    assert task_settings.load(t)["agents"] == {"default": {"model": "claude-sonnet-5-5", "effort": "high"},
                                               "prep": {"model": "claude-opus-5-5"},
                                               "free-par": {"model": "claude-opus-5-5"}}
    for r in ("prep", "statistical", "trees", "free-par"):
        cli.set_agent(t, r)
    assert agent(t, "free-par") == {"cli": "claude-code", "model": "claude-opus-5-5", "effort": "high",
                                    "timeout": "2h", "extra_args": ["--x"]}
    assert agent(t, "trees")["model"] == "claude-sonnet-5-5" and agent(t, "trees")["effort"] == "high"
    cli.migrate_agents(t)  # once: settings.yaml is the place from then on
    assert task_settings.load(t)["agents"]["free-par"] == {"model": "claude-opus-5-5"}


def test_each_run_follows_settings(tmp_path):
    t = old_task(tmp_path)
    cli.migrate_agents(t)
    subprocess.run(["git", "-C", str(t), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(t), "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "x"], check=True)
    s = task_settings.load(t)
    s["agents"]["statistical"] = {"model": "claude-opus-5-5"}
    task_settings.save(t, s)
    e = tmp_path / "env"
    (e / "bin").mkdir(parents=True)
    (e / "bin/autohelix").write_text(f"#!{sys.executable}\nimport sys\nsys.exit(0)\n")
    (e / "bin/autohelix").chmod(0o755)
    a = types.SimpleNamespace(iterations="1", command="train", time=None, cost=None)
    assert cli.autohelix_run(t, e, "statistical", a) == 0
    assert agent(t, "statistical")["model"] == "claude-opus-5-5"
    dirty = subprocess.run(["git", "-C", str(t), "status", "--porcelain"], capture_output=True, text=True).stdout
    assert dirty == ""  # committed: AutoHelix refuses a run over uncommitted changes
