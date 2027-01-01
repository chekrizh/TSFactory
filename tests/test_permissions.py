import pytest
"""A Claude Code agent started from a chat that checks permissions is refused its tools unless it runs in Claude Code's
sandbox: tsf gives every Claude Code agent the sandbox settings, and a run whose agent is refused anyway stops after
that iteration and says so."""
import fnmatch
import json
import os
import shutil
import sys
import types

from tsfactory import cli
from test_background import env, tsf  # noqa: F401 (fixture)
from test_report import make_task

INIT_DEFAULT = {"type": "system", "subtype": "init", "permissionMode": "default"}
INIT_SKIP = {"type": "system", "subtype": "init", "permissionMode": "bypassPermissions"}
RESULT_DENIED = {"type": "result", "permission_denials": [{"tool_name": "Edit"}]}
RESULT_OK = {"type": "result", "permission_denials": []}


def claude_task(tmp_path):
    t = make_task(tmp_path / "t", {"statistical": ("AutoTheta", 1.29)}, {}, {"seasonal_naive": 1.68})
    (t / "autohelix/statistical").mkdir()
    (t / "autohelix/statistical/config.yaml").write_text("agent:\n  cli: claude-code\n")
    return t


def test_claude_code_configs_name_the_sandbox_settings(tmp_path, env):
    raw = tmp_path / "raw.csv"
    raw.write_text("date,y\n2020-01-01,1\n")
    for agent in ("claude-code", "opencode"):
        t = tmp_path / agent
        r = tsf("init", str(t), str(raw), "-m", "forecast y", "--agent", agent, env=env)
        assert r.returncode == 0, r.stderr
        cfgs = [c.read_text() for c in (t / "autohelix").glob("*/config.yaml")]
        assert len(cfgs) > 1
        named = ['extra_args: ["--settings", "{\\"sandbox\\": {\\"enabled\\": true' in c for c in cfgs]
        assert all(named) if agent == "claude-code" else not any(named)
        assert all("--strict-mcp-config" in c for c in cfgs) if agent == "claude-code" else True
        prep = (t / "autohelix/prep/config.yaml").read_text()
        scoring = [c for c in cfgs if "score_server.py" in c]  # the recipe branches' `score` tool; not the prep agent
        assert (len(scoring) == len(cfgs) - 1 and "score_server.py" not in prep) if agent == "claude-code" else not scoring
        if agent == "claude-code":  # the server answers in the new task, as tsf train checks before starting
            env_dir = tmp_path / "env"
            (env_dir / "bin").mkdir(parents=True, exist_ok=True)
            (env_dir / "bin/python").unlink(missing_ok=True)
            (env_dir / "bin/python").symlink_to(sys.executable)
            assert cli.score_server_ok(t, env_dir) == ""
            (t / "kit/score_server.py").write_text("print('not a server')\n")
            assert "does not answer" in cli.score_server_ok(t, env_dir)
        assert "{extra_args}" not in "".join(cfgs)


def test_sandbox_settings_written_by_tsf(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    s = cli.sandbox_settings(tmp_path / "t")
    sb = s["sandbox"]
    assert sb["enabled"] and sb["autoAllowBashIfSandboxed"] and sb["failIfUnavailable"]
    assert sb["allowUnsandboxedCommands"] is False and sb["network"]["allowedDomains"] == ["*"]  # network: open
    # the shell reads its copy, the shared environment and the model caches; no other home folder, no credentials
    reads = [str(p) for p in cli.shared_reads()] + [str((tmp_path / "t").resolve() / ".autohelix/runs"),
                                                   str((tmp_path / "t").resolve() / ".git/objects")]
    assert str(tmp_path / "hf") in reads and str(cli.env_dir()) in reads
    assert sb["filesystem"] == {"denyRead": ["~/", *[str(p) for p in [cli.member_cache_dir()] if p]], "allowRead": [str(cli.copies(tmp_path / "t")), *reads]}
    assert {"path": "~/.ssh", "mode": "deny"} in sb["credentials"]["files"]
    assert {"name": "ANTHROPIC_API_KEY", "mode": "deny"} in sb["credentials"]["envVars"]
    # file tools: only the working copy and those folders; no mode that skips the checks
    draft = f"Edit(/{(tmp_path / 't').resolve()}/.autohelix/runs/*/.internal/report.draft.md)"  # AutoHelix's summary
    assert draft.startswith("Edit(//")
    pm = s["permissions"]
    copy = f"Edit(/{cli.copies(tmp_path / 't')}/**)"  # the agent's copy wherever its shell is (issue #14)
    assert copy.startswith("Edit(//")
    assert pm["allow"] == ["Read", "Glob", "Grep", "Edit(./**)", copy, draft, "WebFetch", "WebSearch",
                           "mcp__tsf__score"]
    assert pm["blockReadsOutsideWorkingDirectories"] is True and pm["additionalDirectories"] == reads
    assert "Read(~/.ssh)" in pm["deny"] and pm["disableBypassPermissionsMode"] == "disable"
    mac = {"JOBLIB_MULTIPROCESSING": "0"} if sys.platform == "darwin" else {}
    assert s["env"] == {**mac, "TSF_AGENT_SHELL": "1", "GIT_CONFIG_GLOBAL": "/dev/null"}


def edit_allowed(rules, cwd, path):
    """Whether Claude Code's Edit rules allow writing `path` (absolute) when the agent's shell is in `cwd`: `//x` is the
    absolute path /x, `./x` is relative to the shell's current folder, which a `cd` in its Bash tool moves (checked on
    Claude Code 2.1: with `Edit(./**)` and the shell in a subfolder, a Write to the copy's root is refused; issue #14)."""
    for r in rules:
        if not (r.startswith("Edit(") and r.endswith(")")):
            continue
        p = r[5:-1]
        base = p[1:] if p.startswith("//") else os.path.join(cwd, p[2:]) if p.startswith("./") else None
        if base and (fnmatch.fnmatch(path, base) or base.endswith("/**") and path.startswith(base[:-2])):
            return True
    return False


def test_agent_in_a_subfolder_can_write_to_its_copy_root(tmp_path, monkeypatch):
    """Issue #14: the agent's shell went into a subfolder of its working copy (`cd features`), and its own notes at the
    copy's root (.autohelix-iteration/notes, commit_summary.txt) were refused: the run stopped as denied permissions."""
    monkeypatch.setenv("AUTOHELIX_COPIES_ROOT", str(tmp_path / "copies"))
    t = tmp_path / "t"
    rules = cli.sandbox_settings(t)["permissions"]["allow"]
    copy = str(cli.copies(t) / "r3-statistical" / "iter-4-agent")  # AutoHelix: <copies>/<run>/iter-N-<call>
    for cwd in (copy, copy + "/features", copy + "/kit/stages"):
        assert edit_allowed(rules, cwd, copy + "/.autohelix-iteration/notes/iter-4.md"), cwd
        assert edit_allowed(rules, cwd, copy + "/.autohelix-iteration/commit_summary.txt"), cwd
        assert edit_allowed(rules, cwd, copy + "/recipes/r.yaml"), cwd
    # still nothing outside this task's copies: not the task folder, other tasks' copies or the home folder
    for outside in (str(t.resolve() / "recipes/r.yaml"), str(tmp_path / "copies/other-1234abcd/r1/iter-1-agent/x.py"),
                    str(tmp_path / "x.py")):
        assert not edit_allowed(rules, copy, outside), outside


def test_copies_folder_is_autohelix_own(tmp_path):
    runs = pytest.importorskip("autohelix.runs")  # in the shared environment; tsf mirrors its naming
    t = tmp_path / "my task"
    t.mkdir()
    assert cli.copies(t) == runs.copies_base() / runs.project_key(t.resolve())


def write_log(path, *events):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(e) + "\n" for e in events))
    return path


def test_denied_reads_claude_code_logs(tmp_path):
    assert cli.denied(write_log(tmp_path / "a.log", INIT_SKIP, RESULT_DENIED))
    assert not cli.denied(write_log(tmp_path / "b.log", INIT_DEFAULT, RESULT_OK))  # sandboxed: default and fine
    assert not cli.denied(write_log(tmp_path / "c.log", INIT_SKIP, RESULT_OK))
    assert not cli.denied(tmp_path / "missing.log")
    init = {**INIT_DEFAULT, "cwd": "/copies/iter-1"}  # an edit outside the working copy is refused by design: not flagged
    outside = {"type": "result", "permission_denials": [{"tool_name": "Write", "tool_input": {"file_path": "/tmp/x.py"}}]}
    assert not cli.denied(write_log(tmp_path / "g.log", init, outside))
    inside = {"type": "result", "permission_denials": [{"tool_name": "Edit", "tool_input": {"file_path": "/copies/iter-1/r.yaml"}}]}
    assert cli.denied(write_log(tmp_path / "h.log", init, inside))
    bash1 = {"type": "result", "permission_denials": [{"tool_name": "Bash"}]}  # one refused command: retried, not flagged
    assert not cli.denied(write_log(tmp_path / "d.log", INIT_DEFAULT, bash1))
    assert cli.denied(write_log(tmp_path / "e.log", INIT_DEFAULT, {"type": "result", "permission_denials": [{"tool_name": "Bash"}] * 3}))
    use = {"type": "assistant", "message": {"content": [{"type": "tool_use", "name": "Bash"}]}}
    busy = [use] * 20 + [{"type": "result", "permission_denials": [{"tool_name": "Bash"}] * 4}]  # 4 of 20 refused: it worked
    assert not cli.denied(write_log(tmp_path / "f.log", INIT_DEFAULT, *busy))


def test_report_and_status_say_the_agent_was_refused(tmp_path):
    t = make_task(tmp_path / "t", {"statistical": ("AutoTheta", 1.29)}, {"statistical": []}, {"seasonal_naive": 1.68})
    write_log(t / ".autohelix/runs/r0-statistical/iterations/001/agent.log", INIT_DEFAULT, RESULT_DENIED)
    cli.report(t)
    md = (t / "RESULT.md").read_text()
    assert "WARNING" in md and "1 where the agent was denied permissions" in md


FAKE_AUTOHELIX = """import json, pathlib, sys, time
runs = pathlib.Path(".autohelix/runs")
if sys.argv[1] == "stop":
    (runs / sys.argv[2] / "stopped").write_text(" ".join(sys.argv[2:]))
    sys.exit(0)
log = runs / "r1" / "iterations/001/agent.log"
log.parent.mkdir(parents=True)
log.write_text(json.dumps({"type": "result", "permission_denials": [{"tool_name": "Edit"}]}) + "\\n")
for _ in range(100):  # the run goes on until it is asked to stop
    if (runs / "r1" / "stopped").exists():
        sys.exit(0)
    time.sleep(0.05)
sys.exit(3)
"""


def test_run_is_stopped_after_the_refused_iteration(tmp_path, monkeypatch):
    e = tmp_path / "env"
    (e / "bin").mkdir(parents=True)
    (e / "bin/autohelix").write_text(f"#!{sys.executable}\n" + FAKE_AUTOHELIX)
    (e / "bin/autohelix").chmod(0o755)
    t = tmp_path / "t"
    t.mkdir()
    monkeypatch.setattr(cli, "WATCH", 0.05)
    a = types.SimpleNamespace(iterations="10", command="train", time=None, cost=None)
    assert cli.autohelix_run(t, e, "statistical", a) == 1  # stopped: counts as failed
    assert "agent was denied permissions" in (t / ".autohelix/runs/r1/stopped").read_text()


def test_unsaved_run_summary_is_reported(tmp_path, capsys, monkeypatch):
    """AutoHelix's summary agent ran (logs/report.log) but its draft was not saved (no report.md): tsf says so."""
    env, t = tmp_path / "env", tmp_path / "t"
    (env / "bin").mkdir(parents=True)
    (t / ".autohelix/runs").mkdir(parents=True)
    fake = env / "bin/autohelix"
    fake.write_text("#!/bin/sh\nmkdir -p .autohelix/runs/r1/logs && echo summary > .autohelix/runs/r1/logs/report.log\n"
                    "[ -n \"$SAVED\" ] && mkdir -p .autohelix/runs/r1/.internal && echo text > .autohelix/runs/r1/report.md && echo {} > .autohelix/runs/r1/.internal/report.json\nexit 0\n")
    fake.chmod(0o755)
    a = types.SimpleNamespace(iterations=1, time=None, cost=None, command="prep")
    with open(tmp_path / "log", "w") as log:
        assert cli.autohelix_run(t, env, "prep", a, log=log) == 0
    assert "run summary was not saved" in capsys.readouterr().out
    shutil.rmtree(t / ".autohelix/runs/r1")
    monkeypatch.setenv("SAVED", "1")
    with open(tmp_path / "log", "w") as log:
        assert cli.autohelix_run(t, env, "prep", a, log=log) == 0
    assert "run summary was not saved" not in capsys.readouterr().out


def test_the_sandbox_cannot_read_the_member_cache_outside_the_home_folder(tmp_path, monkeypatch):
    monkeypatch.setenv("TSF_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("TSF_MEMBER_CACHE", raising=False)
    deny = cli.sandbox_settings(tmp_path / "t")["sandbox"]["filesystem"]["denyRead"]
    assert str(tmp_path / "home/cache/members") in deny  # a member's forecast on a check window would leak it
    monkeypatch.setenv("TSF_MEMBER_CACHE", str(tmp_path / "elsewhere"))
    assert str(tmp_path / "elsewhere") in cli.sandbox_settings(tmp_path / "t")["sandbox"]["filesystem"]["denyRead"]
    monkeypatch.setenv("TSF_MEMBER_CACHE", "off")
    assert cli.sandbox_settings(tmp_path / "t")["sandbox"]["filesystem"]["denyRead"] == ["~/"]
