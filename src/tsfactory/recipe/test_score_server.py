"""The `score` tool's server (score_server.py) over its stdio protocol, in a task whose validate.py is a stand-in."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

SERVER = Path(__file__).resolve().parent / "score_server.py"
FAKE = """import os, sys, time
print("env", sorted(k for k in os.environ if k in ("RECIPE", "FORECAST", "AUTOHELIX_CALL", "TSF_AGENT_SHELL")), sys.argv[1:],
      flush=True)
time.sleep(float(open("sleep").read()) if os.path.exists("sleep") else 0)
print("5 inner windows, MASE 0.5000", flush=True)
"""


def task(tmp_path):
    t = tmp_path / "t"
    for d in ("kit", "data", "recipes", "free_par"):
        (t / d).mkdir(parents=True)
    (t / "kit/validate.py").write_text(FAKE)
    (t / "data/task.json").write_text("{}")
    (t / "recipes/trees.yaml").write_text("model: {}\n")
    (t / "free_par/forecast.py").write_text("")
    return t


class Server:
    def __init__(self, t, turn="2h"):
        env = {**os.environ, "AUTOHELIX_CALL": "1", "TSF_AGENT_SHELL": "1"}  # neither may reach a try
        self.p = subprocess.Popen([sys.executable, str(SERVER), "--turn", turn], cwd=t, env=env, text=True,
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.n = 0

    def send(self, method, **params):
        self.n += 1
        self.p.stdin.write(json.dumps({"jsonrpc": "2.0", "id": self.n, "method": method, "params": params}) + "\n")
        self.p.stdin.flush()
        return self.n

    def answer(self):
        return json.loads(self.p.stdout.readline())

    def call(self, **args):
        self.send("tools/call", name="score", arguments=args)
        r = self.answer()["result"]
        return r["content"][0]["text"], r["isError"]


def test_lists_one_tool_and_scores_a_recipe_outside_the_agents_env(tmp_path):
    s = Server(task(tmp_path))
    s.send("initialize", protocolVersion="2025-06-18")
    assert s.answer()["result"]["serverInfo"]["name"] == "tsf"
    s.send("tools/list")
    assert [x["name"] for x in s.answer()["result"]["tools"]] == ["score"]
    text, err = s.call(recipe="recipes/trees.yaml")
    assert not err and text.startswith("ok: scored recipes/trees.yaml"), text
    assert "env ['RECIPE'] ['--inner']" in text and "MASE 0.5000" in text  # no AUTOHELIX_CALL, no TSF_AGENT_SHELL
    text, err = s.call(folder="free_par", windows=1)
    assert not err and "env ['FORECAST'] ['--inner', '--windows', '1']" in text, text
    s.p.stdin.close()


def test_refuses_what_is_not_a_recipe_or_a_free_folder(tmp_path):
    s = Server(task(tmp_path))
    for args in ({}, {"recipe": "recipes/trees.yaml", "folder": "free_par"}, {"recipe": "../x.yaml"},
                 {"recipe": "kit/validate.py"}, {"folder": "kit"}, {"folder": "recipes"}, {"recipe": "recipes/trees.yaml",
                                                                                          "command": "rm -rf /"}):
        text, err = s.call(**args)
        assert err and text.startswith("validation:"), (args, text)
    s.p.stdin.close()


def test_one_try_at_a_time_and_the_deadline_kills_it(tmp_path):
    t = task(tmp_path)
    (t / "sleep").write_text("30")
    s = Server(t)
    first = s.send("tools/call", name="score", arguments={"recipe": "recipes/trees.yaml", "deadline_s": 60})
    time.sleep(1)
    text, err = s.call(recipe="recipes/trees.yaml")
    assert not err and text.startswith("busy: a try is running (recipes/trees.yaml, started"), text
    assert first == 1
    s.p.stdin.close()  # Claude Code exits: the server ends, the running try with it (its process group is killed)
    s.p.wait(timeout=10)


def test_the_turn_limit_ends_a_long_try(tmp_path):
    t = task(tmp_path)
    (t / "sleep").write_text("600")
    s = Server(t, turn="181s")  # 61 s for the try
    t0 = time.time()
    text, err = s.call(recipe="recipes/trees.yaml")
    assert err and text.startswith("timed_out:") and 55 < time.time() - t0 < 90, text
    s.p.stdin.close()
