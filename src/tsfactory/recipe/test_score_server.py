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
        env = {**os.environ, "AUTOHELIX_CALL": "1", "TSF_AGENT_SHELL": "1",  # neither may reach a try
               "TSF_HOME": str(Path(t).parent / "home"), "AUTOHELIX_RUN_ID": "run1", "AUTOHELIX_ITERATION": "3"}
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
    assert err and text.startswith("validation: deadline_s is required") and "Earlier tries" not in text, text
    text, err = s.call(recipe="recipes/trees.yaml", deadline_s=120)
    assert not err and text.startswith("ok: scored recipes/trees.yaml"), text
    assert "env ['RECIPE'] ['--inner']" in text and "MASE 0.5000" in text  # no AUTOHELIX_CALL, no TSF_AGENT_SHELL
    text, err = s.call(folder="free_par", windows=1, deadline_s=120)
    assert not err and "env ['FORECAST'] ['--inner', '--windows', '1']" in text, text
    assert "Earlier tries in this run" in text and "3: recipes/trees.yaml, windows all, 0s, ok" in text, text
    text, err = s.call(recipe="recipes/trees.yaml")  # without deadline_s: the run's tries, to set it from
    assert err and "3: free_par, windows 1, 0s, ok" in text, text
    assert (tmp_path / "home/tries/run1.jsonl").exists()  # kept for the run's later iterations (other copies)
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
    text, err = s.call(recipe="recipes/trees.yaml", deadline_s=60)
    assert not err and text.startswith("busy: a try is running (recipes/trees.yaml, started"), text
    assert first == 1
    s.p.stdin.close()  # Claude Code exits: the server ends, the running try with it (its process group is killed)
    s.p.wait(timeout=10)


def test_the_turn_limit_ends_a_long_try(tmp_path):
    t = task(tmp_path)
    (t / "sleep").write_text("600")
    s = Server(t, turn="181s")  # 61 s for the try
    t0 = time.time()
    text, err = s.call(recipe="recipes/trees.yaml", deadline_s=3600)
    assert err and text.startswith("timed_out:") and 55 < time.time() - t0 < 90, text
    s.p.stdin.close()


def test_a_stopped_try_is_told_what_it_used(tmp_path):
    """A try that sits still (as on a stuck GPU) and one that waits for a GPU slot: the answer gives the numbers."""
    t = task(tmp_path)
    (t / "sleep").write_text("600")
    (t / "kit/validate.py").write_text(FAKE.replace('time.sleep(', 'print("waiting for a GPU slot (TSF_GPU_SLOTS=1; '
                                                    'held by: pid 1 since 20:34:11 in /x)", flush=True); time.sleep('))
    s = Server(t)
    text, err = s.call(recipe="recipes/trees.yaml", windows=1, deadline_s=60)
    assert err and text.startswith("timed_out: recipes/trees.yaml stopped at your deadline (60s) after 6"), text
    assert "s of CPU time in" in text and "% load" in text or "unknown load" in text, text
    assert "It waited for a GPU slot (waiting for a GPU slot" in text and "and never got one" in text, text
    cpu = float(text.split("used ")[1].split("s of CPU")[0])
    assert cpu < 5, text  # sleeping: no CPU, the sign of a stuck try
    s.p.stdin.close()


def test_a_try_keeps_the_persons_cache_switches(tmp_path):
    t = task(tmp_path)
    names = ("TSF_MEMBER_CACHE", "TSF_MEMBER_CACHE_VERIFY", "TSF_CACHE_GB", "TSF_CACHE_FREE_GB", "TSF_BACKEND_CACHE",
             "TSF_BACKEND_KEEP")
    (t / "kit/validate.py").write_text(f"import os\nprint('cache', [os.environ.get(k) for k in {names!r}], flush=True)\n"
                                       "print('5 inner windows, MASE 0.5000', flush=True)\n")
    values = ["off", "1", "7", "0", "off", "2"]
    old = {k: os.environ.get(k) for k in names}
    os.environ.update(dict(zip(names, values)))
    try:
        s = Server(t)
    finally:
        for k, v in old.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
    text, err = s.call(recipe="recipes/trees.yaml", deadline_s=120)
    assert not err and f"cache {values!r}" in text, text
    s.p.stdin.close()
