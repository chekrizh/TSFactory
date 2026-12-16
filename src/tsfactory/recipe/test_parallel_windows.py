"""validate.py with several windows at once (settings.yaml parallel_windows, $TSF_PARALLEL_WINDOWS): the same results
in the same order as one by one, a failed window stops the others, and each forecast.py gets its share of the cores."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent

# A forecast.py stand-in: the last value, after a sleep set per window, and what it was given ($TSF_CORES, its pid).
SCRIPT = """import os, sys, time
from pathlib import Path
import pandas as pd
w = Path(sys.argv[1])
(w.parent.parent / f"{w.name}.pid").write_text(str(os.getpid()))
(w.parent.parent / f"{w.name}.cores").write_text(os.environ.get("TSF_CORES", ""))
plan = {PLAN}
if plan.get(w.name) == "fail":
    sys.exit(3)
time.sleep(plan.get(w.name, 0))
past, fut = pd.read_csv(w / "past.csv"), pd.read_csv(w / "future.csv")
fut["y"] = fut.id.map(past.groupby("id").y.last())
fut.to_csv(w / "forecast.csv", index=False)
"""


def task(d, plan=None, cores=None, windows=5):
    (d / "data").mkdir(parents=True)
    ts = pd.date_range("2023-01-01", "2024-12-31", freq="D")
    pd.concat([pd.DataFrame({"id": f"s{i}", "t": ts, "y": np.sin(np.arange(len(ts)) * (i + 1)) + 2.0})
               for i in range(2)]).to_csv(d / "data/history.csv", index=False)
    (d / "data/task.json").write_text(json.dumps({
        "id_column": "id", "timestamp_column": "t", "target_columns": ["y"], "freq": "D", "horizon": 14,
        "seasonality": 7, "metric": "MAE", "known_dynamic_columns": [], "past_dynamic_columns": [],
        "history_end": str(ts[-1].date())}))
    (d / "settings.yaml").write_text(json.dumps({"cores": cores, "validation": {"checks": {"windows": windows}}}))
    (d / "fc.py").write_text(SCRIPT.replace("{PLAN}", repr(plan or {})))


def validate(d, workers):
    env = {**os.environ, "AUTOHELIX_CALL": "1", "FORECAST": "fc.py", "TSF_PARALLEL_WINDOWS": str(workers)}
    return subprocess.run([sys.executable, str(HERE / "validate.py")], cwd=d, capture_output=True, text=True, env=env, check=False)


def results(d):
    r = json.loads((d / "output/valid_results.json").read_text())
    r.pop("forecast_seconds"), r.pop("forecast_seconds_clock")
    return r


def test_side_by_side_equals_one_by_one_in_order(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    for d in (a, b):  # the oldest window ends last: the windows end out of order
        task(d, plan={"w5": 1.5})
    ra, rb = validate(a, 1), validate(b, 3)
    assert ra.returncode == 0 and rb.returncode == 0, ra.stdout[-800:] + ra.stderr[-800:] + rb.stderr[-800:]
    assert results(a) == results(b)
    assert (a / "output/pool.csv").read_bytes() == (b / "output/pool.csv").read_bytes()
    lines = [x for x in rb.stdout.splitlines() if x.startswith("window w")]
    assert [x.split(":")[0] for x in lines] == [f"window w{k}" for k in range(5, 0, -1)]
    assert lines == [x for x in ra.stdout.splitlines() if x.startswith("window w")]
    assert "3 windows at once" in rb.stdout and "windows at once" not in ra.stdout
    clock = json.loads((b / "output/valid_results.json").read_text())["forecast_seconds_clock"]
    assert "summed over windows" in rb.stdout and "summed over windows" not in ra.stdout and clock > 0


def test_one_failed_window_stops_the_others(tmp_path):
    task(tmp_path, plan={"w4": "fail", "w5": 60, "w3": 60})
    t0 = time.time()
    r = validate(tmp_path, 3)
    assert r.returncode == 1 and "forecast.py failed on validation window w4 (exit 3)" in r.stderr
    assert time.time() - t0 < 30  # did not wait for the 60 s windows
    assert not (tmp_path / "output/valid_results.json").exists()
    for w in ("w5", "w3"):  # killed, not left running
        pid = int((tmp_path / f"output/{w}.pid").read_text())
        assert subprocess.run(["ps", "-p", str(pid)], capture_output=True, check=False).returncode != 0


def test_core_share(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    task(a, cores=4)
    task(b, cores=4)
    assert validate(a, 1).returncode == 0 and validate(b, 2).returncode == 0
    assert {(a / f"output/w{k}.cores").read_text() for k in range(1, 6)} == {""}  # one by one: as before, not set
    assert {(b / f"output/w{k}.cores").read_text() for k in range(1, 6)} == {"2"}  # 4 cores // 2 windows
