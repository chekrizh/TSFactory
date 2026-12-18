"""forecast.py exits when its caller dies (no orphans holding memory after a killed validate.py or session)."""
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def test_forecast_exits_when_its_parent_dies(tmp_path):
    child = f"import sys; sys.path.insert(0, {str(HERE)!r}); import forecast, time; time.sleep(120)"
    parent = (f"import subprocess, sys, time; c = subprocess.Popen([sys.executable, '-c', {child!r}]); "
              "print(c.pid, flush=True); time.sleep(20)")  # long enough for forecast.py to import and start its watch
    p = subprocess.Popen([sys.executable, "-c", parent], cwd=tmp_path, stdout=subprocess.PIPE, text=True)
    pid = int(p.stdout.readline())
    p.wait()  # the parent is gone; the child must follow within its 5 s check
    for _ in range(30):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        time.sleep(1)
    os.kill(pid, 9)
    raise AssertionError("forecast.py kept running after its parent died")
