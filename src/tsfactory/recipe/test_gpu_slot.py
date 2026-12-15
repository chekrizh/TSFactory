"""forecast.gpu_slot: torch models on the GPU take turns across processes; a CPU model never waits."""
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).parent
HOLD = """import sys, time
sys.path.insert(0, {here!r})
import forecast
from darts.models import TiDEModel
m = TiDEModel(4, 2, pl_trainer_kwargs={{"accelerator": "{acc}"}})
with forecast.gpu_slot(m):
    print("in", time.time(), flush=True)
    time.sleep({hold})
"""


def start(tmp_path, acc, hold, slots=1):
    env = {**os.environ, "TSF_HOME": str(tmp_path / "home"), "TSF_GPU_SLOTS": str(slots)}
    return subprocess.Popen([sys.executable, "-c", HOLD.format(here=str(HERE), acc=acc, hold=hold)], cwd=tmp_path,
                            env=env, stdout=subprocess.PIPE, text=True)


def entered(p, first=""):
    out = first + p.communicate(timeout=300)[0]
    return out, float(next(x for x in out.splitlines() if x.startswith("in ")).split()[1])


def test_gpu_models_take_turns_and_cpu_models_do_not_wait(tmp_path):
    a = start(tmp_path, "mps", 20)
    first = a.stdout.readline()  # a has the slot
    b, c = start(tmp_path, "mps", 0), start(tmp_path, "cpu", 0)
    _, ta = entered(a, first)
    out_b, tb = entered(b)
    out_c, tc = entered(c)
    assert "waiting for a GPU slot (TSF_GPU_SLOTS=1; held by: pid" in out_b and "GPU slot free after" in out_b, out_b
    assert tb >= ta + 20, (ta, tb)  # b entered only after a let go
    assert tc < ta + 20 and "waiting" not in out_c, out_c  # the CPU model went straight in


def test_two_slots_let_two_in(tmp_path):
    a = start(tmp_path, "mps", 20, slots=2)
    first = a.stdout.readline()
    b = start(tmp_path, "mps", 0, slots=2)
    _, ta = entered(a, first)
    out_b, tb = entered(b)
    assert "waiting" not in out_b and tb < ta + 20, out_b
