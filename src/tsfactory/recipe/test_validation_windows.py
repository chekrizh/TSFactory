"""validation_windows.py: each scheme, a shortfall of history, excluded periods, an own function, weights; `windows:
auto` gives exactly TSFactory 0.3's windows (AutoGluon's rule)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pandas.tseries.frequencies import to_offset

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import validation_windows as vw  # noqa: E402
from settings import VALIDATION  # noqa: E402

D = to_offset("D")
END = pd.Timestamp("2024-12-31")


def cfg(**kw):
    return {**VALIDATION["checks"], **kw}


def days(p):
    return [str(c.date()) for c in p["cuts"]]


def test_auto_is_autogluon_as_in_0_3():
    lens = np.full(1, 1096)  # one series, three years
    p = vw.cuts(lens, 28, END, D, cfg(windows="auto"))
    old = [END - k * 28 * D for k in range(5, 0, -1)]  # 0.3's metrics.auto_cuts
    assert p["cuts"] == old and p["short"] is None
    assert vw.cuts(np.full(30, 1096), 28, END, D, cfg(windows="auto"))["got"] == 3
    assert vw.cuts(np.full(150, 1096), 28, END, D, cfg(windows="auto"))["got"] == 2


def test_last_13_and_a_shortfall():
    p = vw.cuts(np.full(1, 1096), 28, END, D, cfg())
    assert p["got"] == 13 and p["cuts"][-1] == END - 28 * D and p["cuts"][0] == END - 13 * 28 * D
    short = vw.cuts(np.full(1, 200), 28, END, D, cfg())  # (200 - 57 - 28) // 28 + 1 = 5
    assert short["got"] == 5 and "asked 13 windows, the history holds 5" in short["short"]


def test_step_makes_windows_overlap():
    p = vw.cuts(np.full(1, 1096), 28, END, D, cfg(windows=3, step=7))
    assert p["cuts"] == [END - 42 * D, END - 35 * D, END - 28 * D]


def test_spread_over_the_last_year_keeps_the_latest():
    p = vw.cuts(np.full(1, 1096), 7, END, D, cfg(scheme="spread_year", windows=5))
    c = p["cuts"]
    assert len(c) == 5 and c[-1] == END - 7 * D and END - c[0] <= pd.Timedelta(days=366)
    assert c[0] < END - pd.Timedelta(days=300)  # spread, not the last five weeks
    few = vw.cuts(np.full(1, 1096), 120, END, D, cfg(scheme="spread_year", windows=5))  # a year holds 3 of them
    assert few["cuts"] == [END - k * 120 * D for k in range(5, 0, -1)]  # then the last ones


def test_all_windows():
    p = vw.cuts(np.full(1, 400), 28, END, D, cfg(scheme="all"))
    assert p["got"] == vw.max_windows(np.full(1, 400), 28, 28) == 12 and p["short"] is None


def test_excluded_periods_are_skipped_and_replaced():
    p = vw.cuts(np.full(1, 1096), 28, END, D, cfg(windows=3, exclude=[["2024-12-10", "2024-12-12"]]))
    assert END - 28 * D not in p["cuts"] and len(p["cuts"]) == 3 and p["cuts"][-1] == END - 56 * D


def test_decay_weights_newest_heaviest():
    p = vw.cuts(np.full(1, 1096), 28, END, D, cfg(windows=3, weights="decay", half_life=1))
    assert np.allclose(p["weights"], np.array([1, 2, 4]) / 7)


def test_own_function(tmp_path):
    (tmp_path / "mine.py").write_text(
        "def windows(end, horizon, freq, lengths, settings):\n"
        "    return [(end - 28 * freq, 3.0), (end - 365 * freq, 1.0)]\n")
    p = vw.cuts(np.full(1, 1096), 28, END, D, cfg(scheme="function", function="mine.py"), tmp_path)
    assert p["cuts"] == [END - 365 * D, END - 28 * D] and np.allclose(p["weights"], [0.25, 0.75])



@pytest.mark.parametrize("ret,text", [
    ("[]", "none"),
    ("[end - 28 * freq, end - 28 * freq]", "repeated"),
    ("[(end - 28 * freq, -1.0), (end - 56 * freq, 2.0)]", "weights"),
    ("[end - 10 * freq]", "ends after history_end"),
    ("[end - 28 * freq]", "excluded period"),
    ("[end - 1050 * freq]", "points before the first cut"),
])
def test_own_function_held_to_the_limits(tmp_path, ret, text):
    (tmp_path / "mine.py").write_text(f"def windows(end, horizon, freq, lengths, settings):\n    return {ret}\n")
    c = cfg(scheme="function", function="mine.py", exclude=[["2024-12-20", "2024-12-25"]] if "excluded" in text else [])
    with pytest.raises(ValueError, match=text):
        vw.cuts(np.full(1, 1096), 28, END, D, c, tmp_path)

@pytest.mark.parametrize("bad,text", [({"data_delay": 1}, "not supported yet"), ({"windows": 0}, "whole number"),
                                      ({"scheme": "before_checks"}, "scheme"), ({"weights": "decay"}, "half_life")])
def test_refusals(bad, text):
    with pytest.raises(ValueError, match=text):
        vw.cuts(np.full(1, 1096), 28, END, D, cfg(**bad))


def test_plan_reads_settings_and_the_passport(tmp_path):
    (tmp_path / "data").mkdir()
    ts = pd.date_range("2022-01-01", END, freq="D")
    pd.DataFrame({"id": "a", "t": ts, "y": 1.0}).to_csv(tmp_path / "data/history.csv", index=False)
    m = {"id_column": "id", "timestamp_column": "t", "target_columns": ["y"], "freq": "D", "horizon": 28,
         "history_end": str(END.date())}
    (tmp_path / "data/task.json").write_text(json.dumps(m))
    (tmp_path / "settings.yaml").write_text("validation:\n  checks: {windows: 4}\n")
    assert vw.plan(tmp_path)["got"] == 4
    agent = vw.plan(tmp_path, "agent")["cuts"]  # auto (1 series: 5), the last ones: the 4 checks' windows and one before
    assert len(agent) == 5 and agent[-4:] == vw.plan(tmp_path)["cuts"]
    m["validation"] = {"cutoffs": ["2024-06-30"], "why": "the request"}
    (tmp_path / "data/task.json").write_text(json.dumps(m))
    assert days(vw.plan(tmp_path)) == ["2024-06-30"]
