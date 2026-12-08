"""check_passport.py: a good passport passes; each kind of broken passport is rejected with its own message."""
import json

import numpy as np
import pandas as pd
import pytest

from check_passport import check


def make(d, **over):
    ts = pd.date_range("2025-01-01", periods=120, freq="D")
    hist = pd.DataFrame({"id": np.repeat(["a", "b"], 120), "t": np.tile(ts, 2), "y": np.arange(240) % 7 + 1.0,
                         "hol": 0.0})
    fut = pd.DataFrame({"id": np.repeat(["a", "b"], 7), "t": np.tile(pd.date_range("2025-05-01", periods=7), 2),
                        "hol": 0.0})
    m = {"task_name": "t", "id_column": "id", "timestamp_column": "t", "target_columns": ["y"], "freq": "D",
         "horizon": 7, "seasonality": 7, "metric": "MASE", "known_dynamic_columns": ["hol"],
         "past_dynamic_columns": [], "static_columns": [], "quantile_levels": [], "history_end": "2025-04-30",
         "validation": {"cutoffs": ["2025-04-09", "2025-04-16", "2025-04-23"], "why": "last 3 horizons"}}
    for k, v in over.items():
        if k == "hist":
            hist = v(hist)
        elif k == "fut":
            fut = v(fut)
        else:
            m[k] = v
    hist.to_csv(d / "history.csv", index=False)
    if fut is not None:
        fut.to_csv(d / "future.csv", index=False)
    (d / "task.json").write_text(json.dumps(m))
    return check(d)


def test_good(tmp_path):
    assert make(tmp_path) == ([], [])


@pytest.mark.parametrize("over, words", [
    ({"validation": {"cutoffs": ["2025-04-28"]}}, "after history_end"),
    ({"validation": {"cutoffs": []}}, "cutoffs is empty"),
    ({"seasonality": 200}, "half the median series length"),
    ({"hist": lambda h: h.assign(hol=np.where(h.index % 30 == 0, "New Year", "0"))}, "text, not numbers"),
    ({"fut": lambda f: None}, "need data/future.csv"),
    ({"fut": lambda f: f.iloc[:10]}, "for 7 steps after history_end"),
    ({"history_end": "2025-04-01"}, "rows after history_end"),
    ({"metric": "MAPE"}, "metric 'MAPE' unknown"),
    ({"hist": lambda h: pd.concat([h, h.iloc[:1]])}, "repeated (id, timestamp)"),
])
def test_broken(tmp_path, over, words):
    err, _ = make(tmp_path, **over)
    assert any(words in e for e in err), err


def test_warns_unusual_season(tmp_path):
    assert any("unusual" in w for w in make(tmp_path, seasonality=10)[1])
