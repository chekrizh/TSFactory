"""The champion when no result beats the best simple baseline (tsf report): that baseline's forecast, as validate.py
scores it. The contract, as kit/forecast.py's: `python <this file> WINDOW_DIR` reads past.csv, future.csv and task.json
in WINDOW_DIR and writes WINDOW_DIR/forecast.csv (id, timestamp, one column per target; the same values in the
`<target>|<q>` quantile columns when the task has quantile levels)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # baselines.py beside this file
from baselines import simple_forecasts

NAME = "seasonal_naive"  # tsf report writes the baseline's name here
wd = Path(sys.argv[1])
meta = json.loads((wd / "task.json").read_text())
idc, tsc, h, s = meta["id_column"], meta["timestamp_column"], meta["horizon"], max(1, meta["seasonality"])
past = pd.read_csv(wd / "past.csv", parse_dates=[tsc]).astype({idc: str}).sort_values([idc, tsc], kind="stable")
fut = pd.read_csv(wd / "future.csv", parse_dates=[tsc]).astype({idc: str}).sort_values([idc, tsc], kind="stable")
fut = fut.reset_index(drop=True)
hist = dict(tuple(past.groupby(idc, sort=False)))
out = fut[[idc, tsc]].copy()
for t in meta["target_columns"]:
    col = np.empty(len(fut))
    for i, idx in fut.groupby(idc, sort=False).indices.items():
        col[idx] = simple_forecasts(hist[i][t].to_numpy(float), max(len(idx), h), s)[NAME][:len(idx)]
    out[t] = col
    for q in meta.get("quantile_levels") or []:
        out[f"{t}|{q}"] = col
out.to_csv(wd / "forecast.csv", index=False)
