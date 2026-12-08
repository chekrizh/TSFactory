"""Gate on the data-prep stage: does data/task.json (the task passport) match the data? No LLM.

Exit 0 = training may start; exit 1 = errors, each saying what is wrong and how to fix it (the prep agent gets them).
Warnings are printed and do not block.  Usage: python check_passport.py [DATA_DIR]   (default: data)

Passport fields (CONTRACTS.md): task_name, id_column, timestamp_column, target_columns, freq, horizon, seasonality,
metric, known_dynamic_columns, past_dynamic_columns, static_columns, quantile_levels, history_end,
validation: {cutoffs: [last timestamp of each window's past, ...], why: "..."},
known_future_source: file (data/future.csv, default) | at_forecast_time (the caller supplies it with each forecast).
"""
import json
import sys
from pathlib import Path

import pandas as pd
from pandas.tseries.frequencies import to_offset

REQUIRED = ("task_name", "id_column", "timestamp_column", "target_columns", "freq", "horizon", "seasonality",
            "known_dynamic_columns", "past_dynamic_columns", "static_columns", "history_end", "validation")
METRICS = ("MASE", "RMSSE", "MAE", "RMSE", "WAPE", "MAPE", "sMAPE", "WQL")
USUAL_SEASON = {"h": (24, 168), "D": (7, 365), "B": (5,), "W": (52,), "M": (12,), "Q": (4,), "Y": (1,), "min": (60, 1440)}


def load(d):
    """(passport, history, errors): stops at the first error that makes the other checks meaningless."""
    try:
        m = json.loads((d / "task.json").read_text())
    except (OSError, ValueError) as e:
        return None, None, [f"task.json cannot be read ({e}); write it as JSON in {d}"]
    miss = [k for k in REQUIRED if k not in m]
    if miss:
        return None, None, [f"task.json lacks {', '.join(miss)}"]
    try:
        hist = pd.read_csv(d / "history.csv")
    except OSError as e:
        return None, None, [f"history.csv cannot be read ({e})"]
    cols = [m["id_column"], m["timestamp_column"]] + m["target_columns"] + m["known_dynamic_columns"] + m["past_dynamic_columns"]
    absent = [c for c in cols if c not in hist.columns]
    if absent:
        return None, None, [f"history.csv lacks columns named in task.json: {', '.join(absent)}"]
    try:
        hist[m["timestamp_column"]] = pd.to_datetime(hist[m["timestamp_column"]])
        to_offset(m["freq"])
        pd.Timestamp(m["history_end"])
    except (ValueError, TypeError) as e:
        return None, None, [f"timestamps, freq or history_end do not parse ({e}); use ISO dates and a pandas frequency"]
    hist[m["id_column"]] = hist[m["id_column"]].astype(str)
    return m, hist, []


def check_values(m, hist):
    idc, tsc, step, end = m["id_column"], m["timestamp_column"], to_offset(m["freq"]), pd.Timestamp(m["history_end"])
    err = []
    if (m.get("metric") or "MASE") not in METRICS:
        err.append(f"metric {m['metric']!r} unknown; use one of {', '.join(METRICS)}")
    if m.get("metric") == "WQL" and not m.get("quantile_levels"):
        err.append("metric WQL scores quantile forecasts: set quantile_levels (e.g. [0.1, 0.5, 0.9])")
    num = m["target_columns"] + m["known_dynamic_columns"] + m["past_dynamic_columns"]
    text = [c for c in num if not pd.api.types.is_numeric_dtype(hist[c])]
    if text:
        err.append(f"columns hold text, not numbers: {', '.join(text)}; encode them (e.g. holiday name -> 0/1 or a "
                   f"code) in history.csv and future.csv")
    if hist.duplicated([idc, tsc]).any():
        err.append("history.csv has repeated (id, timestamp) rows; keep one row per series and time")
    off = [i for i, g in hist.groupby(idc) if not g[tsc].isin(pd.date_range(g[tsc].min(), g[tsc].max(), freq=step)).all()]
    if off:
        err.append(f"{len(off)} series have timestamps off the {m['freq']} grid (e.g. {off[:3]}); resample or fix freq")
    if hist[tsc].max() > end:
        err.append(f"history.csv has rows after history_end {end}; history_end must be the last timestamp of the data")
    return err


def check_season(m, hist):
    s, lens, step = int(m["seasonality"]), hist.groupby(m["id_column"]).size(), to_offset(m["freq"])
    err = [] if 1 <= s <= lens.median() / 2 else [
        f"seasonality {s} must be between 1 and half the median series length ({lens.median():.0f} points)"]
    usual = next((v for k, v in USUAL_SEASON.items() if step.rule_code.startswith(k)), ())
    warn = [f"seasonality {s} is unusual for freq {m['freq']} (usually {usual}); say why in PREP.md"] if usual and s not in usual else []
    return err, warn


def check_windows(m, hist):
    idc, tsc, h = m["id_column"], m["timestamp_column"], int(m["horizon"])
    step, end = to_offset(m["freq"]), pd.Timestamp(m["history_end"])
    cuts = (m["validation"] or {}).get("cutoffs") or []
    if not cuts:
        return ["validation.cutoffs is empty; list the last timestamp of each window's past (3-5 windows)"], []
    err, in_any = [], set()
    for c in map(pd.Timestamp, cuts):
        stop = c + h * step
        if stop > end:
            err.append(f"validation window after {c} ends at {stop}, after history_end {end}; move it earlier")
            continue
        fut = hist[(hist[tsc] > c) & (hist[tsc] <= stop)].groupby(idc).size()
        full = set(fut[fut == h].index)
        if not full:
            err.append(f"validation window after {c}: no series has all {h} future points; move or drop it")
        in_any |= full
    n = hist[idc].nunique() - len(in_any)
    warn = [f"{n} series are in no validation window (too short or gaps); they still get forecasts but are not "
            f"validated"] if n else []
    return err, warn


def check_future(d, m, hist):
    known = m["known_dynamic_columns"]
    if not known or m.get("known_future_source", "file") != "file":
        return []
    idc, tsc, h, end = m["id_column"], m["timestamp_column"], int(m["horizon"]), pd.Timestamp(m["history_end"])
    try:
        fut = pd.read_csv(d / "future.csv", parse_dates=[tsc])
    except (OSError, ValueError) as e:
        return [f"known covariates {', '.join(known)} need data/future.csv for the {h} steps after history_end ({e}); "
                f"or set known_future_source: at_forecast_time, or move them to past_dynamic_columns"]
    lack = [c for c in known + [idc] if c not in fut.columns]
    n = fut[fut[tsc] > end].groupby(fut[idc].astype(str)).size() if idc in fut.columns else pd.Series(dtype=int)
    short = [i for i in hist[idc].unique() if n.get(i, 0) < h]
    if lack or short:
        return [f"future.csv must hold {', '.join(known)} for {h} steps after history_end for every series "
                f"(missing columns {lack}, series short of {h} steps: {len(short)}); or move the column to "
                f"past_dynamic_columns"]
    return []


def check(d):
    """(errors, warnings) for the data folder d."""
    d = Path(d)
    m, hist, err = load(d)
    if err:
        return err, []
    e_s, w_s = check_season(m, hist)
    e_w, w_w = check_windows(m, hist)
    return check_values(m, hist) + e_s + e_w + check_future(d, m, hist), w_s + w_w


if __name__ == "__main__":
    errors, warnings = check(sys.argv[1] if len(sys.argv) > 1 else "data")
    for w in warnings:
        print("warning:", w)
    for e in errors:
        print("ERROR:", e)
    print("passport OK" if not errors else f"passport rejected: {len(errors)} error(s)")
    sys.exit(1 if errors else 0)
