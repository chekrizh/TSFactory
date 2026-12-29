"""Gate on the data-prep stage: does data/task.json (the task passport) match the data? No LLM.

Exit 0 = training may start; exit 1 = errors, each saying what is wrong and how to fix it (the prep agent gets them).
Warnings are printed and do not block.  Usage: python check_passport.py [DATA_DIR [TASK]] [--prep]   (default: data)
--prep (the prep stage: kit/check_prep.sh, tsf prep): also TASK/PREP.md says how each known column's future arrives.

Passport fields (CONTRACTS.md): task_name, id_column, timestamp_column, target_columns, freq, horizon, seasonality,
metric, known_dynamic_columns, past_dynamic_columns, static_columns, quantile_levels, history_end,
validation (optional): {cutoffs: [...], why: "..."} only when the request fixes the validation windows; else
  kit/validation_windows.py chooses them (settings.yaml validation; default the last 13, one horizon apart), and horizon_groups,
known_future_source: file (data/future.csv, default) | at_forecast_time (the caller supplies it with each forecast),
known_dynamic_kind: {column: deterministic | forecast | as_of} for each known column,
availability: {past column: {lag: k}} (optional: published k steps late),
data/vintages.csv (optional): past issues of as_of and forecast columns (check_vintages),
target_tail_gaps: allowed (optional: some series' target ends before a cut, on purpose).
"""
import json
import re
import sys
from pathlib import Path

import pandas as pd
from pandas.tseries.frequencies import to_offset

REQUIRED = ("task_name", "id_column", "timestamp_column", "target_columns", "freq", "horizon", "seasonality",
            "known_dynamic_columns", "past_dynamic_columns", "static_columns", "history_end")
import validation_windows
from metrics import METRICS, QUANTILE_METRICS, custom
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
    m["_dir"] = d
    return m, hist, []


def check_values(m, hist):
    idc, tsc, step, end = m["id_column"], m["timestamp_column"], to_offset(m["freq"]), pd.Timestamp(m["history_end"])
    err = []
    for k in [m.get("metric") or "MASE"] + list(m.get("extra_metrics") or []):
        if k not in METRICS and not custom(k, str(m["_dir"])):
            err.append(f"metric {k!r} unknown; use one of {', '.join(METRICS)} or define {k}(actual, pred, hist, s) "
                       f"(lower is better) in data/custom_metrics.py")
    for g in (m.get("validation") or {}).get("horizon_groups") or []:
        if not (len(g) == 2 and 1 <= g[0] <= g[1] <= m["horizon"]):
            err.append(f"validation.horizon_groups {g}: each group is [first, last] step, 1 <= first <= last <= horizon")
    if m.get("metric") in QUANTILE_METRICS and not m.get("quantile_levels"):
        err.append(f"metric {m['metric']} scores quantile forecasts: set quantile_levels (e.g. [0.1, 0.5, 0.9])")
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


TASK = Path(".")  # the task folder (its settings.yaml): the data folder's parent, set by check()


def plan(m, hist):
    """The checks' windows validate.py will use (validation_windows.plan), or a ValueError's text."""
    try:
        return validation_windows.plan(TASK, "checks", m, hist)
    except (ValueError, OSError, AttributeError) as e:
        return str(e)


def windows(m, hist):
    """The validation cuts validate.py will use: the passport's, else validation_windows.py's."""
    p = plan(m, hist)
    return [] if isinstance(p, str) else p["cuts"]


def check_windows(m, hist):
    idc, tsc, h = m["id_column"], m["timestamp_column"], int(m["horizon"])
    step, end = to_offset(m["freq"]), pd.Timestamp(m["history_end"])
    p = plan(m, hist)
    if isinstance(p, str):
        return [f"validation windows: {p}"], []
    cuts = p["cuts"]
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
    if p["short"]:
        warn.append(f"validation windows: {p['short']}; fewer windows judge models less surely (settings.yaml "
                    "validation.checks)")
    year = len(pd.date_range(end - pd.DateOffset(years=1), end, freq=step)) - 1
    first = hist[tsc].min()
    if pd.Timestamp(first) > end - year * step:
        warn.append(f"the history covers less than a year ({pd.Timestamp(first).date()} .. {end.date()}): the "
                    "validation windows cannot show how models do in every season")
    return err, warn


def check_forecast_source(d, m):
    """known_forecast_source (optional, {column: naive | archive | actual}, forecast columns only, default naive): what
    validation gives a forecast column for a window's horizon, chosen with the person. archive needs the column in
    data/vintages.csv."""
    src, fc = m.get("known_forecast_source") or {}, [c for c, k in (m.get("known_dynamic_kind") or {}).items()
                                                     if k == "forecast"]
    vint = d / "vintages.csv"
    have = set(pd.read_csv(vint, nrows=0).columns) if vint.exists() else set()
    return [f"known_forecast_source: {c}: " + ("not a forecast known column (known_dynamic_kind)" if c not in fc else
                                               f"{s!r} is not naive, archive or actual" if s not in
                                               ("naive", "archive", "actual") else "archive needs the column in "
                                               "vintages.csv (its past forecasts, each with the date it was issued)")
            for c, s in src.items() if c not in fc or s not in ("naive", "archive", "actual")
            or (s == "archive" and c not in have)]


def check_known_kind(m):
    """Each known column says how its future is known. validate.py gives a validation window the actual future values
    of deterministic columns (calendar, holidays, a price fixed in advance), for forecast columns (the history holds
    what happened, the horizon only someone's forecast of it: weather, a plan, a forward price) their seasonal-naive
    forecast from the cut (or their past issues, vintages.csv), and for as_of columns (known only as of the forecast
    date with no seasonal shape, or read off the target: closed) their value at the cut held flat."""
    kind = m.get("known_dynamic_kind") or {}
    miss = [c for c in m["known_dynamic_columns"] if kind.get(c) not in ("deterministic", "forecast", "as_of")]
    return [f"known_dynamic_kind must say for each known column how its future is known at forecast time: "
            f"deterministic (fixed in advance and never revised: calendar, holidays; or a forecast kept in the history "
            f"as it was issued), forecast (the history holds what happened, the future only someone's forecast of it: "
            f"weather, a plan, a forward price) or as_of (known only as of the forecast date, held there); missing or "
            f"wrong for: {', '.join(miss)}. Validation gives deterministic columns their actual future, forecast "
            f"columns their seasonal-naive forecast from the cut (or vintages.csv), as_of columns their value at the "
            f"cut held flat"] if miss else []


PREP_LINE = re.compile(r"^- known `(?P<c>[^`]+)`: on the horizon: (?P<what>\S.*?); from: (?P<who>\S.*?); "
                       r"kind: (?P<k>[a-z_]+)(?:; source: (?P<s>[a-z]+))?\s*$")


def check_prep_md(m, task):
    """The prep stage writes in PREP.md, per known column, one line saying what will arrive for the horizon's dates at
    forecast time, from whom, and so its kind (and, for a forecast column, its source), e.g.
    - known `temperature`: on the horizon: the weather service's forecast; from: the person; kind: forecast; source: naive
    Only the line's presence and its agreement with task.json are checked, not its meaning."""
    p = Path(task) / "PREP.md"
    lines = {}
    for x in (p.read_text().splitlines() if p.exists() else []):
        if (g := PREP_LINE.match(x.strip())):
            lines[g["c"]] = g
    kind, src, err = m.get("known_dynamic_kind") or {}, m.get("known_forecast_source") or {}, []
    for c in m["known_dynamic_columns"]:
        g = lines.get(c)
        if g is None:
            err.append(f"PREP.md has no line for known column {c}: add \"- known `{c}`: on the horizon: <what will "
                       f"exist for the horizon's dates at forecast time>; from: <who supplies it>; kind: <deterministic | "
                       f"forecast | as_of>\" (a forecast column adds \"; source: <naive | archive | actual>\")")
            continue
        if g["k"] != kind.get(c):
            err.append(f"{c}: PREP.md says kind {g['k']}, task.json {kind.get(c)}: make them agree")
        want = src.get(c, "naive") if kind.get(c) == "forecast" else None
        if g["s"] != want:
            err.append(f"{c}: PREP.md says source {g['s']}, task.json {want}: make them agree (a source only for a "
                       f"forecast column)")
    return err


def check_known_from_target(m, hist):
    """A known column marked deterministic whose history is read off a target (closed = zero sales, a copy of the
    target): validation would give it its actual future, the real outcome, while a real forecast has only a rule's
    guess. Flagged: a column equal to a target, or a 0/1 column that is 1 exactly where a target is 0 (on >= 99% of
    the rows where either holds)."""
    kind, err = m.get("known_dynamic_kind") or {}, []
    for c in m["known_dynamic_columns"]:
        if kind.get(c) != "deterministic" or not pd.api.types.is_numeric_dtype(hist[c]):
            continue
        for t in m["target_columns"]:
            sub = hist[[c, t]].dropna(subset=[t])
            x, y = sub[c].to_numpy(float), sub[t].to_numpy(float)
            same = len(y) and y.std() > 0 and (x == y).mean() >= 0.99
            either = (x == 1) | (y == 0)
            zero = set(pd.unique(x[~pd.isna(x)])) <= {0, 1} and either.any() and \
                ((x == 1) & (y == 0))[either].mean() >= 0.99
            if same or zero:
                err.append(f"known column {c} is marked deterministic but its history is read off the target {t} "
                           f"({'equal to it' if same else '1 exactly where it is 0'}): its future is only a rule's "
                           f"guess, and validation would hand the model the real outcome; mark it as_of in "
                           f"known_dynamic_kind and keep the column as it is (its history explains the target)")
    return err


def check_vintages(d, m):
    """availability: {past column: {lag: k}} (optional: published k steps late),
data/vintages.csv (optional): past issues of as_of columns, so a validation window gets the issue known at its
    cut instead of the value at the cut held flat. Columns: id, timestamp, issued, then as_of columns only."""
    p = d / "vintages.csv"
    if not p.exists():
        return []
    idc, tsc = m["id_column"], m["timestamp_column"]
    try:
        v = pd.read_csv(p, parse_dates=[tsc, "issued"])
    except (OSError, ValueError) as e:
        return [f"vintages.csv cannot be read with columns {idc}, {tsc}, issued ({e})"]
    as_of = {c for c, k in (m.get("known_dynamic_kind") or {}).items() if k in ("as_of", "forecast")}
    other = [c for c in v.columns if c not in (idc, tsc, "issued") and c not in as_of]
    err = [f"vintages.csv: columns {other} are not as_of or forecast known columns; only estimates revised over time have issues"] \
        if other else []
    if (v["issued"] > v[tsc]).any():
        err.append("vintages.csv: some issues are dated after the time they forecast; an issue is made before its time")
    return err


def check_availability(m):
    """availability: {past column: {lag: k}}: the column is published k steps after its time (a monthly statistic out
    mid next month); forecast.py shifts it by k so validation sees what the use will see."""
    err = []
    for c, a in (m.get("availability") or {}).items():
        if c not in m["past_dynamic_columns"]:
            err.append(f"availability: {c!r} is not a past_dynamic_column (known columns are known by definition)")
        elif not (isinstance(a, dict) and isinstance(a.get("lag"), int) and a["lag"] >= 1):
            err.append(f"availability: {c!r} needs {{lag: k}}, k >= 1 whole steps of publication delay")
    return err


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
    # forecast_new.py's own rule, said at prep instead of at the first real forecast: empty future values of a
    # forecast / as_of column, or of one with no gap in its history, stop the forecast
    kind, f = m.get("known_dynamic_kind") or {}, fut[fut[tsc] > end]
    if empty := [c for c in known if f[c].isna().any() and (kind.get(c) in ("as_of", "forecast")
                                                             or not hist[c].isna().any())]:
        return [f"future.csv has empty values in {empty}: the forecast stops on them. Supply them in the raw files "
                f"(rows after the last target), or set known_future_source: at_forecast_time if they come with each "
                f"forecast"]
    return []


def check_tail(m, hist):
    """1.4.3: a series whose target ends before a cut (empty tail) is forecast from its own end; that must be a
    decision (late publication, a store closed), not a prep accident: error unless target_tail_gaps: allowed."""
    if m.get("target_tail_gaps") == "allowed":
        return []
    tsc, idc = m["timestamp_column"], m["id_column"]
    seen = hist.dropna(subset=m["target_columns"], how="all")
    t = pd.to_datetime(seen[tsc])
    bad = []
    for c in windows(m, hist) + [pd.Timestamp(m["history_end"])]:
        last = t[t <= c].groupby(seen.loc[t <= c, idc]).max()
        late = last[last < c]
        if len(late):
            bad.append(f"{c.date()}: {len(late)} series (e.g. {late.index[0]} ends {late.iloc[0].date()})")
    return [f"target ends before the cut for some series ({'; '.join(bad[:3])}): each is forecast from its own end. "
            f"If that is real (late publication, a closed store), set target_tail_gaps: allowed in task.json and say "
            f"why in PREP.md; if prep lost the rows, fix prep.py"] if bad else []


def check(d, task=None, prep=False):
    """(errors, warnings) for the data folder d; the windows by the settings.yaml of `task` (default: d's parent);
    prep: also task/PREP.md's line per known column (check_prep_md)."""
    global TASK
    d = Path(d)
    TASK = Path(task).resolve() if task else d.resolve().parent
    m, hist, err = load(d)
    if err:
        return err, []
    e_s, w_s = check_season(m, hist)
    e_w, w_w = check_windows(m, hist)
    return (check_values(m, hist) + e_s + e_w + check_known_kind(m) + check_forecast_source(d, m) + check_known_from_target(m, hist) + check_vintages(d, m) + check_availability(m) + check_future(d, m, hist) + check_tail(m, hist)
            + (check_prep_md(m, TASK) if prep else []),
            w_s + w_w)


if __name__ == "__main__":
    # check_passport.py [DATA [TASK]]: TASK, the folder whose settings.yaml sets the windows (a fresh prep output lies
    # outside the task); check_passport.py --windows: only the windows of data/ by ./settings.yaml (tsf train)
    if sys.argv[1:2] == ["--windows"]:
        TASK = Path(".").resolve()
        m, hist, errors = load(Path("data"))
        errors, warnings = (errors, []) if errors else check_windows(m, hist)
    else:
        args = [x for x in sys.argv[1:] if x != "--prep"]
        errors, warnings = check(*(args[:2] or ["data"]), prep="--prep" in sys.argv[1:])
    for w in warnings:
        print("warning:", w)
    for e in errors:
        print("ERROR:", e)
    print("passport OK" if not errors else f"passport rejected: {len(errors)} error(s)")
    sys.exit(1 if errors else 0)
