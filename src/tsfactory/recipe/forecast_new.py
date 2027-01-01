"""Forecast on fresh raw data with a finished task: the task's prep.py turns the raw files into the same format (same
encodings, holidays for the new future dates), the passport is checked, then forecast.py with the champion's recipe
forecasts the horizon after the new history_end. `tsf forecast` runs it in the shared environment.

Usage (from the task folder): python kit/forecast_new.py NEW_RAW_DIR OUT_DIR [RECIPE]   (RECIPE: champion/recipe.yaml)
$FORECAST: a forecasting script to run instead of kit/forecast.py (a champion from a free branch: champion/forecast.py).
OUT_DIR/forecast.csv is the forecast; past.csv, future.csv, task.json next to it are what it was made from."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

if os.environ.get("TSF_ANALYST"):  # the error analysts' shell (errors.agent_block): they read forecasts, run no model
    sys.exit("forecast_new.py does not run in the error analysis: it runs no model. Read the champion's forecasts "
             "(errors/<champion>/pool.csv) and the skill's report (errors/<champion>/fea/) instead.")

import pandas as pd

HERE = Path(__file__).resolve().parent  # kit/
SAME = ["freq", "horizon", "seasonality", "id_column", "timestamp_column", "target_columns", "known_dynamic_columns",
        "past_dynamic_columns", "static_columns", "metric"]


def empty_future(known, fut, hist, kind):
    """Known columns whose empty values in fut (the horizon's rows) stop the forecast; check_passport.py says the same
    at prep. validate.py hands a window's future a known column as the history has it, gaps included, unless it is an
    estimate (as_of, forecast: replaced there). Refused: those, and columns never empty in the history (no validation
    window had such a gap: likely an accident, e.g. a broken join, not an "unknown")."""
    kind = kind or {}
    return [c for c in known if fut[c].isna().any() and (kind.get(c) in ("as_of", "forecast")
                                                         or not hist[c].isna().any())]


def run(*cmd, cwd=None):
    """A step; on failure its own message is already printed: stop with which step it was."""
    r = subprocess.run([str(c) for c in cmd], cwd=cwd)
    if r.returncode:
        sys.exit(f"`{' '.join(str(c) for c in cmd)}` failed (exit {r.returncode}); its output is above")


def inputs(src: Path, out: Path, trained: dict) -> dict:
    """past.csv, future.csv, static.csv, task.json for forecast.py from the freshly prepared task in src."""
    m = json.loads((src / "task.json").read_text())
    if diff := [k for k in SAME if m.get(k) != trained.get(k)]:
        sys.exit(f"the new passport differs from the trained task in {diff}: rebuild the task instead")
    idc, tsc = m["id_column"], m["timestamp_column"]
    shutil.copy(src / "history.csv", out / "past.csv")
    if (src / "static.csv").exists():
        shutil.copy(src / "static.csv", out / "static.csv")
    end, step = pd.Timestamp(m["history_end"]), pd.tseries.frequencies.to_offset(m["freq"])
    ts = [end + k * step for k in range(1, m["horizon"] + 1)]
    ids = pd.read_csv(src / "history.csv", usecols=[idc])[idc].astype(str).unique()
    if (src / "future.csv").exists():
        f = pd.read_csv(src / "future.csv", parse_dates=[tsc])
        f = f[f[tsc].isin(ts)]  # exactly the horizon after history_end, for every series
        n = f.groupby(f[idc].astype(str)).size()
        gaps = [c for c in m["known_dynamic_columns"] if c in f and f[c].isna().any()]
        h = pd.read_csv(src / "history.csv", usecols=lambda c: c in gaps) if gaps else None
        if empty := empty_future(gaps, f, h, m.get("known_dynamic_kind")):
            sys.exit(f"future.csv has empty values in {empty}: supply them in the raw files (rows after the last target)")
        if gaps:  # empty in the history too: validation's windows handed forecast.py such gaps and it filled them;
            # the same here (what a recipe was validated on, it can forecast on)
            print(f"note: future.csv has empty values in {gaps} ({int(f[gaps].isna().sum().sum())} cells), as the "
                  "history does; forecast.py fills them as in validation", file=sys.stderr)
        if short := [i for i in ids if n.get(i, 0) != len(ts)]:
            sys.exit(f"future.csv lacks the {len(ts)} steps after history_end ({end}) for {len(short)} series, "
                     f"e.g. {short[:3]}")
        f.to_csv(out / "future.csv", index=False)
    elif m["known_dynamic_columns"]:
        sys.exit(f"known covariates {m['known_dynamic_columns']} need their values for the forecast period: put them "
                 "in the raw files (prep.py then writes future.csv)")
    else:  # no known covariates: forecast.py still needs the future timestamps
        pd.DataFrame([(i, t) for i in ids for t in ts], columns=[idc, tsc]).to_csv(out / "future.csv", index=False)
    (out / "task.json").write_text(json.dumps({k: v for k, v in m.items() if k != "validation"}, indent=2))
    return m


def series_check(new_ids, trained_ids):
    """The champion was chosen on the trained series: new ones get a forecast nobody validated, missing ones none."""
    new, old = set(new_ids), set(trained_ids)
    if extra := sorted(new - old):
        print(f"warning: {len(extra)} series not in the training data (forecast, but never validated), e.g. "
              f"{extra[:5]}; a renamed series counts as new", file=sys.stderr)
    if gone := sorted(old - new):
        print(f"warning: {len(gone)} training series are not in the new data (no forecast for them), e.g. {gone[:5]}",
              file=sys.stderr)


def main():
    raw, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
    recipe = sys.argv[3] if len(sys.argv) > 3 else "champion/recipe.yaml"
    out.mkdir(parents=True, exist_ok=True)
    trained = json.loads(Path("data/task.json").read_text())
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp) / "work"  # prep.py reads raw/ next to itself, as in the task folder
        work.mkdir()
        shutil.copy("prep.py", work / "prep.py")
        shutil.copytree(raw, work / "raw")
        run(sys.executable, "prep.py", Path(tmp) / "task", cwd=work)
        run(sys.executable, HERE / "check_passport.py", Path(tmp) / "task", ".")
        m = inputs(Path(tmp) / "task", out, trained)
    idc = m["id_column"]
    series_check(pd.read_csv(out / "past.csv", usecols=[idc])[idc].astype(str).unique(),
                 pd.read_csv("data/history.csv", usecols=[idc])[idc].astype(str).unique())
    os.environ["RECIPE"] = recipe if Path(recipe).exists() else ""  # a script champion may have none (a baseline's)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")  # foundation-model weights from the cache training filled
    run(sys.executable, os.environ.get("FORECAST") or HERE / "forecast.py", out)
    fc = pd.read_csv(out / "forecast.csv")
    for c in fc.columns:  # 6 significant digits: the rest is model noise, and 15 decimals read as false precision
        if c not in (idc, m["timestamp_column"]) and pd.api.types.is_float_dtype(fc[c]):
            fc[c] = fc[c].map(lambda v: float(f"{v:.6g}"))
    fc.to_csv(out / "forecast.csv", index=False)
    print(out / "forecast.csv")


if __name__ == "__main__":
    main()
