"""Zero run: score every out-of-the-box model of one family (zero_models.yaml) on the task's validation windows.

Runs before the agent's branch for that family, with no agent: deterministic code, fixed seeds.
Usage: python kit/zero_run.py FAMILY   (from the task folder)
       python kit/zero_run.py --custom   (the custom baseline, custom_baseline/forecast.py: custom())
  Models go in zero_models.yaml order, each on all windows and to the end: no time limit, because this table is run
  once per task, costs no agent, and a model cut for time would silently drop out of it (the time of a model's first
  window includes downloading and loading its weights, so it says little about the rest). A model whose every forecast
  was the fallback (history too short for it) gets no score. A foundation model first gets its context
  (context_for: one-window probes, settings.yaml foundation_context); RESULTS.md says each one's and why.
Writes zero/FAMILY/: RESULTS.md (the table the branch's agent reads), results.json, recipes/<model>.yaml,
runs/<model>.json (validate.py's valid_results.json), runs/<model>.pool.csv (its forecasts, for kit/pool.py),
logs/<model>.txt; and recipes/FAMILY.yaml = the best model's
recipe, the branch's starting point (the family's first model when none was scored: `tsf train` then runs the
family's zero run again rather than start a branch from an unscored recipe).
  results.json is written last, once every model is done: tsf, pool.py and D-wabi read it as "the family is done".
  Until then progress.json (rows so far, done k of n zero_models.yaml entries) and RESULTS.md marked "In progress"
  keep the finished models of a run that stops part way; it is not done, and a restart runs every model again."""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

if os.environ.get("TSF_ANALYST"):  # the error analysts' shell (errors.agent_block): they read forecasts, run no model
    sys.exit("zero_run.py does not run in the error analysis: it runs no model. Read the champion's forecasts "
             "(errors/<champion>/pool.csv) and the skill's report (errors/<champion>/fea/) instead.")

import pandas as pd
import settings
import yaml
from pandas.tseries.frequencies import to_offset
from pandas.tseries.offsets import Tick

HERE = Path(__file__).resolve().parent  # kit/: the tool's own files
ROOT = Path.cwd()  # the task folder: kit scripts run from it (tsf, AutoHelix's checks)
# DARTS_REFERENCE.md, foundation table. TimesFM2p5Model: 128 is its short (point) head; past 128 steps the long head's
# (1024, use_longer_projection_head) error doubles, while Darts' steps of 128 forecast longer horizons with the short
# head (MASE 15-21% lower at horizon 168, two hourly tasks, 12.2026); the long head only for quantiles (output_length)
OCL_MAX = {"TiRex2Model": 320, "Chronos2Model": 1024, "TimesFM2p5Model": 128}


def numbers(v, H, S, L):
    """Placeholders of zero_models.yaml -> the task's numbers."""
    if isinstance(v, str) and re.fullmatch(r"[HSL](\+[HSL])*", v):
        return sum({"H": H, "S": S, "L": L}[x] for x in v.split("+"))
    if isinstance(v, list):
        return [numbers(x, H, S, L) for x in v]
    if isinstance(v, dict):
        return {k: numbers(x, H, S, L) for k, x in v.items()}
    return v


# Models that take no future covariates, so no calendar (checked in darts 0.48): TimesFM2p5Model and PatchTSTFMModel
# (supports_future_covariates False), NHiTSModel, NBEATSModel, TCNModel, TransformerModel (past covariates only),
# NeuralForecastModel (PatchTST: no future exogenous), Toto2Model (foundation_models.py: no covariates yet). The others
# of zero_models.yaml take them.
NO_FUTURE = {"TimesFM2p5Model", "PatchTSTFMModel", "Toto2Model", "NHiTSModel", "NBEATSModel", "TCNModel", "TransformerModel",
             "NeuralForecastModel"}


def output_length(cls, p, patch):
    """output_chunk_length in place: the model's maximum per step, whole patches, the long TimesFM-2.5 head for quantiles."""
    if cls == "TimesFM2p5Model" and "likelihood" in p and p["output_chunk_length"] > OCL_MAX[cls]:
        # quantiles come from the head in one pass (forecast.py, predict_likelihood_parameters: n <= output_chunk_length),
        # which the short head's steps of 128 cannot give: the long head (up to 1024) forecasts the whole horizon
        p["use_longer_projection_head"] = True
        p["output_chunk_length"] = min(p["output_chunk_length"], 1024)
    elif cls in OCL_MAX:  # longer horizons: the model forecasts in several steps of its maximum
        p["output_chunk_length"] = min(p["output_chunk_length"], OCL_MAX[cls])
    if patch:  # zero_models.yaml: the forecast fills whole patches, so it starts on a patch boundary; cut to H on predict
        p["output_chunk_length"] = -(-p["output_chunk_length"] // patch) * patch


def recipe_for(entry, base, meta, family=None):
    H, S = meta["horizon"], max(1, meta["seasonality"])
    m = numbers(entry["model"], H, S, max(5 * H, 2 * S))
    p = m.setdefault("params", {})
    enc = calendar(meta["freq"]) if family in ("trees", "foundation", "neural") and meta.get("freq") else None
    if enc and m["class"] not in NO_FUTURE:
        p.setdefault("add_encoders", enc)
    if "lags" in p:  # trees: covariates enter only through their lags; known covariates (calendar too) over a window
        if meta.get("known_dynamic_columns") or "add_encoders" in p:
            k = min(S, H, 7)
            p.setdefault("lags_future_covariates", list(range(-k, k + 1)))
        if meta.get("past_dynamic_columns"):
            p.setdefault("lags_past_covariates", p["lags"])
        if meta.get("static_columns"):  # static.csv
            base = {**base, "covariates": {**(base.get("covariates") or {}), "static": True}}
        if not base.get("target"):  # trees cannot carry a shifted level: learn each series relative to its recent level
            base = {**base, "target": [{"level_scale": {}}]}
    if family == "foundation" and meta.get("quantile_levels") and entry.get("quantiles"):  # zero_models.yaml
        p.setdefault("likelihood", {"class": "QuantileRegression", "params": {"quantiles": entry["quantiles"]}})
    output_length(m["class"], p, entry.get("patch"))
    if family == "neural":  # torch nets learn from inputs of order 1: a raw target (prices in the thousands) gives a
        return {**base, "target": [{"darts": {"class": "Scaler"}}], "model": m}  # forecast near zero (MAPE ~100)
    return {**base, "model": m}


def calendar(freq):
    """Darts add_encoders (future covariates, scaled) with the datetime attributes the frequency can hold, plus sin/cos
    of the main seasons: sub-daily hour, dayofweek; daily dayofweek, day, month, week; weekly week, month; monthly
    month; quarterly quarter; yearly none (None)."""
    off = to_offset(freq)
    if isinstance(off, Tick):
        per_day = 86400e9 / off.nanos
    else:  # months, weeks, business days: count steps over 20 years
        ts = pd.date_range("2001-01-01", "2020-12-31", freq=off)
        per_day = (len(ts) - 1) / (ts[-1] - ts[0]).days
    for least, attrs, cyclic in ((1.01, ["hour", "dayofweek"], ["hour", "dayofweek"]),
                                 (0.4, ["dayofweek", "day", "month", "week"], ["dayofweek", "month"]),
                                 (0.1, ["week", "month"], ["month"]), (0.02, ["month"], ["month"]),
                                 (0.008, ["quarter"], [])):
        if per_day > least:
            enc = {"datetime_attribute": {"future": attrs}}
            if cyclic:
                enc["cyclic"] = {"future": cyclic}
            return {**enc, "transformer": {"class": "Scaler"}}
    return None


def known_bounds(out, best, meta, chosen):
    """Forecast columns: the zero run's scores gave them their known_forecast_source (task.json, default naive); with
    settings.yaml known_bounds: true, the best model again with the other bound, so both are reported: naive (a poor
    forecast of them) and actual (a perfect one). The choice stays on the task's own source."""
    fcols = [c for c, k in (meta.get("known_dynamic_kind") or {}).items() if k == "forecast"]
    if not (best and fcols and chosen.get("known_bounds")):
        return None
    src = {c: (meta.get("known_forecast_source") or {}).get(c, "naive") for c in fcols}
    other = "naive" if "actual" in src.values() else "actual"
    st, _ = run((out / "recipes" / f"{best}.yaml").relative_to(ROOT), out / "logs" / f"{best}-known-{other}.txt",
                {"TSF_KNOWN_FUTURE": other})
    return {"model": best, "source": src, "other": other, "status": st, "score": json.loads(
        (ROOT / "output/valid_results.json").read_text())["valid_score"] if st == "ok" else None}


SHORT = 512  # the short context: every foundation model's input_chunk_length [16, 512] in zero_models.yaml
TESTED = 8192  # the cap of a model that states no limit (zero_models.yaml context); long has none for it
STEPS = (8192, 4096, 2048, SHORT)  # the ladder down when a model refuses a context or fails at it (memory), below the
# model's own cap (15360 -> 8192 -> ...)
WITH_HORIZON = {"TimesFM2p5Model", "PatchTSTFMModel"}  # their limit holds context + horizon (DARTS_REFERENCE.md)


def longest_series(meta):
    """Points of the longest series in data/history.csv: the most history a model can see at forecast time."""
    h = pd.read_csv(ROOT / "data/history.csv", usecols=[meta["id_column"], meta["timestamp_column"]])
    return int(h.groupby(meta["id_column"]).size().max()) if len(h) else 0


def with_context(recipe, n):
    """The recipe with input_chunk_length [16, n] (n = SHORT: the recipe as it is)."""
    p = recipe["model"]["params"]
    if n == p["input_chunk_length"][1]:
        return recipe
    return {**recipe, "model": {**recipe["model"], "params": {**p, "input_chunk_length": [p["input_chunk_length"][0], n]}}}


def context_target(entry, recipe, mode, longest):
    """(context to try, why): min(model limit (TESTED when it states none, unless long), longest series)."""
    cap = entry.get("context")
    if cap and recipe["model"]["class"] in WITH_HORIZON:
        cap -= int(recipe["model"]["params"].get("output_chunk_length") or 0)
    limits = [(longest, f"the longest series has {longest} points")]
    if cap:
        limits.append((cap, f"the model's limit is {cap}"))
    elif mode != "long":
        limits.append((TESTED, f"{TESTED} is the longest tested (foundation_context: long goes up to the model's "
                               "limit)"))
    return min(limits, key=lambda x: x[0])


def context_for(name, entry, recipe, chosen, longest, probe):
    """How much history this foundation model sees: (context, why, candidates left below it for a failed full run).
    probe(recipe, label) -> (status, seconds of forecast.py on one window, the last: its series are the longest).
    settings.yaml foundation_context: short 512; auto the longest that runs and costs at most foundation_context_cost x
    512 or foundation_context_cheap_seconds more on one window (down the ladder, then 512); long without that limit and
    up to the model's own; choose as long, and the caller scores both on every window."""
    mode = chosen.get("foundation_context") or "auto"
    if mode not in settings.CONTEXTS:
        sys.exit(f"settings.yaml foundation_context: {mode!r} is not one of {', '.join(settings.CONTEXTS)}")
    if mode == "short":
        return SHORT, "foundation_context: short in settings.yaml", []
    n, why = context_target(entry, recipe, mode, longest)
    if n <= SHORT:
        return SHORT, f"{why} (at most {SHORT}: nothing to gain from a longer context)", []
    ladder = [n] + [s for s in STEPS if s < n]
    base = None
    if mode == "auto":
        st, base = probe(recipe, SHORT)
        base = max(base or 0.0, 0.1)  # forecast_seconds is rounded to 0.1 s
        if st != "ok":  # it fails short too: the full run says why
            return SHORT, f"it failed on one window at {SHORT} ({st})", []
    failed, costly = [], []
    for i, c in enumerate(ladder[:-1]):
        st, sec = probe(with_context(recipe, c), c)
        if st != "ok":
            failed.append(f"{c} failed ({st[8:120]})")
            continue
        said = why if c == n else "; ".join(failed + costly)
        if base is not None:
            k = float(chosen.get("foundation_context_cost") or 4)
            cheap = chosen.get("foundation_context_cheap_seconds")
            cheap = 60.0 if cheap is None else float(cheap)  # 0: the ratio alone decides
            if sec > k * base and sec - base > cheap and sec <= 2 * k * base:  # near the limit: the first probe
                sec = min(sec, probe(with_context(recipe, c), c)[1] or sec)  # may include a download or a cold cache
            if sec > k * base and sec - base > cheap:
                costly.append(f"{c} takes {sec / base:.1f}x as long as {SHORT} on this machine (one window: "
                              f"{sec:.0f} s against {base:.0f} s; limit {k:g}x or {cheap:g} s more)")
                continue
        return c, said, ladder[i + 1:]
    if costly:
        return SHORT, "; ".join(failed + costly) + (" (foundation_context_cost, foundation_context_cheap_seconds; "
                                                     "foundation_context: long keeps the longest)"), []
    return SHORT, "; ".join(failed), []


def run(recipe, log, env=None, pool=None, args=()):
    """validate.py on all windows with this recipe (env: extra variables; args: validate.py's, e.g. --windows 1);
    returns (status, seconds). Its forecasts go to `pool` (default: runs/<recipe name>.pool.csv beside the recipe's
    folder)."""
    t0 = time.time()
    with open(log, "w") as f:
        p = subprocess.run([sys.executable, str(HERE / "validate.py"), *args], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT,
                           env={**os.environ, "RECIPE": str(recipe), "AUTOHELIX_PREVIOUS": "/nonexistent",
                                "AUTOHELIX_CALL": "zero_run", **(env or {})})
    if p.returncode:
        lines = [x.strip() for x in Path(log).read_text().splitlines() if x.strip()]
        why = [x for x in lines if re.match(r"[\w.]*(Error|Exception)\b", x)] or lines or ["?"]  # the error line
        return f"failed: {why[-1][:200]}", time.time() - t0
    shutil.copy(ROOT / "output/pool.csv", pool or (ROOT / recipe).parent.parent / "runs" / f"{Path(recipe).stem}.pool.csv")
    return "ok", time.time() - t0


def score(out, name, recipe):
    """recipe as zero/FAMILY/recipes/<name>.yaml on all windows: its table row (+ res: valid_results.json when ok)."""
    rp = out / "recipes" / f"{name}.yaml"
    rp.write_text(yaml.safe_dump(recipe, sort_keys=False))
    row = {"model": name, "class": recipe["model"]["class"], "status": "", "score": None, "spread": None,
           "minutes": None}
    st, t1 = run(rp.relative_to(ROOT), out / "logs" / f"{name}.txt")
    row["status"], row["minutes"] = st, round(t1 / 60, 1)
    if st == "ok":
        res = json.loads((ROOT / "output/valid_results.json").read_text())
        shutil.copy(ROOT / "output/valid_results.json", out / "runs" / f"{name}.json")
        row["res"] = res
        fb = res.get("fallback_share", 0.0)
        if fb >= 1:  # every forecast came from the fallback: the model never forecast (history too short for it)
            row["status"] = "no forecast of its own: every series got the fallback (history too short?)"
        else:
            row.update(score=res["valid_score"], spread=res["spread_over_windows"], fallback_share=fb)
            if fb:
                row["status"] = f"ok; {fb:.0%} of forecasts are the fallback (seasonal naive), not the model"
    return row


def prober(out, name):
    """probe(recipe, label) for context_for: validate.py --windows 1 (the last window) with the recipe in
    zero/foundation/probes/ (not a pool member); (status, forecast.py seconds or None)."""
    d, n = out / "probes", [0]

    def probe(recipe, label):
        d.mkdir(exist_ok=True)
        n[0] += 1
        stem = f"{name}-context-{label}-{n[0]}"
        rp = d / f"{stem}.yaml"
        rp.write_text(yaml.safe_dump(recipe, sort_keys=False))
        st, _ = run(rp.relative_to(ROOT), out / "logs" / f"{stem}.txt", pool=d / f"{stem}.pool.csv",
                    args=("--windows", "1"))
        sec = json.loads((ROOT / "output/valid_results.json").read_text())["forecast_seconds"] if st == "ok" else None
        print(f"foundation {name}: context {label} on one window: {st}" + (f", {sec} s" if sec is not None else ""),
              flush=True)
        return st, sec
    return probe


def rename_run(out, old, new):
    """A scored model's files (recipe, valid_results, forecasts, log) under another name."""
    for sub, ext in (("recipes", ".yaml"), ("runs", ".json"), ("runs", ".pool.csv"), ("logs", ".txt")):
        if (out / sub / f"{old}{ext}").exists():
            (out / sub / f"{old}{ext}").replace(out / sub / f"{new}{ext}")


def score_foundation(out, name, entry, recipe, chosen, longest, probe=None):
    """A foundation model's row at its context (context_for): a full run that fails at a long context (the windows
    side by side need more memory than one) goes down the ladder. choose: 512 as well, on every window; the better
    score keeps the model's name, the other is <name>-context-<N> (a pool member like any scored recipe)."""
    n, why, below = context_for(name, entry, recipe, chosen, longest, probe or prober(out, name))
    row = score(out, name, with_context(recipe, n))
    while row["status"].startswith("failed") and below:
        why = f"{n} failed on all windows ({row['status'][8:120]})"
        n, below = below[0], below[1:]
        row = score(out, name, with_context(recipe, n))
    if chosen.get("foundation_context") == "choose" and n > SHORT and row["score"] is not None:
        short = score(out, f"{name}-context-{SHORT}", recipe)
        if short["score"] is not None and short["score"] <= row["score"]:
            rename_run(out, name, f"{name}-context-{n}")
            rename_run(out, f"{name}-context-{SHORT}", name)
            why = f"foundation_context: choose, {SHORT} scores {short['score']}, {n} scores {row['score']}"
            row, n = {**short, "model": name}, SHORT
        else:
            why = (f"foundation_context: choose, {n} scores {row['score']}, {SHORT} scores {short['score']}"
                   f" ({why})")
    row.update(context=n, context_why=why)
    return row


def pick_way(one, groups):
    """horizon_models for the family's lag models from its first lag model run both ways: groups (one model per group
    of steps, ~log2(horizon) models) when it scores lower than one model for the whole horizon, else one (cheaper;
    also when neither scored). On 4 fev tasks (LightGBM, 12.2025) the better way differed by task. The other lag
    models of the family take it: one setting per task, chosen on the validation windows."""
    better = groups["score"] is not None and (one["score"] is None or groups["score"] < one["score"])
    return ("groups" if better else "one"), {"model": one["model"], "one": one["score"], "groups": groups["score"]}


NEAR = 0.05  # ponytail: a fixed relative gap; a per-window noise rule would replace it
PLACES = 3


def near_tie(rows):
    """The leaders within NEAR of the best score (at most PLACES, best first), or [] when the best stands alone. On fev
    tasks two models less than 5% apart get the same winner from the last 5 and the last 13 windows only 60-70% of the
    time: their order is within noise, and a runner-up may be the easier one to improve."""
    done = sorted([r for r in rows if r["score"] is not None], key=lambda r: r["score"])
    if len(done) < 2 or not done[0]["score"]:
        return []
    b = done[0]["score"]
    close = [r["model"] for r in done[:PLACES] if (r["score"] - b) / abs(b) <= NEAR]
    return close if len(close) > 1 else []


def write_table(out, res):
    """RESULTS.md, the table the branch's agent reads, from results.json's content."""
    fam, n_win, base, best, metric = res["family"], res["windows"], res["simple_baselines"], res["best"], res["metric"]
    rows = sorted(res["models"], key=lambda r: (r["score"] is None, r["score"] or 0))
    md = [f"# Zero run: {fam}", "",
          (f"Every {fam} model with library defaults (zero_models.yaml), scored by validate.py on the same "
           f"{n_win} validation windows as the checks after your iterations"
           + (f" (the first one's past ends {plan['cuts'][0][:10]}, the last one ends at the history's end)"
              if (plan := res.get("window_plan")) else "") + f"; {metric}, lower is better."),
          (f"Your recipe file starts as the best of them: {best}." if best else
           f"None was scored (see the status column); your recipe file starts as {res['start']}, not yet scored."),
          f"Recipes: zero/{fam}/recipes/; full validate.py output: zero/{fam}/runs/.", ""]
    if tie := res.get("near_tie"):
        md += [(f"Near tie: " + ", ".join(f"{i}. {m}" for i, m in enumerate(tie, 1)) + f" are within {NEAR:.0%} of "
                f"the best score. At this distance the order is within noise: these places are not a ranking, and "
                f"starting from any of them is as justified as from {best} (one may be easier to improve)."), ""]
    off = res.get("covariates_off")
    if off:
        md += [f"Covariates off: {off['model']} without the task's past and future covariates (calendar kept) scores "
               + (f"{off['score']} (with them: {next(r['score'] for r in rows if r['model'] == off['model'])})."
                  if off["score"] is not None else f"nothing ({off['status']})."), ""]
    cal = res.get("calendar")
    if cal:
        md += [f"Calendar off: {cal['model']} without the calendar covariates (add_encoders) scores "
               + (f"{cal['score']} (with them: {next(r['score'] for r in rows if r['model'] == cal['model'])})."
                  if cal["score"] is not None else f"nothing ({cal['status']}).")
               + " The recipe starts with them.", ""]
    lvl = res.get("level")
    if lvl:
        md += [f"Level off: {lvl['model']} without the target step level_scale scores "
               + (f"{lvl['score']} (with it: {next(r['score'] for r in rows if r['model'] == lvl['model'])})."
                  if lvl["score"] is not None else f"nothing ({lvl['status']}).") + " The recipe starts with it.", ""]
    kb = res.get("known_bounds")
    if kb:
        said = {"naive": "their seasonal-naive forecast from each window's cut (a poor forecast of them, the lower bound)",
                "archive": "their past forecasts issued by each window's cut (data/vintages.csv)",
                "actual": "their actual future (a perfect forecast of them, the upper bound; a real forecast is never "
                          "this good, so these scores are optimistic)"}
        md += [("Known forecast columns (someone's forecast at forecast time), known_forecast_source in task.json: "
                + "; ".join(f"{c}: {s_}" for c, s_ in kb["source"].items()) + ". Every score above, and the choice of "
                "the best model, gave them " + "; ".join(sorted({said[s_] for s_ in kb["source"].values()})) + ". With "
                + said[kb["other"]] + f" {kb['model']} scores "
                + (f"{kb['score']} (above: {next(r['score'] for r in rows if r['model'] == kb['model'])})."
                   if kb["score"] is not None else f"nothing ({kb['status']}).")), ""]
    hm = res.get("horizon_models_probe")
    if hm:
        md += [(f"Horizon models: {hm['model']} as one model for the whole horizon scores {hm['one']}, as one model "
                f"per group of steps (1, 2-3, 4-7, ...) {hm['groups']}; the family's lag models use "
                f"horizon_models: {hm['way']}, and so does your recipe (kit/MENU.md)."), ""]
    if base:
        md += ["Simple baselines: " + ", ".join(f"{k} {v:.4f}" for k, v in base.items() if k != "metric"), ""]
    ctx = [r for r in rows if r.get("context")]
    if ctx:  # foundation models: how much history each one sees, and why (context_for)
        md += ["Context (how much history each model sees; settings.yaml foundation_context, kit/MENU.md):"]
        md += [f"- {r['model']}: context {r['context']}, because {r['context_why']}" for r in ctx] + [""]
    (out / "RESULTS.md").write_text("\n".join(md + table(rows, metric)) + "\n")


def table(rows, metric):
    """The models' rows of RESULTS.md, in the given order."""
    return [f"| model | class | {metric} | spread over windows | minutes (clock) | status |", "|---|---|---|---|---|---|"] + [
        f"| {r['model']} | {r['class']} | {'' if r['score'] is None else r['score']} | "
        f"{'' if r['spread'] is None else r['spread']} | {r['minutes']} | {r['status']} |" for r in rows]


def progress(out, family, rows, done, of, n_win, metric):
    """After each model: progress.json and RESULTS.md, "In progress: done of of", so a run stopped part way keeps
    its finished models' table. No results.json: the family is not done, so no best model, pool or D-wabi members."""
    (out / "progress.json").write_text(json.dumps({"family": family, "done": done, "of": of, "models": rows},
                                                  indent=2) + "\n")
    rows = sorted(rows, key=lambda r: (r["score"] is None, r["score"] or 0))  # as write_table
    md = [f"# Zero run: {family}", "",
          f"In progress: {done} of {of} models done (zero_models.yaml). Not done until all are: no best model yet, "
          f"and a restart runs every model again. {metric}, lower is better" + (f", on {n_win} validation windows."
                                                                                if n_win else "."), ""]
    (out / "RESULTS.md").write_text("\n".join(md + table(rows, metric)) + "\n")


def custom():
    """The custom baseline (custom_baseline/forecast.py, put there by `tsf custom-baseline`) on all windows, as a
    family's zero run of one model, custom_baseline: zero/custom_baseline/ (results.json, RESULTS.md,
    runs/custom_baseline.json and .pool.csv for kit/pool.py, logs/). With custom_baseline/source.json (an earlier task's
    champion) also whether it reproduces that task's score: comparable only on the same windows and metric."""
    out, name = ROOT / "zero" / "custom_baseline", "custom_baseline"
    shutil.rmtree(out, ignore_errors=True)
    for d in ("runs", "logs"):
        (out / d).mkdir(parents=True)
    row = {"model": name, "class": "custom_baseline/forecast.py", "score": None, "spread": None}
    st, t1 = run("custom_baseline/forecast.py", out / "logs" / f"{name}.txt",
                 {"FORECAST": "custom_baseline/forecast.py", "RECIPE": ""}, out / "runs" / f"{name}.pool.csv")
    row.update(status=st, minutes=round(t1 / 60, 1))
    res = json.loads((ROOT / "output/valid_results.json").read_text()) if st == "ok" else {}
    if res:
        shutil.copy(ROOT / "output/valid_results.json", out / "runs" / f"{name}.json")
        row.update(score=res["valid_score"], spread=res["spread_over_windows"])
    meta = json.loads((ROOT / "data/task.json").read_text())
    src = ROOT / "custom_baseline/source.json"
    src = json.loads(src.read_text()) if src.exists() else None
    repro = None
    if src and row["score"] is not None:
        old, plan = src.get("score"), res.get("window_plan")
        if old is None or src.get("metric") != res["metric"] or not plan or src.get("cuts") != plan["cuts"]:
            repro = (f"not comparable: the earlier task's score ({src.get('metric')} {old}) was computed on other "
                     "windows or with another metric")
        elif abs(row["score"] - old) <= 1e-4 * max(1.0, abs(old)):  # as `tsf reproduce`
            repro = f"same score as in the earlier task ({old})"
        else:
            repro = (f"DIFFERENT: {row['score']} here, {old} in the earlier task on the same windows (other data, "
                     "columns or library versions)")
    result = {"family": name, "windows": res.get("windows"), "window_plan": res.get("window_plan"),
              "metric": res.get("metric", meta.get("metric") or "MASE"),
              "simple_baselines": {"metric": res["metric"], **res["simple_baselines"]} if res else None,
              "best": name if row["score"] is not None else None, "reproduction": repro, "models": [row]}
    (out / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    base = {k: v for k, v in (result["simple_baselines"] or {}).items() if k != "metric"}
    md = ["# Zero run: custom baseline", "",
          (f"custom_baseline/forecast.py (where it came from: custom_baseline/SOURCE.md) on the {result['windows']} "
           f"validation windows: {result['metric']} {row['score']} (lower is better), spread over windows "
           f"{row['spread']}." if row["score"] is not None else f"Not scored: {st} (log: logs/{name}.txt)."),
          "Every result of the task must beat it and the best simple baseline; it may itself be the champion."]
    md += [f"Reproduction of the earlier task's champion: {repro}."] if repro else []
    md += ["", "Simple baselines: " + ", ".join(f"{k} {v:.4f}" for k, v in base.items())] if base else []
    (out / "RESULTS.md").write_text("\n".join(md) + "\n")
    print(f"custom baseline: {st} {row['score'] or ''}" + (f"; {repro}" if repro else ""), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("family", nargs="?")
    ap.add_argument("--custom", action="store_true", help="the custom baseline (custom_baseline/forecast.py)")
    a = ap.parse_args()
    if a.custom:
        return custom()
    models = yaml.safe_load((HERE / "zero_models.yaml").read_text())[a.family]
    meta = json.loads((ROOT / "data/task.json").read_text())
    base = yaml.safe_load((HERE / "train_config.yaml").read_text())
    n_win, plan = None, None  # validate.py's window count and window plan, from its first result
    out = ROOT / "zero" / a.family
    shutil.rmtree(out, ignore_errors=True)
    for d in ("recipes", "runs", "logs"):
        (out / d).mkdir(parents=True)
    rows, baselines = [], None
    way, probe = None, None  # lag models' horizon_models, chosen on the family's first lag model (pick_way)
    chosen = settings.load(ROOT)
    longest = None  # points of the longest series, read once for the first foundation model

    def note(k):  # after the k-th entry of zero_models.yaml
        progress(out, a.family, rows, k, len(models), n_win, (baselines or {}).get("metric", meta.get("metric") or "MASE"))

    for k, (name, entry) in enumerate(models.items(), 1):
        if why := settings.why_not(name, entry, chosen):  # the task's settings.yaml: see the header of zero_models.yaml
            rows.append({"model": name, "class": entry["model"]["class"], "score": None, "spread": None, "minutes": 0.0,
                         "status": f"not run: {why}"})
            print(f"{a.family} {name}: skipped, {why}", flush=True)
            note(k)
            continue
        r = recipe_for(entry, base, meta, a.family)
        ways = ["one", "groups"] if way is None and "lags" in r["model"]["params"] else [way or "one"]
        ctx = a.family == "foundation" and isinstance(r["model"]["params"].get("input_chunk_length"), list)
        if ctx and longest is None:
            longest = longest_series(meta)
        for w in ways:  # lag models: the family's first one both ways, the rest the way it chose (horizon_models)
            nm = name if w == "one" else f"{name}-groups"
            rows.append(score_foundation(out, name, entry, r, chosen, longest) if ctx else
                        score(out, nm, {**r, "model": {**r["model"], "horizon_models": w}} if w == "groups" else r))
            res = rows[-1].pop("res", None)
            if res:
                n_win, plan = n_win or res["windows"], plan or res.get("window_plan")
                baselines = baselines or {"metric": res["metric"], **res["simple_baselines"]}
            print(f"{a.family} {nm}: {rows[-1]['status']} {rows[-1]['score'] or ''} ({rows[-1]['minutes']} min)",
                  flush=True)
        if len(ways) == 2:
            way, probe = pick_way(rows[-2], rows[-1])
        note(k)
    done = sorted([r for r in rows if r["score"] is not None], key=lambda r: r["score"])
    best = done[0]["model"] if done else None
    off = None
    if best and (meta.get("known_dynamic_columns") or meta.get("past_dynamic_columns")):
        # do the covariates help? the best model again without them (the branch's agent reads it, it does not guess)
        r = yaml.safe_load((out / "recipes" / f"{best}.yaml").read_text())
        r["covariates"] = {**(r.get("covariates") or {}), "past": False, "future": False}
        p = r["model"].get("params", {})
        for k in ("lags_past_covariates", "lags_future_covariates"):  # trees: no covariates, no covariate lags
            if not (k == "lags_future_covariates" and "add_encoders" in p):  # the calendar stays, and its lags
                p.pop(k, None)
        rp = out / "recipes" / f"{best}-covariates-off.yaml"
        rp.write_text(yaml.safe_dump(r, sort_keys=False))
        st, _ = run(rp.relative_to(ROOT), out / "logs" / f"{best}-covariates-off.txt")
        off = {"model": best, "score": json.loads((ROOT / "output/valid_results.json").read_text())["valid_score"]
               if st == "ok" else None, "status": st}
    cal = None
    r = yaml.safe_load((out / "recipes" / f"{best}.yaml").read_text()) if best else {}
    p = (r.get("model") or {}).get("params") or {}
    if "add_encoders" in p:  # does the calendar help? the best model again without it (reported; the recipe keeps it)
        p.pop("add_encoders")
        if not meta.get("known_dynamic_columns"):
            p.pop("lags_future_covariates", None)
        rp = out / "recipes" / f"{best}-calendar-off.yaml"
        rp.write_text(yaml.safe_dump(r, sort_keys=False))
        st, _ = run(rp.relative_to(ROOT), out / "logs" / f"{best}-calendar-off.txt")
        cal = {"model": best, "score": json.loads((ROOT / "output/valid_results.json").read_text())["valid_score"]
               if st == "ok" else None, "status": st}
    lvl = None
    r = yaml.safe_load((out / "recipes" / f"{best}.yaml").read_text()) if best else {}
    if any("level_scale" in t for t in r.get("target") or []):  # does level_scale help? best again without it (reported)
        r["target"] = [t for t in r["target"] if "level_scale" not in t]
        rp = out / "recipes" / f"{best}-level-off.yaml"
        rp.write_text(yaml.safe_dump(r, sort_keys=False))
        st, _ = run(rp.relative_to(ROOT), out / "logs" / f"{best}-level-off.txt")
        lvl = {"model": best, "score": json.loads((ROOT / "output/valid_results.json").read_text())["valid_score"]
               if st == "ok" else None, "status": st}
    bounds = known_bounds(out, best, meta, chosen)
    (ROOT / "recipes").mkdir(exist_ok=True)
    start = best or next(r["model"] for r in rows if not r["status"].startswith("not run"))  # none scored: the family's first (cheapest) model that ran, unscored
    (ROOT / "recipes" / f"{a.family}.yaml").write_text(  # the one way to change it, said where it is changed
        "# Edit this file in place with your file-editing tool. Every key: kit/MENU.md.\n"
        + (out / "recipes" / f"{start}.yaml").read_text())
    res = {"family": a.family, "windows": n_win, "window_plan": plan, "metric": (baselines or {}).get(
        "metric", meta.get("metric") or "MASE"), "simple_baselines": baselines, "best": best, "start": start,
           "near_tie": near_tie(rows),
           "covariates_off": off, "calendar": cal, "level": lvl, "known_bounds": bounds, "models": rows, "horizon_models": way,
           **({"horizon_models_probe": {**probe, "way": way}} if probe else {})}
    (out / "results.json").write_text(json.dumps(res, indent=2) + "\n")
    write_table(out, res)
    (out / "progress.json").unlink(missing_ok=True)  # done: results.json is the record
    print(f"{a.family}: best {best}; table in {out / 'RESULTS.md'}")


if __name__ == "__main__":
    main()
