"""dwabi_tsf.py: D-wabi-TSF's roster met in the zero run, its weighted median, equal shares on thin evidence, the share fit,
and the leave-one-window-out score (dev test, not copied to tasks)."""
import json

import dwabi_tsf
import numpy as np
import pandas as pd
import yaml
from metrics import wmedian

T = pd.date_range("2024-01-01", periods=30, freq="D")


def task(d, offsets, windows, missing=()):
    """A task with a zero run of these models (foundation family), each forecasting actual + its offset, on `windows`
    validation windows of 3 steps; metric MAE. missing: validation rows (positions) whose actual is not known."""
    (d / "data").mkdir(parents=True)
    pd.DataFrame({"id": "a", "t": T, "y": np.arange(30.0)}).to_csv(d / "data/history.csv", index=False)
    (d / "data/task.json").write_text(json.dumps({"id_column": "id", "timestamp_column": "t", "target_columns": ["y"],
                                                  "freq": "D", "horizon": 3, "seasonality": 1, "metric": "MAE"}))
    rows = []
    for k in range(windows, 0, -1):
        cut = 29 - 3 * k
        rows.append(pd.DataFrame({"window": f"w{k}", "cut": T[cut], "id": "a", "timestamp": T[cut + 1:cut + 4],
                                  "step": [1, 2, 3], "target": "y", "actual": np.arange(cut + 1.0, cut + 4)}))
    base = pd.concat(rows, ignore_index=True)
    forecast = base.actual.copy()
    base.loc[list(missing), "actual"] = np.nan
    z = d / "zero/foundation"
    (z / "runs").mkdir(parents=True)
    (z / "recipes").mkdir()
    (z / "results.json").write_text("{}")
    for m, off in offsets.items():
        (z / "recipes" / f"{m}.yaml").write_text(f"model: {{class: {m}}}\n")
        base.assign(forecast=forecast + off).to_csv(z / "runs" / f"{m}.pool.csv", index=False)
    (d / "recipes").mkdir()
    dwabi_tsf.main(d)
    return json.loads((d / "pool/dwabi_tsf.json").read_text())


def test_weighted_median():
    P = np.array([[1.0], [2.0], [10.0]])
    assert wmedian(P, [1, 1, 1])[0] == 2 and wmedian(P, [1, 0, 3])[0] == 10 and wmedian(P[:2], [3, 3])[0] == 1


def test_roster_members_only_in_dwabi_order_and_shares_fit_on_four_windows(tmp_path):
    # equal shares take the middle member (+2); the fit gives the +1 member the majority
    r = task(tmp_path, {"Chronos-3": 3, "AutoETS": 0, "T0": 1, "TiRex-2": 2}, windows=4)
    assert r["roster_found"] == ["T0", "TiRex-2", "Chronos-3"]  # AutoETS: not in the roster
    assert r["equal_shares_score"] == 2 and r["in_sample_score"] == 1 and r["honest_score"] == 1
    w = {m["name"]: m["weight"] for m in r["members"]}
    assert w["zero-foundation-T0"] * 2 >= sum(w.values())
    rec = yaml.safe_load((tmp_path / "recipes/dwabi_tsf.yaml").read_text())
    assert rec["combine"] == "median" and rec["blend"][0]["recipe"] == "../zero/foundation/recipes/T0.yaml"


def test_missing_actuals_drop_out_of_fit_and_scores(tmp_path):
    # rows without an actual (in 3 of 4 windows; one window's first row) are left out of the share fit, of the
    # leave-one-window-out fits and of every score, as metrics.series_error and kit/pool.py leave them out
    r = task(tmp_path, {"Chronos-3": 3, "T0": 1, "TiRex-2": 2}, windows=4, missing=(0, 4, 5, 9))
    full = task(tmp_path / "full", {"Chronos-3": 3, "T0": 1, "TiRex-2": 2}, windows=4)
    assert r["equal_shares_score"] == 2 and r["in_sample_score"] == 1 and r["honest_score"] == 1
    assert [m["weight"] for m in r["members"]] == [m["weight"] for m in full["members"]]


def test_thin_evidence_keeps_equal_shares(tmp_path):
    # 2 windows: equal shares in-sample; 3 windows: each left-out fit sees 2, so the honest score is equal shares'
    r = task(tmp_path / "a", {"T0": 1, "TiRex-2": 2, "Chronos-3": 3}, windows=2)
    assert {m["weight"] for m in r["members"]} == {3} and r["in_sample_score"] == r["honest_score"] == 2
    r = task(tmp_path / "b", {"T0": 1, "TiRex-2": 2, "Chronos-3": 3}, windows=3)
    assert r["in_sample_score"] == 1 and r["honest_score"] == r["equal_shares_score"] == 2


def test_loss_decomposition_matches_the_median(tmp_path):
    rng = np.random.default_rng(0)
    X, a, mass = rng.normal(size=(50, 4)), rng.normal(size=50), rng.uniform(size=50)
    cost, const = dwabi_tsf.costs(X, a, mass)
    alloc, prof = dwabi_tsf.patterns(4)
    for j in (0, 5, len(alloc) - 1):
        direct = mass @ np.abs(a - wmedian(X.T[:, :, None], alloc[j])[:, 0])
        assert np.isclose(prof[j] @ cost + const, direct)


def test_fewer_than_two_members_writes_no_blend(tmp_path):
    r = task(tmp_path, {"T0": 1, "AutoETS": 2}, windows=3)
    assert r["honest_score"] is None and "no blend" in r["note"] and not (tmp_path / "recipes/dwabi_tsf.yaml").exists()


def test_roster_is_ours_not_dwabis(tmp_path):
    # D-wabi's own members outside our roster (Chronos-2, Timestral, TimesFM-3) stay out even when they ran
    r = task(tmp_path, {"T0": 1, "Simons": 2, "TimesFM-2.5": 3, "Chronos-2": 0, "Timestral": 0, "TimesFM-3": 0},
             windows=4)
    assert r["roster_found"] == ["T0", "Simons", "TimesFM-2.5"]


def test_the_median_writes_the_forecasts_it_scores(tmp_path):
    # pool/dwabi_tsf.pool.csv: the weighted median's rows in validate.py's pool.csv format, scored back to its score
    r = task(tmp_path, {"Chronos-3": 1.0, "TiRex-2": -2.0, "T0": 0.5}, windows=4)
    f = pd.read_csv(tmp_path / "pool/dwabi_tsf.pool.csv")
    member = pd.read_csv(tmp_path / "zero/foundation/runs/T0.pool.csv")
    assert list(f.columns) == list(member.columns) and len(f) == len(member)
    mae = f.assign(e=(f.forecast - f.actual).abs()).groupby("window").e.mean().mean()
    assert abs(mae - r["in_sample_score"]) < 1e-9


def test_no_blend_writes_no_median_forecasts(tmp_path):
    task(tmp_path, {"T0": 0.5}, windows=4)
    assert not (tmp_path / "pool/dwabi_tsf.pool.csv").exists()
