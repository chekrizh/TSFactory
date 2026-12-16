"""validate.py: the windows of validation_windows.py (default the last 13, one horizon apart; `windows: auto`: AutoGluon's
5/3/2; the agent's: AutoGluon's, the last of them); as_of columns, vintages, the forecast fingerprint, horizon groups
and extra metrics."""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).parent


def first_days(d, n_ids=1, cuts=None, freq="D", horizon=28, start="2022-01-01", end="2024-12-31", as_of=False,
               recipe="model: {class: NaiveSeasonal, params: {K: 7}}\n", previous=None, over=None, files=None,
               validation=None, out=None):
    (d / "data").mkdir(exist_ok=True)
    ts = pd.date_range(start, end, freq=freq)
    pd.concat([pd.DataFrame({"id": f"s{i}", "t": ts, "y": np.arange(len(ts)) % 7 + 1.0,
                             "q": np.arange(len(ts), dtype=float)}) for i in range(n_ids)]
              ).to_csv(d / "data/history.csv", index=False)
    m = {"id_column": "id", "timestamp_column": "t", "target_columns": ["y"], "freq": freq, "horizon": horizon,
         "seasonality": 7, "metric": "MAE", "known_dynamic_columns": ["q"] if as_of else [], "past_dynamic_columns": [],
         "known_dynamic_kind": {"q": "as_of"} if as_of else {},
         "history_end": str(ts[-1].date())}
    if cuts:  # the last `cuts` windows, one horizon apart (fixed, as a request would; keeps tests quick)
        m["validation"] = {"cutoffs": [str((ts[-1] - pd.tseries.frequencies.to_offset(freq) * horizon * k).date())
                                       for k in range(cuts, 0, -1)], "why": "test"}
    m.update(over or {})
    for k, v in (files or {}).items():
        (d / "data" / k).write_text(v)
    (d / "data/task.json").write_text(json.dumps(m))
    (d / "r.yaml").write_text(recipe)
    if validation is not None:  # settings.yaml's validation section
        (d / "settings.yaml").write_text(json.dumps({"validation": validation}))
    env = {**os.environ, "AUTOHELIX_CALL": "1", "RECIPE": str(d / "r.yaml")}
    if previous:
        env["AUTOHELIX_PREVIOUS"] = str(previous)
    r = subprocess.run([sys.executable, str(HERE / "validate.py")], cwd=d, capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-1500:]
    assert "##autohelix[valid_score=" in r.stdout and "##autohelix[forecast_changed=" in r.stdout
    if out is not None:
        out.append(r.stdout)
    return sorted(pd.read_csv(w / "future.csv").t.min() for w in (d / "output/valid").iterdir())


AUTO = {"checks": {"windows": "auto"}}


def test_default_is_the_last_13_windows(tmp_path):
    firsts = first_days(tmp_path)
    assert len(firsts) == 13 and firsts[-1] == "2024-12-04" and firsts[0] == "2024-01-03"  # 12 x 28 days before
    plan = json.loads((tmp_path / "output/valid_results.json").read_text())["window_plan"]
    assert plan["asked"] == plan["got"] == 13 and plan["short"] is None and plan["weights"] is None


def test_autogluon_windows(tmp_path):
    # windows: auto: 1 series: 5 windows, the last 5 horizons; 30 series: 3; 150: 2 (AutoGluon's best_quality rule)
    assert first_days(tmp_path, validation=AUTO) == ["2024-08-14", "2024-09-11", "2024-10-09", "2024-11-06", "2024-12-04"]
    assert len(first_days(tmp_path, n_ids=30, start="2024-01-01", validation=AUTO)) == 3
    assert len(first_days(tmp_path, n_ids=150, start="2024-06-01", validation=AUTO)) == 2


def test_short_history_gets_fewer_windows_and_says_so(tmp_path):
    # median length 120 days, horizon 28: (120 - 57 - 28) // 28 + 1 = 2 windows of the 13 asked
    out = []
    assert len(first_days(tmp_path, start="2024-09-03", out=out)) == 2
    assert "VALIDATION WINDOWS: asked 13 windows, the history holds 2" in out[0]
    assert json.loads((tmp_path / "output/valid_results.json").read_text())["window_plan"]["got"] == 2


def test_as_of_column_is_held_at_the_cut(tmp_path):
    # q is an estimate known at forecast time (as_of): a window must not see its later actual values
    first_days(tmp_path, cuts=2, as_of=True)
    for w in (tmp_path / "output/valid").iterdir():
        past, fut = pd.read_csv(w / "past.csv"), pd.read_csv(w / "future.csv")
        assert (fut.q == past.q.iloc[-1]).all()


def test_as_of_column_takes_the_issue_known_at_the_cut(tmp_path):
    # data/vintages.csv: q issued for each day 3 days ahead with value -t; a window gets the latest issue at its cut
    ts = pd.date_range("2022-01-01", "2024-12-31", freq="D")
    v = pd.DataFrame({"id": "s0", "t": ts, "issued": ts - np.timedelta64(3, "D"), "q": -np.arange(len(ts), dtype=float)})
    first_days(tmp_path, cuts=2, as_of=True, files={"vintages.csv": v.to_csv(index=False)})
    for w in (tmp_path / "output/valid").iterdir():
        past, fut = pd.read_csv(w / "past.csv"), pd.read_csv(w / "future.csv")
        issued = -(len(past) + np.arange(3))  # the first 3 days have an issue by the cut, the rest held flat
        assert (fut.q.iloc[:3] == issued).all() and (fut.q.iloc[3:] == past.q.iloc[-1]).all()


def test_inner_checks_hold_as_of_columns():
    sys.path.insert(0, str(HERE))
    from darts import TimeSeries
    from forecast import hold_as_of
    ts = pd.date_range("2024-01-01", periods=10, freq="D")
    f = TimeSeries.from_times_and_values(ts, np.arange(10.0)[:, None], columns=["q"])
    y = TimeSeries.from_times_and_values(ts[:6], np.ones((6, 1)), columns=["y"])
    held = hold_as_of({"y": y, "future": f}, {"known_dynamic_kind": {"q": "as_of"}})["future"].values()[:, 0]
    assert held.tolist() == [0, 1, 2, 3, 4, 5, 5, 5, 5, 5]
    same = hold_as_of({"y": y, "future": f}, {"known_dynamic_kind": {"q": "deterministic"}})["future"]
    assert same.values()[:, 0].tolist() == list(range(10))


def test_a_step_that_changes_no_forecast_is_flagged(tmp_path):
    import shutil
    first_days(tmp_path, cuts=2, as_of=True)  # the last accepted run
    prev = tmp_path / "prev"
    shutil.copytree(tmp_path / "output", prev / "output")
    changed = lambda: json.loads((tmp_path / "output/valid_results.json").read_text())["forecast_changed"]
    # covariates off for a model that ignores them (as ES did): a recipe change, the same forecasts
    first_days(tmp_path, cuts=2, as_of=True, previous=prev,
               recipe="model: {class: NaiveSeasonal, params: {K: 7}}\ncovariates: {future: false}\n")
    assert changed() == 0
    first_days(tmp_path, cuts=2, as_of=True, previous=prev, recipe="model: {class: NaiveSeasonal, params: {K: 1}}\n")
    assert changed() == 1


def test_horizon_groups_and_extra_metrics(tmp_path):
    # NaiveSeasonal K=7 on a weekly cycle: exact, so every group and metric is 0; the custom metric counts the steps
    custom = "def n_steps(actual, pred, hist, s):\n    return float(len(actual))\n"
    first_days(tmp_path, cuts=2, over={"validation": {"horizon_groups": [[1, 1], [2, 7]]},
                                               "extra_metrics": ["TheilU", "n_steps"]},
               files={"custom_metrics.py": custom})
    r = json.loads((tmp_path / "output/valid_results.json").read_text())
    assert r["horizon_groups"] == {"1-1": 0.0, "2-7": 0.0}
    assert r["extra_metrics"] == {"TheilU": 0.0, "n_steps": 28.0}


def test_an_ensemble_worse_than_every_member_is_an_anomaly(tmp_path):
    # two exact seasonal members (error 0); a post step pulls the combined forecast to the last value: worse than both,
    # which a weighted mean of members cannot be. Logged at a baseline; from iteration 1 on validate.py fails with it.
    recipe = ("ensemble: {models: [{class: NaiveSeasonal, params: {K: 7}}, {class: NaiveSeasonal, params: {K: 7}}]}\n"
              "model: {class: NaiveSeasonal, params: {K: 7}}\npost: [{shrink_to_last: {k: 1}}]\n")
    first_days(tmp_path, cuts=2, recipe=recipe)
    res = json.loads((tmp_path / "output/valid_results.json").read_text())
    assert len(res["member_scores"]) == 2 and any("worse than every one of its members" in a for a in res["anomalies"])
    env = {**os.environ, "AUTOHELIX_CALL": "1", "AUTOHELIX_ITERATION": "3", "RECIPE": str(tmp_path / "r.yaml")}
    r = subprocess.run([sys.executable, str(HERE / "validate.py")], cwd=tmp_path, capture_output=True, text=True, env=env)
    assert r.returncode == 1 and r.stdout.rstrip().splitlines()[-1].startswith("ANOMALY: the ensemble")
    first_days(tmp_path, cuts=2)  # a sound single model: no anomaly
    assert json.loads((tmp_path / "output/valid_results.json").read_text())["anomalies"] == []


def test_agent_windows_are_the_last_of_the_checks_windows(tmp_path):
    # the agent's own check by default: AutoGluon's count (1 series: 5), the last windows, so the last 5 of the 13
    firsts = first_days(tmp_path)
    env = {k: v for k, v in os.environ.items() if k != "AUTOHELIX_CALL"}  # the agent's shell
    r = subprocess.run([sys.executable, str(HERE / "validate.py"), "--inner"], cwd=tmp_path, capture_output=True,
                       text=True, check=False, env={**env, "RECIPE": str(tmp_path / "r.yaml")})
    assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-1500:]
    assert "##autohelix" not in r.stdout and "5 inner windows, MAE" in r.stdout
    inner = sorted(pd.read_csv(w / "future.csv").t.min() for w in (tmp_path / "output/inner").iterdir())
    assert inner == firsts[-5:]


def test_inner_windows_before_checks_as_in_0_3(tmp_path):
    # agent scheme before_checks (TSFactory 0.3): as many windows, one horizon apart, the last ending the day before
    # validation starts
    firsts = first_days(tmp_path, cuts=2, validation={"agent": {"scheme": "before_checks"}})
    before = (tmp_path / "output/valid_results.json").read_text()
    env = {k: v for k, v in os.environ.items() if k != "AUTOHELIX_CALL"}  # the agent's shell
    run = [sys.executable, str(HERE / "validate.py"), "--inner"]
    r = subprocess.run(run, cwd=tmp_path, capture_output=True, text=True, check=False, env={**env, "RECIPE": str(tmp_path / "r.yaml")})
    assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-1500:]
    assert "##autohelix" not in r.stdout and "2 inner windows, MAE" in r.stdout
    assert (tmp_path / "output/valid_results.json").read_text() == before
    fut = [pd.read_csv(w / "future.csv").t for w in sorted((tmp_path / "output/inner").iterdir())]
    assert sorted(f.min() for f in fut) == ["2024-09-11", "2024-10-09"]  # 28 days apart, as the validation windows
    assert max(f.max() for f in fut) == "2024-11-05" < firsts[0] == "2024-11-06"  # validation starts the next day
    (tmp_path / "data/history.csv").write_text(pd.read_csv(tmp_path / "data/history.csv").iloc[-120:].to_csv(index=False))
    r = subprocess.run(run, cwd=tmp_path, capture_output=True, text=True, check=False, env=env)
    assert r.returncode and "too short for the agent's windows" in r.stderr


def test_rerun_noise_is_not_a_change_but_a_real_move_is(tmp_path):
    """forecast_changed measures the move in MASE units, not digits: a previous forecast off by re-run noise (1e-5 of
    the value, favorita's was 6e-5) counts as the same forecast, one off by 5% as a changed one."""
    import shutil
    import pandas as pd
    first_days(tmp_path, cuts=2, as_of=True)
    changed = lambda: json.loads((tmp_path / "output/valid_results.json").read_text())["forecast_changed"]
    for factor, expect in ((1 + 1e-5, 0), (1.05, 1)):
        prev = tmp_path / f"prev{expect}"
        shutil.copytree(tmp_path / "output", prev / "output", dirs_exist_ok=True)
        p = pd.read_csv(prev / "output/pool.csv")
        p["forecast"] = p["forecast"] * factor
        p.to_csv(prev / "output/pool.csv", index=False)
        first_days(tmp_path, cuts=2, as_of=True, previous=prev)
        assert changed() == expect


def test_decay_weights_the_score_toward_recent_windows(tmp_path):
    # NaiveSeasonal K=1 on a weekly cycle: errors differ by window; the weighted score is the weighted mean of per_window
    rec = "model: {class: NaiveSeasonal, params: {K: 1}}\n"
    first_days(tmp_path, recipe=rec, validation={"checks": {"windows": 4, "weights": "decay", "half_life": 1}})
    r = json.loads((tmp_path / "output/valid_results.json").read_text())
    w = np.array([1, 2, 4, 8]) / 15  # oldest first: each window half the next one's weight
    assert np.allclose(r["window_plan"]["weights"], w, atol=1e-6)
    assert abs(r["valid_score"] - float(np.dot(w, r["per_window"]))) < 1e-5
    assert "window_weight" in pd.read_csv(tmp_path / "output/pool.csv")


def test_settings_it_cannot_honour_are_refused(tmp_path):
    with pytest.raises(AssertionError, match="data_delay not supported yet"):
        first_days(tmp_path, validation={"checks": {"data_delay": 2}})
    with pytest.raises(AssertionError, match="scheme 'nope'"):
        first_days(tmp_path, validation={"checks": {"scheme": "nope"}})


def test_forecast_column_gets_its_source(tmp_path):
    # q is a fact in history and someone's forecast at forecast time (forecast). Default source naive: a window gets its
    # last season (seasonality 7) repeated from the cut; actual (the person's choice, or TSF_KNOWN_FUTURE): the actual;
    # archive: the latest issue by the cut from vintages.csv, else naive
    fc = {"known_dynamic_kind": {"q": "forecast"}}
    first_days(tmp_path, cuts=2, as_of=True, over=fc)
    for w in (tmp_path / "output/valid").iterdir():
        past, fut = pd.read_csv(w / "past.csv"), pd.read_csv(w / "future.csv")
        assert fut.q.tolist() == [past.q.iloc[-7 + p % 7] for p in range(len(fut))]
    assert json.loads((tmp_path / "output/valid_results.json").read_text())["known_forecast_source"] == {"q": "naive"}
    first_days(tmp_path, cuts=2, as_of=True, over={**fc, "known_forecast_source": {"q": "actual"}})
    for w in (tmp_path / "output/valid").iterdir():
        past, fut = pd.read_csv(w / "past.csv"), pd.read_csv(w / "future.csv")
        assert fut.q.tolist() == list(range(len(past), len(past) + len(fut)))  # q = the day's index: its actual
    os.environ["TSF_KNOWN_FUTURE"] = "naive"  # the zero run's other bound overrides the passport
    try:
        first_days(tmp_path, cuts=2, as_of=True, over={**fc, "known_forecast_source": {"q": "actual"}})
    finally:
        del os.environ["TSF_KNOWN_FUTURE"]
    for w in (tmp_path / "output/valid").iterdir():
        past, fut = pd.read_csv(w / "past.csv"), pd.read_csv(w / "future.csv")
        assert fut.q.iloc[0] == past.q.iloc[-7]
    ts = pd.date_range("2022-01-01", "2024-12-31", freq="D")
    v = pd.DataFrame({"id": "s0", "t": ts, "issued": ts - np.timedelta64(3, "D"), "q": -np.arange(len(ts), dtype=float)})
    first_days(tmp_path, cuts=2, as_of=True, over={**fc, "known_forecast_source": {"q": "archive"}},
               files={"vintages.csv": v.to_csv(index=False)})
    for w in (tmp_path / "output/valid").iterdir():
        past, fut = pd.read_csv(w / "past.csv"), pd.read_csv(w / "future.csv")
        assert fut.q.iloc[:3].tolist() == (-(len(past) + np.arange(3))).tolist()  # issued by the cut
        assert fut.q.iloc[3] == past.q.iloc[-7 + 3]  # no issue yet: naive


def test_inner_checks_give_forecast_columns_their_seasonal_naive(monkeypatch):
    sys.path.insert(0, str(HERE))
    from darts import TimeSeries
    from forecast import hold_as_of
    ts = pd.date_range("2024-01-01", periods=10, freq="D")
    f = TimeSeries.from_times_and_values(ts, np.arange(10.0)[:, None], columns=["q"])
    y = TimeSeries.from_times_and_values(ts[:6], np.ones((6, 1)), columns=["y"])
    meta = {"known_dynamic_kind": {"q": "forecast"}, "seasonality": 3}
    assert hold_as_of({"y": y, "future": f}, meta)["future"].values()[:, 0].tolist() == [0, 1, 2, 3, 4, 5, 3, 4, 5, 3]
    actual = {**meta, "known_forecast_source": {"q": "actual"}}
    assert hold_as_of({"y": y, "future": f}, actual)["future"].values()[:, 0].tolist() == list(range(10))
    monkeypatch.setenv("TSF_KNOWN_FUTURE", "naive")
    assert hold_as_of({"y": y, "future": f}, actual)["future"].values()[:, 0].tolist() == [0, 1, 2, 3, 4, 5, 3, 4, 5, 3]
