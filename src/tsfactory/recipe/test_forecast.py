"""forecast.py on a tiny window: own end and own start per series, the guard, and the stages' steps (dev test, not copied to tasks)."""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).parent


def window(d, recipe, tail_gap=0, scale=1.0, head_zeros=0, a_y=None, b_y=None, **meta):
    ts = pd.date_range("2020-01-01", periods=48, freq="MS")
    y = np.tile(np.arange(12, dtype=float), 4) + 1
    a = pd.DataFrame({"id": "a", "t": ts, "y": y * scale if a_y is None else a_y})
    b = pd.DataFrame({"id": "b", "t": ts, "y": y if b_y is None else b_y})
    if tail_gap:
        b.loc[b.index[-tail_gap:], "y"] = np.nan  # b ends tail_gap steps early
    b.loc[b.index[:head_zeros], "y"] = 0.0  # b opens head_zeros steps late
    pd.concat([a, b]).to_csv(d / "past.csv", index=False)
    fut = pd.date_range("2024-01-01", periods=6, freq="MS")
    pd.DataFrame({"id": np.repeat(["a", "b"], 6), "t": np.tile(fut, 2)}).to_csv(d / "future.csv", index=False)
    (d / "task.json").write_text(json.dumps({"id_column": "id", "timestamp_column": "t", "target_columns": ["y"],
                                             "freq": "MS", "horizon": 6, "seasonality": 12, "metric": "MAE",
                                             "known_dynamic_columns": [], "past_dynamic_columns": [], **meta}))
    (d / "r.yaml").write_text(yaml.safe_dump(recipe))
    r = subprocess.run([sys.executable, str(HERE / "forecast.py"), str(d)], capture_output=True, text=True,
                       env={**os.environ, "RECIPE": str(d / "r.yaml")})
    assert r.returncode == 0, r.stderr[-2000:]
    return pd.read_csv(d / "forecast.csv"), pd.read_csv(d / "methods.csv")


def test_series_ends_at_its_own_last_value(tmp_path):
    fc, _ = window(tmp_path, {"model": {"class": "NaiveSeasonal", "params": {"K": 12}}}, tail_gap=3)
    # b's last observed month is 2023-09 (value 9): seasonal naive from there lands on Jan..Jun = 1..6, not a filled tail
    assert fc[fc.id == "b"].y.tolist() == [1, 2, 3, 4, 5, 6]


def test_series_starts_at_its_first_sale(tmp_path):
    # b is 0 for two years, then 1..12 twice: the mean of its own history is 6.5, not 3.25 with the zeros counted
    fc, _ = window(tmp_path, {"model": {"class": "NaiveMean", "params": {}}, "series": {"own_start": True}},
                   head_zeros=24)
    assert np.allclose(fc[fc.id == "b"].y, 6.5)
    fc, _ = window(tmp_path, {"model": {"class": "NaiveMean", "params": {}}}, head_zeros=24)  # off by default
    assert np.allclose(fc[fc.id == "b"].y, 3.25)


def test_guard_replaces_an_explosive_forecast(tmp_path):
    # drift climbs past the last season's largest value (12): with ratio 1.0 the guard sends it to the fallback, logged
    fc, m = window(tmp_path, {"model": {"class": "NaiveDrift", "params": {}}, "guard": {"max_ratio_to_last": 1.0}})
    assert (m.method.str.contains("guard: explosive")).any()
    assert np.isfinite(fc.y).all()


def test_target_steps_round_trip(tmp_path):
    fc, _ = window(tmp_path, {"model": {"class": "NaiveSeasonal", "params": {"K": 12}},
                              "target": [{"log1p": {}}, {"diff": 12}, {"mase_scale": {}}, {"darts": {"class": "Scaler"}}]})
    assert np.allclose(fc[fc.id == "a"].y, [1, 2, 3, 4, 5, 6], atol=1e-4)


def test_tune_grid_picks_the_right_value(tmp_path):
    # NaiveSeasonal K: 12 is the true cycle, 1 and 5 are wrong; tuning on the window's past must pick 12
    fc, _ = window(tmp_path, {"model": {"class": "NaiveSeasonal", "params": {"K": 1}},
                              "tune": {"method": "grid", "space": {"model.params.K": [1, 5, 12]}, "windows": 2}})
    assert fc[fc.id == "a"].y.tolist() == [1, 2, 3, 4, 5, 6]


def test_tune_optuna_runs(tmp_path):
    fc, _ = window(tmp_path, {"model": {"class": "NaiveSeasonal", "params": {"K": 1}},
                              "tune": {"method": "optuna", "space": {"model.params.K": [1, 12]}, "n_trials": 4}})
    assert fc[fc.id == "a"].y.tolist() == [1, 2, 3, 4, 5, 6]


def test_tune_takes_a_single_value_without_a_list(tmp_path):
    # a space value written as one value (trend: null, damped: false) is a one-value grid, not an error; with
    # optuna too; a list beside it is still searched
    for method in ("grid", "optuna"):
        d = tmp_path / method
        d.mkdir()
        fc, _ = window(d, {"model": {"class": "ExponentialSmoothing", "params": {"seasonal_periods": 12}},
                           "tune": {"method": method, "space": {"model.params.trend": None, "model.params.damped": False,
                                                                "model.params.seasonal_periods": [6, 12]},
                                    "windows": 2, "n_trials": 2}})
        assert fc[fc.id == "a"].y.notna().all()


def cov_window(d, recipe, head_zeros=0, tail_nan=0, second=False, n=36):
    """One series y = 0.5 q, q a known covariate rising 1 per step (future known), p a past covariate."""
    ts = pd.date_range("2020-01-01", periods=n, freq="MS")
    q = np.arange(n, dtype=float) + 10
    y = 0.5 * q
    y[:head_zeros] = 0.0
    y[len(y) - tail_nan:] = np.nan
    ids = ["b", "a"] if second else ["a"]  # b: a second series ending at the cut, first in the list
    pd.concat([pd.DataFrame({"id": i, "t": ts, "y": 0.5 * q if i == "b" else y, "q": q, "p": q % 5}) for i in ids]
              ).to_csv(d / "past.csv", index=False)
    fut = pd.date_range(ts[-1], periods=7, freq="MS")[1:]
    pd.concat([pd.DataFrame({"id": i, "t": fut, "q": np.arange(n, n + 6, dtype=float) + 10}) for i in ids]
              ).to_csv(d / "future.csv", index=False)
    (d / "task.json").write_text(json.dumps({"id_column": "id", "timestamp_column": "t", "target_columns": ["y"],
                                             "freq": "MS", "horizon": 6, "seasonality": 12, "metric": "MAE",
                                             "known_dynamic_columns": ["q"], "past_dynamic_columns": ["p"]}))
    (d / "r.yaml").write_text(yaml.safe_dump(recipe))
    r = subprocess.run([sys.executable, str(HERE / "forecast.py"), str(d)], capture_output=True, text=True,
                       env={**os.environ, "RECIPE": str(d / "r.yaml")})
    assert r.returncode == 0, r.stderr[-2000:]
    (d / "stderr.txt").write_text(r.stderr)
    fc = pd.read_csv(d / "forecast.csv")
    return fc[fc.id == "a"].y.to_numpy()


FLAT = {"model": {"class": "NaiveMean", "params": {}}}  # forecasts the mean: 0.5 * mean(q) = 13.75 without tricks
LAST = 0.5 * 45


def test_relative_to_known_future(tmp_path):
    y = cov_window(tmp_path, {**FLAT, "target": [{"relative_to": {"column": "q", "future": "known"}}]})
    assert np.allclose(y, 0.5 * (np.arange(36, 42) + 10))


def test_relative_to_last(tmp_path):
    y = cov_window(tmp_path, {**FLAT, "target": [{"relative_to": {"column": "q", "future": "last"}}]})
    assert np.allclose(y, LAST)
    y = cov_window(tmp_path, {**FLAT, "target": [{"relative_to": {"column": "q", "future": "last", "log": True}}]})
    assert np.allclose(y, LAST)  # log(y / q) = log 0.5 everywhere: the same forecast
    # the target ends 2 steps before the cut: the anchor is the reference at the cut (q = 45), not at the target's end
    y = cov_window(tmp_path, {**FLAT, "target": [{"relative_to": {"column": "q", "future": "last"}}]}, tail_nan=2)
    assert np.allclose(y, LAST)


def test_post_shrink_curve_and_cap(tmp_path):
    assert np.allclose(cov_window(tmp_path, {**FLAT, "post": [{"shrink_to_last": {"k": 1.0}}]}), LAST)
    y = cov_window(tmp_path, {**FLAT, "post": [{"curve_shape": {"column": "q", "weight": 1.0, "form": "blend"}}]})
    assert np.allclose(y, LAST * (np.arange(36, 42) + 10) / 45)
    y = cov_window(tmp_path, {**FLAT, "series": {"own_start": True},  # the target starts later than the covariate
                              "post": [{"curve_shape": {"column": "q", "weight": 1.0, "form": "blend"}}]}, head_zeros=6)
    assert np.allclose(y, LAST * (np.arange(36, 42) + 10) / 45)
    # overlay (default): the model's level (13.75) keeps, the curve's shape from its first forecast step is added
    y = cov_window(tmp_path, {**FLAT, "post": [{"curve_shape": {"column": "q", "weight": 1.0}}]})
    assert np.allclose(y, 13.75 * (np.arange(36, 42) + 10) / 46)
    drift = {"model": {"class": "NaiveDrift", "params": {}}}  # steady climb, no jump: the cap leaves it
    assert (cov_window(tmp_path, {**drift, "post": [{"cap_after_jump": {"k": 3}}]}) > LAST).all()


def test_covariate_steps_and_by_horizon(tmp_path):
    lgb = {"class": "LightGBMModel", "params": {"lags": 6, "lags_past_covariates": 2, "lags_future_covariates": [0],
                                                "output_chunk_length": 6, "random_state": 0, "verbose": -1}}
    y = cov_window(tmp_path, {"model": lgb, "covariates": {"steps": [
        {"columns": {"past": ["p", "q"], "future": ["q"]}}, {"hold_last": {"columns": ["p"]}},
        {"covariate_changes": {"columns": ["q", "p"], "steps": [1, 2], "deviation_from_mean": True}}]}})
    assert np.isfinite(y).all()
    ens = {"models": [{"class": "NaiveMean", "params": {}}, {"class": "NaiveDrift", "params": {}}], "combine": "mean",
           "by_horizon": [{"steps": [1, 3], "members": [0]}]}
    y = cov_window(tmp_path, {"ensemble": ens, "model": ens["models"][0]})
    assert np.allclose(y[:3], 13.75) and (y[3:] > 13.75).all()


def test_cap_after_jump_ignores_steps_without_change():
    sys.path.insert(0, str(HERE))
    from stages.post import cap_after_jump
    flat = np.array([[5.0]] * 20 + [[6.0]])  # a price that rarely moves, then one ordinary move
    assert np.allclose(cap_after_jump(np.full(3, 7.0), flat, {"k": 3}, {}), 7.0)  # not a jump: left alone
    jump = np.array([[5.0], [5.5], [5.0], [5.5], [5.0], [9.0]])
    assert np.allclose(cap_after_jump(np.full(3, 11.0), jump, {"k": 3}, {}), 9.0)  # a jump: capped at the last value


def test_tune_on_wql(tmp_path):
    fc, _ = window(tmp_path, {"model": {"class": "NaiveSeasonal", "params": {"K": 1}},
                              "tune": {"method": "grid", "space": {"model.params.K": [1, 12]}, "windows": 2}},
                   metric="WQL", quantile_levels=[0.1, 0.5, 0.9])
    assert fc[fc.id == "a"].y.tolist() == [1, 2, 3, 4, 5, 6]


def test_hold_last_holds_the_value_at_the_cut():
    sys.path.insert(0, str(HERE))
    from stages.covariates import hold_last
    meta = {"timestamp_column": "t", "past_dynamic_columns": ["p"], "known_dynamic_columns": []}
    p = pd.DataFrame({"t": range(4), "p": [1.0, 2.0, 3.0, np.nan]})
    f = pd.DataFrame({"t": range(4, 7)})
    _, f2, cols = hold_last(p, f, {"past": ["p"], "future": []}, {"columns": ["p"]}, {"meta": meta})
    assert f2.p.tolist() == [3.0, 3.0, 3.0] and cols["future"] == ["p"]
    assert meta["known_dynamic_kind"] == {"p": "as_of"}  # inner checks hold it at their cuts too



def test_own_end_with_past_covariates(tmp_path):
    # one target ends 2 steps before the cut, the other at the cut; a global model with past covariates and output_chunk_length = horizon
    # forecasts h + 2 steps: its past covariates are held at their value at the cut for the extra steps
    lgb = {"class": "LightGBMModel", "params": {"lags": 6, "lags_past_covariates": 6, "output_chunk_length": 6,
                                                "random_state": 0, "verbose": -1, "multi_models": False}}
    y = cov_window(tmp_path, {"model": lgb}, tail_nan=2, second=True)
    m = pd.read_csv(tmp_path / "methods.csv")
    assert np.isfinite(y).all() and not m.method.str.startswith("fallback").any(), m.to_string()


def test_own_end_longer_than_the_horizon_with_future_covariates(tmp_path):
    # one target ends 10 steps before the cut (more than the horizon, 6), the other at the cut: every series is forecast
    # h + 10 steps, so the known covariates are held that far too (rohlik 2026-12-12: n=49 for a 14-step horizon), for a
    # global model with future lags past the step and for a local one
    lgb = {"class": "LightGBMModel", "params": {"lags": 6, "lags_future_covariates": [-3, 3], "output_chunk_length": 6,
                                                "random_state": 0, "verbose": -1, "multi_models": False}}
    ets = {"class": "StatsForecastModel", "params": {"model": "AutoETS", "model_kwargs": {"season_length": 12}}}
    for model in (lgb, ets):
        y = cov_window(tmp_path, {"model": model}, tail_nan=10, second=True)
        assert np.isfinite(y).all(), model


def test_post_forms():
    sys.path.insert(0, str(HERE))
    from stages.post import cap_after_jump, shrink_to_last
    hist = np.array([[100.0], [100.0], [200.0]])
    assert np.allclose(shrink_to_last(np.full(2, 400.0), hist, {"k": 0.5, "form": "geometric"}, {}), 200 * 2 ** 0.5)
    assert np.allclose(shrink_to_last(np.full(2, 400.0), hist, {"k": 0.5}, {}), 300.0)
    calm = 100 * np.exp(np.cumsum(np.tile([0.01, -0.01], 20)))  # log changes +-1%
    jump = np.append(calm, calm[-1] * 1.5)[:, None]  # then +50%: a jump
    out = cap_after_jump(np.full(4, jump[-1, 0] * 2), jump, {"k": 3, "rule": "sigma"}, {})
    assert np.allclose(np.log(out / jump[-1, 0]), 3 * 0.01 * np.sqrt(np.arange(1, 5)), rtol=1e-3)
    assert np.allclose(cap_after_jump(np.full(4, 9.0), calm[:, None], {"k": 3, "rule": "sigma"}, {}), 9.0)  # no jump


def test_covariate_changes_log_and_rolling_mean():
    sys.path.insert(0, str(HERE))
    from stages.covariates import covariate_changes
    meta = {"timestamp_column": "t"}
    p = pd.DataFrame({"t": range(5), "c": [1.0, 2.0, 4.0, 8.0, 16.0]})
    f = pd.DataFrame({"t": range(5, 7)})
    p2, _, cols = covariate_changes(p, f, {"past": ["c"], "future": []},
                                    {"columns": ["c"], "steps": [1], "log": True, "deviation_from_mean": 2},
                                    {"meta": meta})
    assert np.allclose(p2.c_chg1.iloc[1:], np.log(2)) and cols["past"] == ["c", "c_chg1", "c_dev"]
    assert np.allclose(p2.c_dev.iloc[1:], np.log(2) / 2)  # log c minus the mean of its last 2 values
    p3, _, _ = covariate_changes(p, f, {"past": ["c"], "future": []}, {"columns": ["c"], "deviation_from_mean": True},
                                 {"meta": meta})
    assert p3.c_dev.iloc[0] == 0 and np.isclose(p3.c_dev.iloc[1], 0.5)  # mean so far: no later value used



def test_availability_shifts_a_late_column():
    sys.path.insert(0, str(HERE))
    from forecast import load
    import tempfile
    d = Path(tempfile.mkdtemp())
    ts = pd.date_range("2020-01-01", periods=6, freq="MS")
    pd.DataFrame({"id": "a", "t": ts, "y": 1.0, "p": np.arange(6.0)}).to_csv(d / "past.csv", index=False)
    pd.DataFrame({"id": "a", "t": pd.date_range("2020-07-01", periods=2, freq="MS")}).to_csv(d / "future.csv",
                                                                                            index=False)
    meta = {"id_column": "id", "timestamp_column": "t", "target_columns": ["y"], "freq": "MS", "horizon": 2,
            "seasonality": 1, "known_dynamic_columns": [], "past_dynamic_columns": ["p"],
            "availability": {"p": {"lag": 2}}}
    data = load(d, meta, {})
    assert data["a"]["past"]["p"].values()[2:, 0].tolist() == [0, 1, 2, 3]  # at t: the value of t - 2



def test_fitted_ensemble_end_to_end(tmp_path):
    # two members on the covariate window; a fitted combination with selection, by_horizon and quantiles runs through
    ens = {"models": [{"class": "NaiveDrift", "params": {}}, {"class": "NaiveMean", "params": {}}],
           "combine": "inverse_error", "select": ["screen"], "windows": 6, "bias_correction": True,
           "by_horizon": [{"steps": [1, 3], "combine": "best"}]}
    y = cov_window(tmp_path, {"ensemble": ens, "model": ens["models"][0]}, n=60)
    assert np.isfinite(y).all() and len(y) == 6
    log = (tmp_path / "stderr.txt").read_text()
    assert "walk-forward loss" in log and "bias_correction" in log, log


def test_learned_ensemble_with_a_short_series(tmp_path):
    # series b is too short for the older inner windows: they skip it instead of crashing
    ens = {"models": [{"class": "NaiveDrift", "params": {}}, {"class": "NaiveMean", "params": {}}],
           "combine": "best", "windows": 6, "step": 1}
    cov_window(tmp_path, {"ensemble": ens, "model": ens["models"][0]}, second=True)
    p = pd.read_csv(tmp_path / "past.csv")
    p[(p.id == "a") | (p.t >= "2021-09-01")].to_csv(tmp_path / "past.csv", index=False)
    r = subprocess.run([sys.executable, str(HERE / "forecast.py"), str(tmp_path)], capture_output=True, text=True,
                       env={**os.environ, "RECIPE": str(tmp_path / "r.yaml")})
    assert r.returncode == 0, r.stderr[-2000:]


def test_no_series_long_enough_gets_the_fallback_with_target_steps(tmp_path):
    # every series (48 points) is shorter than the model needs (60 lags): the training list is empty, so the target
    # steps (a Scaler, as the zero run gives neural models) must not run on it; every series gets the fallback forecast
    fc, m = window(tmp_path, {"model": {"class": "LinearRegressionModel", "params": {"lags": 60}},
                              "target": [{"darts": {"class": "Scaler"}}]})
    assert m.method.str.startswith("fallback: history").all(), m
    assert fc[fc.id == "a"].y.tolist() == [1, 2, 3, 4, 5, 6]


def test_a_foundation_model_forecasts_a_series_shorter_than_its_context_plus_horizon(tmp_path):
    # a zero-shot model is not trained on the task: it needs its shortest context (16), not context + horizon (16 + 6 =
    # 22, darts' min_train_series_length for training). 20 points: its own forecast; a trained model keeps the fallback
    recipe = {"model": {"class": "Chronos2Model", "params": {"input_chunk_length": [16, 512], "output_chunk_length": 6}}}
    (tmp_path / "r.yaml").write_text("")
    window(tmp_path, recipe)
    p = pd.read_csv(tmp_path / "past.csv")
    p.groupby("id").tail(20).to_csv(tmp_path / "past.csv", index=False)
    r = subprocess.run([sys.executable, str(HERE / "forecast.py"), str(tmp_path)], capture_output=True, text=True,
                       env={**os.environ, "RECIPE": str(tmp_path / "r.yaml")})
    assert r.returncode == 0, r.stderr[-2000:]
    m = pd.read_csv(tmp_path / "methods.csv")
    assert not m.method.str.startswith("fallback").any(), m


def test_an_output_chunk_longer_than_the_horizon_is_cut_to_the_horizon(tmp_path):
    # the zero run rounds a patch model's output_chunk_length up to whole patches (zero_run.recipe_for): the forecast
    # still holds exactly the horizon's steps, the first of them right after the cut
    fc, m = window(tmp_path, {"model": {"class": "LinearRegressionModel", "params": {"lags": 12, "output_chunk_length": 8}}})
    assert fc.groupby("id").size().tolist() == [6, 6] and (m.method == "model").all(), m
    assert fc[fc.id == "a"].t.iloc[0].startswith("2024-01-01")


def test_random_forest_uses_all_cores_unless_told(tmp_path, monkeypatch):
    sys.path.insert(0, str(HERE))
    import forecast
    import pytest
    import settings
    rf = {"class": "RandomForestModel", "params": {"lags": 3}}
    monkeypatch.chdir(tmp_path)  # the task folder: its settings.yaml
    with pytest.raises(SystemExit, match="slow"):  # off by default
        forecast.make_model(rf, {"cfg": {}})
    settings.save(tmp_path, dict(settings.DEFAULT, allow_slow=True))
    assert forecast.make_model(rf, {"cfg": {}}).model.n_jobs == -1
    assert forecast.make_model(rf, {"cfg": {"fit": {"n_jobs": 2}}}).model.n_jobs == 2


def test_zero_run_scales_the_target_of_neural_models(tmp_path, monkeypatch):
    # a torch net on a raw target in the thousands forecasts near zero; the zero run gives neural models a Scaler
    sys.path.insert(0, str(HERE))
    from zero_run import recipe_for
    base = yaml.safe_load((HERE / "train_config.yaml").read_text())
    meta = {"horizon": 6, "seasonality": 12}  # no freq: no calendar
    spec = {"model": {"class": "TSMixerModel", "params": {"input_chunk_length": 12, "output_chunk_length": "H",
                                                          "n_epochs": 5, "random_state": 0}}}
    r = recipe_for(spec, base, meta, "neural")
    assert r["target"] == [{"darts": {"class": "Scaler"}}]
    assert recipe_for(spec, base, meta, "trees")["target"] == []
    monkeypatch.chdir(tmp_path)  # forecast.py reads the task's settings.yaml from its cwd: neural models are slow
    (tmp_path / "settings.yaml").write_text("allow_slow: true\n")
    fc, _ = window(tmp_path, {**r, "fit": {**r["fit"], "accelerator": "cpu"}}, scale=1000.0)
    level = fc[fc.id == "a"].y.mean()
    assert 1000 < level < 13000, level  # a's values are 1000..12000


def test_one_sample_forecasts_get_the_quantile_columns(tmp_path):
    # a point model (one sample) on a task with quantile levels: every series has the columns, each the point forecast
    # (a fallback series without them gave forecast.csv NaN rows next to sampled series)
    fc, _ = window(tmp_path, {"model": {"class": "NaiveSeasonal", "params": {"K": 12}}}, quantile_levels=[0.1, 0.9])
    assert not fc.isna().any().any() and (fc["y|0.1"] == fc.y).all() and (fc["y|0.9"] == fc.y).all()


def test_an_unknown_recipe_key_is_refused(tmp_path):
    import pytest
    with pytest.raises(AssertionError, match="unknown key.*ensamble, series.fil"):
        window(tmp_path, {"model": {"class": "NaiveSeasonal", "params": {"K": 12}}, "ensamble": {"models": []},
                          "series": {"fil": "zero"}})


def test_tune_refits_only_the_member_it_changes(tmp_path, monkeypatch):
    # a grid over member 0's K in a 2-member ensemble: member 1 (NaiveDrift) is fitted once per inner origin, not per
    # candidate; the tuned forecast equals a run without the cache
    ens = {"models": [{"class": "NaiveSeasonal", "params": {"K": 1}}, {"class": "NaiveDrift", "params": {}}],
           "combine": "mean"}
    recipe = {"ensemble": ens, "model": ens["models"][0],
              "tune": {"method": "grid", "space": {"ensemble.models.0.params.K": [1, 5, 12]}, "windows": 2}}
    fc, _ = window(tmp_path, recipe)  # forecast.py in its own process: no cache shared with this test
    sys.path.insert(0, str(HERE))
    import forecast
    monkeypatch.chdir(tmp_path)
    fits = []
    real = forecast.fit_predict
    monkeypatch.setattr(forecast, "fit_predict", lambda spec, *a: fits.append(spec["class"]) or real(spec, *a))
    meta = json.loads((tmp_path / "task.json").read_text())
    best = forecast.tune(recipe, meta, tmp_path)
    assert best["ensemble"]["models"][0]["params"]["K"] == 12
    assert fits.count("NaiveDrift") == 2 and fits.count("NaiveSeasonal") == 6, fits
    out, _, _ = forecast.combine_all(best, forecast.load(tmp_path, meta, best), meta, tmp_path)
    assert np.allclose(out["a"]["y"], fc[fc.id == "a"].y)


def test_naive_seasonal_without_k_takes_the_season(tmp_path):
    fc, _ = window(tmp_path, {"model": {"class": "NaiveSeasonal", "params": {}}})  # darts alone: K=1, all 12s
    assert fc[fc.id == "a"].y.tolist() == [1, 2, 3, 4, 5, 6]


def test_a_model_failed_in_the_zero_run_is_refused(tmp_path):
    window(tmp_path, {"model": {"class": "NaiveSeasonal", "params": {"K": 12}}})  # the window's files
    (tmp_path / "zero/statistical").mkdir(parents=True)
    (tmp_path / "zero/statistical/results.json").write_text(json.dumps({"models": [
        {"model": "AutoETS", "class": "StatsForecastModel", "status": "failed: ValueError: boom"},
        {"model": "AutoTheta", "class": "StatsForecastModel", "status": "ok"}]}))
    (tmp_path / "recipes").mkdir()

    def run(inner):
        (tmp_path / "recipes/statistical.yaml").write_text(yaml.safe_dump(
            {"model": {"class": "StatsForecastModel", "params": {"model": inner, "model_kwargs": {"season_length": 12}}}}))
        return subprocess.run([sys.executable, str(HERE / "forecast.py"), "."], cwd=tmp_path, capture_output=True,
                              text=True, check=False, env={**os.environ, "RECIPE": "recipes/statistical.yaml"})
    r = run("AutoETS")
    assert r.returncode and "AutoETS) failed in this family's zero run (failed: ValueError: boom" in r.stderr, r.stderr
    assert run("AutoTheta").returncode == 0


def test_zero_run_calendar_by_default(tmp_path):
    sys.path.insert(0, str(HERE))
    from zero_run import calendar, recipe_for, write_table
    assert calendar("D")["datetime_attribute"]["future"] == ["dayofweek", "day", "month", "week"]
    assert calendar("D")["cyclic"]["future"] == ["dayofweek", "month"]
    assert calendar("h")["datetime_attribute"]["future"] == ["hour", "dayofweek"]
    assert calendar("W-SUN")["datetime_attribute"]["future"] == ["week", "month"]
    assert calendar("MS")["datetime_attribute"]["future"] == ["month"]
    assert calendar("QS")["datetime_attribute"]["future"] == ["quarter"] and calendar("YS") is None
    base = yaml.safe_load((HERE / "train_config.yaml").read_text())
    meta = {"horizon": 14, "seasonality": 7, "freq": "D", "static_columns": ["type"], "known_dynamic_columns": []}
    tree = recipe_for({"model": {"class": "LightGBMModel", "params": {"lags": "L"}}}, base, meta, "trees")
    p = tree["model"]["params"]
    assert p["add_encoders"] == calendar("D") and p["lags_future_covariates"] == list(range(-7, 8))
    assert tree["covariates"]["static"] and not base["covariates"]["static"]
    assert tree["target"] == [{"level_scale": {}}] and not base["target"]  # trees learn relative to the recent level
    chronos = recipe_for({"model": {"class": "Chronos2Model", "params": {"output_chunk_length": "H"}}}, base, meta,
                         "foundation")
    assert chronos["model"]["params"]["add_encoders"] == calendar("D") and not chronos["covariates"]["static"]
    for cls, fam in (("TimesFM2p5Model", "foundation"), ("NHiTSModel", "neural")):  # no future covariates
        spec = {"model": {"class": cls, "params": {"output_chunk_length": "H"}}}
        assert "add_encoders" not in recipe_for(spec, base, meta, fam)["model"]["params"]
    assert "add_encoders" not in recipe_for({"model": {"class": "StatsForecastModel", "params": {}}}, base, meta,
                                            "statistical")["model"]["params"]
    write_table(tmp_path, {"family": "trees", "windows": 2, "simple_baselines": None, "best": "LightGBM", "metric": "MAE",
                           "calendar": {"model": "LightGBM", "score": 1.1, "status": "ok"},
                           "level": {"model": "LightGBM", "score": 1.05, "status": "ok"},
                           "models": [{"model": "LightGBM", "class": "LightGBMModel", "score": 1.0, "spread": 0.1,
                                       "minutes": 0.1, "status": "ok"}]})
    assert "Calendar off: LightGBM without the calendar covariates (add_encoders) scores 1.1 (with them: 1.0)" in (
        tmp_path / "RESULTS.md").read_text()
    assert "Level off: LightGBM without the target step level_scale scores 1.05 (with it: 1.0)" in (
        tmp_path / "RESULTS.md").read_text()


def test_level_scale_round_trip_cut_and_zero_level():
    sys.path.insert(0, str(HERE))
    from darts import TimeSeries
    from stages.target import STEPS
    fwd, inv = STEPS["level_scale"]
    full = np.arange(1.0, 31.0)
    y = TimeSeries.from_values(full[:-5].astype(np.float32))  # the history up to the cut; full[-5:] comes after it
    zero = TimeSeries.from_values(np.r_[np.ones(20), np.zeros(5)].astype(np.float32))  # level ~0 at the cut
    ys, sc = fwd([y, zero], None, {"window": 4}, {"horizon": 5})
    assert np.isclose(sc[0][0], full[21:25].mean())  # only the last 4 values before the cut
    assert sc[1][0] == 1.0 and np.allclose(ys[1].values(), zero.values())  # left as it is
    back = inv(ys, sc, {"window": 4}, {"horizon": 5})
    assert np.allclose(back[0].values(), y.values()) and np.allclose(back[1].values(), zero.values())
    assert np.isclose(fwd([y], None, {}, {"horizon": 5})[1][0][0], full[20:25].mean())  # default window: the horizon


def test_blend_is_the_weighted_mean_of_its_members(tmp_path):
    # two recipes and a script member; paths relative to the blend file's folder (tmp_path)
    a, _ = window(tmp_path, {"model": {"class": "NaiveSeasonal", "params": {"K": 12}}})
    b, _ = window(tmp_path, {"model": {"class": "NaiveMean", "params": {}}})
    (tmp_path / "a.yaml").write_text(yaml.safe_dump({"model": {"class": "NaiveSeasonal", "params": {"K": 12}}}))
    (tmp_path / "b.yaml").write_text(yaml.safe_dump({"model": {"class": "NaiveMean", "params": {}}}))
    (tmp_path / "s.py").write_text("import sys, pandas as pd\nw = sys.argv[1]\n"
                                   "pd.read_csv(w + '/future.csv').assign(y=100.0).to_csv(w + '/forecast.csv', index=False)\n")
    fc, _ = window(tmp_path, {"blend": [{"recipe": "a.yaml", "weight": 1}, {"recipe": "b.yaml", "weight": 2},
                                        {"script": "s.py", "weight": 1}]})
    assert np.allclose(fc.y, (a.y + 2 * b.y + 100) / 4)


def test_blend_combine_median_and_by_horizon(tmp_path):
    # three script members at 1, 2 and 10: the weighted median, and other weights on steps 1-2
    for v in (1, 2, 10):
        (tmp_path / f"s{v}.py").write_text("import sys, pandas as pd\nw = sys.argv[1]\n"
                                           f"pd.read_csv(w + '/future.csv').assign(y={v}.0).to_csv(w + '/forecast.csv', "
                                           "index=False)\n")
    members = [{"script": f"s{v}.py", "weight": w} for v, w in ((1, 1), (2, 1), (10, 1))]
    (tmp_path / "methods.csv").write_text("x\n")  # script members write no methods.csv; window() reads one
    fc, _ = window(tmp_path, {"blend": members, "combine": "median"})
    assert (fc.y == 2).all()
    fc, _ = window(tmp_path, {"blend": members, "combine": "median",
                              "by_horizon": [{"steps": [1, 2], "weights": [0, 0, 1]}]})
    step = fc.groupby("id").cumcount() + 1
    assert (fc.y[step <= 2] == 10).all() and (fc.y[step > 2] == 2).all()
    fc, _ = window(tmp_path, {"blend": members})
    assert np.allclose(fc.y, 13 / 3)  # the default stays the weighted mean


def test_known_lags_and_group_ends():
    sys.path.insert(0, str(HERE))
    from forecast import group_ends, known_lags
    assert known_lags([-7, 0, 7], 28) == list(range(-7, 35)) and known_lags([0], 1) == [0]
    assert known_lags({"a": [0], "b": [-1, 1]}, 3) == {"a": [0, 1, 2], "b": [-1, 0, 1, 2, 3]}
    assert group_ends(1) == [1] and group_ends(2) == [1, 2] and group_ends(24) == [1, 3, 7, 15, 24]
    assert group_ends(365) == [1, 3, 7, 15, 31, 63, 127, 255, 365]


def test_groups_stitch_each_step_from_its_own_group(monkeypatch):
    sys.path.insert(0, str(HERE))
    import forecast
    from darts import TimeSeries

    def fake(spec, units, ys, ctx):  # every model forecasts its own output_chunk_length on every step
        n = ctx["horizon"] + max(u["gap"] for u in units)
        return [TimeSeries.from_values(np.full(n, float(spec["params"]["output_chunk_length"]))) for _ in units]
    monkeypatch.setattr(forecast, "fit_predict", lambda spec, *a: (fake if spec.get("horizon_models") == "one"
                                                                   else forecast.fit_predict_groups)(spec, *a))
    units = [{"gap": 0}, {"gap": 2}]
    out = forecast.fit_predict_groups({"class": "LightGBMModel", "params": {}, "horizon_models": "groups"}, units,
                                      [None, None], {"horizon": 10})
    assert out[0].values().ravel().tolist() == [1, 3, 3, 7, 7, 7, 7, 10, 10, 10, 10, 10]
    assert out[1].values().ravel()[2:].tolist() == [1, 3, 3, 7, 7, 7, 7, 10, 10, 10]  # own steps start after the gap


def day_window(d, model, n=400, h=28):
    """One daily series y = 10 + 100 x, x a known 0/1 column (future known): the forecast must follow x on its day."""
    rng = np.random.default_rng(0)
    ts = pd.date_range("2020-01-01", periods=n + h, freq="D")
    x = rng.integers(0, 2, n + h).astype(float)
    pd.DataFrame({"id": "a", "t": ts[:n], "y": 10 + 100 * x[:n] + rng.normal(0, 1, n), "x": x[:n]}).to_csv(
        d / "past.csv", index=False)
    pd.DataFrame({"id": "a", "t": ts[n:], "x": x[n:]}).to_csv(d / "future.csv", index=False)
    (d / "task.json").write_text(json.dumps({"id_column": "id", "timestamp_column": "t", "target_columns": ["y"],
                                             "freq": "D", "horizon": h, "seasonality": 7, "metric": "MAE",
                                             "known_dynamic_columns": ["x"], "past_dynamic_columns": []}))
    (d / "r.yaml").write_text(yaml.safe_dump({"model": model}))
    r = subprocess.run([sys.executable, str(HERE / "forecast.py"), str(d)], capture_output=True, text=True,
                       env={**os.environ, "RECIPE": str(d / "r.yaml")})
    assert r.returncode == 0, r.stderr[-2000:]
    return np.corrcoef(pd.read_csv(d / "forecast.csv").y, x[n:])[0, 1]


def test_known_column_lands_on_its_own_day(tmp_path):
    # the recipe's window is days around the forecast day; Darts' raw lags [-7..7] gave corr -0.23 here (one model for
    # 28 steps reads them 27 days early)
    lgb = {"class": "LightGBMModel", "params": {"lags": 14, "lags_future_covariates": list(range(-7, 8)),
                                                "output_chunk_length": 28, "multi_models": False, "verbose": -1,
                                                "random_state": 0}}
    for spec in (lgb, {**lgb, "horizon_models": "groups"},
                 {**lgb, "params": {**lgb["params"], "multi_models": True, "lags_future_covariates": [0]}},
                 {**lgb, "params": {**lgb["params"], "output_chunk_length": 10}}):  # chunks of 10 over 28 steps
        assert day_window(tmp_path, spec) > 0.95, spec


def test_a_branch_keeps_the_zero_runs_horizon_models(tmp_path):
    lgb = {"class": "LightGBMModel", "params": {"lags": 7, "output_chunk_length": 28, "multi_models": False,
                                                "verbose": -1}}
    day_window(tmp_path, lgb)  # the window's files
    (tmp_path / "zero/trees").mkdir(parents=True)
    (tmp_path / "zero/trees/results.json").write_text(json.dumps({"horizon_models": "groups", "models": []}))
    (tmp_path / "recipes").mkdir()

    def run(model):
        (tmp_path / "recipes/trees.yaml").write_text(yaml.safe_dump({"model": model}))
        return subprocess.run([sys.executable, str(HERE / "forecast.py"), "."], cwd=tmp_path, capture_output=True,
                              text=True, check=False, env={**os.environ, "RECIPE": "recipes/trees.yaml"})
    r = run(lgb)
    assert r.returncode and "zero run chose groups" in r.stderr, r.stderr
    assert run({**lgb, "horizon_models": "groups"}).returncode == 0
    r = run({"class": "NaiveSeasonal", "params": {}, "horizon_models": "groups"})
    assert r.returncode and "for lag models" in r.stderr, r.stderr


def test_zero_run_picks_horizon_models():
    sys.path.insert(0, str(HERE))
    from zero_run import pick_way
    one, groups = {"model": "LightGBM", "score": 1.0}, {"model": "LightGBM-groups", "score": 0.9}
    assert pick_way(one, groups) == ("groups", {"model": "LightGBM", "one": 1.0, "groups": 0.9})
    assert pick_way(one, {**groups, "score": 1.0})[0] == "one"  # a tie: the cheaper one
    assert pick_way({**one, "score": None}, groups)[0] == "groups"
    assert pick_way(one, {**groups, "score": None})[0] == "one"


def test_zero_run_reports_forecast_columns_at_their_actual_values(tmp_path):
    sys.path.insert(0, str(HERE))
    from zero_run import write_table
    write_table(tmp_path, {"family": "trees", "windows": 2, "simple_baselines": None, "best": "LightGBM", "metric": "MAE",
                           "known_bounds": {"model": "LightGBM", "source": {"temp": "actual"}, "other": "naive",
                                            "status": "ok", "score": 1.5},
                           "models": [{"model": "LightGBM", "class": "LightGBMModel", "score": 0.9, "spread": 0.1,
                                       "minutes": 0.1, "status": "ok"}]})
    md = (tmp_path / "RESULTS.md").read_text()
    assert "temp: actual" in md and "optimistic" in md and "lower bound) LightGBM scores 1.5 (above: 0.9)" in md


def test_catboost_lags_are_thinned(tmp_path):
    sys.path.insert(0, str(HERE))
    from forecast import known_lags, thin_path
    path = thin_path(known_lags(list(range(-7, 8)), 168), 168, 24)  # 182 lags -> 47: own day +-7 and a day before
    assert len(path) == 47 and set(range(136, 175)) <= set(path) and min(path) == -7
    day = known_lags(list(range(-7, 8)), 24)
    assert thin_path(day, 24, 24) == day  # a path no longer than a season: kept
    cb = {"class": "CatBoostModel", "params": {"lags": 14, "lags_future_covariates": list(range(-7, 8)),
                                               "output_chunk_length": 28, "multi_models": False, "verbose": 0,
                                               "random_state": 0, "iterations": 200}}
    for spec in (cb, {**cb, "horizon_models": "groups"}):  # thinned, the known column still lands on its own day
        assert day_window(tmp_path, spec) > 0.95, spec


def test_quantile_samples_are_the_model_quantiles_without_randomness(capsys):
    # a foundation model's direct quantiles become samples at equal probability steps: the middle one is the 0.5
    # level exactly, the outer levels hold beyond the model's grid (with a note), the likelihood's order is respected
    sys.path.insert(0, str(HERE))
    from darts import TimeSeries
    from forecast import quantile_samples
    t = pd.date_range("2024-01-01", periods=3, freq="D")
    y = TimeSeries.from_times_and_values(t, np.zeros((3, 1)), columns=["y"])
    levels = [0.9, 0.1, 0.5]  # Darts writes the columns in the likelihood's order
    v = np.array([[13.0, 11.0, 12.0], [23.0, 21.0, 22.0], [33.0, 31.0, 32.0]])  # q0.9, q0.1, q0.5 per step
    p = TimeSeries.from_times_and_values(t, v, columns=["y_q0.900", "y_q0.100", "y_q0.500"])
    a = quantile_samples([p], levels, [y], 200, {"quantile_levels": [0.01, 0.5]})[0].all_values()
    b = quantile_samples([p], levels, [y], 200, {})[0].all_values()
    assert a.shape == (3, 1, 201) and np.array_equal(a, b)
    assert np.allclose(np.median(a, axis=2)[:, 0], [12, 22, 32])
    assert np.allclose(np.quantile(a, 0.01, axis=2)[:, 0], [11, 21, 31])  # held at the outer level
    assert "[0.01] lie outside" in capsys.readouterr().err


def test_foundation_quantiles_in_one_pass(tmp_path):
    # Chronos-2 with QuantileRegression: forecast.py takes the quantiles of one pass; its point is the 0.5 level
    import pytest
    from huggingface_hub import try_to_load_from_cache
    if not isinstance(try_to_load_from_cache("amazon/chronos-2", "config.json"), str):
        pytest.skip("Chronos-2 weights not in the Hugging Face cache")
    qr = {"class": "QuantileRegression", "params": {"quantiles": [0.1, 0.5, 0.9]}}
    spec = {"model": {"class": "Chronos2Model", "params": {"input_chunk_length": [16, 512], "output_chunk_length": 6,
                                                           "likelihood": qr}}}
    fc, _ = window(tmp_path, spec, metric="WQL", quantile_levels=[0.1, 0.5, 0.9])
    fc2, _ = window(tmp_path, spec, metric="WQL", quantile_levels=[0.1, 0.5, 0.9])
    assert np.allclose(fc.y, fc["y|0.5"]) and (fc["y|0.1"] < fc["y|0.9"]).all()
    assert fc.equals(fc2)  # no random draws


def test_zero_run_asks_foundation_models_for_quantiles_when_the_task_scores_them():
    # a task with quantile levels: each foundation model gets QuantileRegression over its own levels (zero_models.yaml),
    # so its quantile columns carry the model's spread; without them it keeps its plain median
    sys.path.insert(0, str(HERE))
    from zero_run import recipe_for
    base = yaml.safe_load((HERE / "train_config.yaml").read_text())
    zm = yaml.safe_load((HERE / "zero_models.yaml").read_text())["foundation"]
    meta = {"horizon": 6, "seasonality": 12}
    for name, entry in zm.items():
        p = recipe_for(entry, base, {**meta, "quantile_levels": [0.1, 0.5, 0.9]}, "foundation")["model"]["params"]
        assert p["likelihood"] == {"class": "QuantileRegression", "params": {"quantiles": entry["quantiles"]}}, name
        assert "likelihood" not in recipe_for(entry, base, meta, "foundation")["model"]["params"], name


def test_zero_run_near_tie_places(tmp_path):
    sys.path.insert(0, str(HERE))
    from zero_run import near_tie, write_table
    row = lambda m, s: {"model": m, "class": "X", "score": s, "spread": None, "minutes": 0.1, "status": "ok"}
    rows = [row("A", 1.00), row("B", 1.04), row("C", 1.049), row("D", 1.01), row("E", None)]
    assert near_tie(rows) == ["A", "D", "B"]  # at most 3, best first
    assert near_tie([row("A", 1.0), row("B", 1.2)]) == []  # the best stands alone
    write_table(tmp_path, {"family": "trees", "windows": 2, "simple_baselines": None, "best": "A", "metric": "MAE",
                           "near_tie": near_tie(rows), "models": rows})
    assert "Near tie: 1. A, 2. D, 3. B are within 5% of the best score" in (tmp_path / "RESULTS.md").read_text()


class FakeFoundation:
    """A stand-in for a zero-shot model whose forecast is not odd in its input (f(-x) != -f(x)): the point is
    last * (1 + 0.01 step) + 1; with quantiles (columns in the order [0.9, 0.1, 0.5]) 1 below and 3 above it; with
    samples 0, 1 and 5 above it. predicted: the series each predict call saw."""
    supports_past_covariates = supports_future_covariates = False
    supports_probabilistic_prediction = False

    def __init__(self, samples=False):
        self.supports_probabilistic_prediction = samples
        self.likelihood = type("QR", (), {"quantiles": [0.9, 0.1, 0.5]})()
        self.predicted = []

    def fit(self, **kw):
        return self

    def predict(self, n, series, num_samples=1, predict_likelihood_parameters=False):
        from darts import TimeSeries
        self.predicted.append(series)
        out = []
        for y in series:
            t = pd.date_range(y.end_time() + y.freq, periods=n, freq=y.freq)
            pt = float(y.all_values()[-1, 0, 0]) * (1 + 0.01 * np.arange(1, n + 1)) + 1
            if predict_likelihood_parameters:
                v = np.stack([pt + 3, pt - 1, pt], axis=1)
            else:
                v = (pt[:, None, None] + np.array([0.0, 1.0, 5.0])) if num_samples > 1 else pt[:, None]
            out.append(TimeSeries.from_times_and_values(t, v.astype(np.float32)))
        return out


def flip_run(monkeypatch, model, flip, h, ns=None, quantiles=False, zero_shot=True):
    sys.path.insert(0, str(HERE))
    import forecast
    from darts import TimeSeries
    monkeypatch.setattr(forecast, "make_model", lambda spec, ctx: model)
    monkeypatch.setattr(forecast, "foundation", lambda m: zero_shot and m is model)
    monkeypatch.setattr(forecast, "direct_quantiles", lambda m: quantiles)
    t = pd.date_range("2024-01-01", periods=600, freq="h")
    ys = [TimeSeries.from_times_and_values(t, (np.arange(600) % 24 + 10.0 * k).astype(np.float32)[:, None])
          for k in (1, 2)]
    spec = {"class": "TimesFM2p5Model", "params": {}, **({"flip": True} if flip else {})}
    cfg = {"predict": {"num_samples": ns}} if ns else {}
    preds = forecast.fit_predict(spec, [{"gap": 0, "past": None, "future": None}] * 2, ys, {"horizon": h, "cfg": cfg})
    lasts = np.array([float(y.all_values()[-1, 0, 0]) for y in ys])
    return [p.all_values() for p in preds], lasts


def test_flip_point_is_half_the_difference_of_x_and_minus_x(monkeypatch):
    # TimesFM-2.5 flip (Google's force_flip_invariance): point = (f(x) - f(-x)) / 2, here last * (1 + 0.01 step);
    # horizon 168 past the short head's 128 (Darts' own steps happen inside one predict call)
    m = FakeFoundation()
    preds, lasts = flip_run(monkeypatch, m, True, 168)
    steps = 1 + 0.01 * np.arange(1, 169)
    for v, last in zip(preds, lasts):
        assert v.shape == (168, 1, 1) and np.allclose(v[:, 0, 0], last * steps, rtol=1e-5)
    assert len(m.predicted) == 2 and np.array_equal(m.predicted[1][0].values(), -m.predicted[0][0].values())


def test_flip_quantiles_pair_level_k_with_level_1_minus_k(monkeypatch):
    # the long head's quantiles (horizon 168): level k = (q_k(x) - q_(1-k)(-x)) / 2, so the spread 1 below and 3
    # above becomes 2 either side; without the reversal it would collapse to the point
    preds, lasts = flip_run(monkeypatch, FakeFoundation(), True, 168, ns=200, quantiles=True)
    steps = 1 + 0.01 * np.arange(1, 169)
    for v, last in zip(preds, lasts):
        mid = last * steps
        assert v.shape == (168, 1, 201)
        assert np.allclose(np.median(v, axis=2)[:, 0], mid, rtol=1e-5)
        assert np.allclose(v.min(axis=2)[:, 0], mid - 2, rtol=1e-5)
        assert np.allclose(v.max(axis=2)[:, 0], mid + 2, rtol=1e-5)


def test_flip_samples_pair_by_rank(monkeypatch):
    # sampled forecasts: the sorted samples of f(x) with the sorted samples of -f(-x), the same pairing of k and 1-k
    preds, lasts = flip_run(monkeypatch, FakeFoundation(samples=True), True, 24, ns=3)
    steps = 1 + 0.01 * np.arange(1, 25)
    for v, last in zip(preds, lasts):
        assert np.allclose(v[:, 0, :], last * steps[:, None] + np.array([-2.5, 0.0, 2.5]), rtol=1e-5)


def test_without_flip_the_model_predicts_once(monkeypatch):
    m = FakeFoundation()
    preds, lasts = flip_run(monkeypatch, m, False, 24)
    assert len(m.predicted) == 1 and np.allclose(preds[0][:, 0, 0], lasts[0] * (1 + 0.01 * np.arange(1, 25)) + 1)


def test_flip_is_for_zero_shot_models_only(monkeypatch):
    # a model fitted on x would forecast -x it never saw: flip is refused there
    import pytest
    with pytest.raises(SystemExit, match="flip"):
        flip_run(monkeypatch, FakeFoundation(), True, 24, zero_shot=False)


def test_zero_run_flips_timesfm_2p5_only():
    sys.path.insert(0, str(HERE))
    from zero_run import recipe_for
    base = yaml.safe_load((HERE / "train_config.yaml").read_text())
    zm = yaml.safe_load((HERE / "zero_models.yaml").read_text())
    flipped = [n for fam, ms in zm.items() if isinstance(ms, dict) for n, e in ms.items() if isinstance(e, dict)
               and "model" in e and recipe_for(e, base, {"horizon": 168, "seasonality": 24}, fam)["model"].get("flip")]
    assert flipped == ["TimesFM-2.5"]


def test_autoces_forecasts_a_constant_series(tmp_path):
    # statsforecast's AutoCES fits a constant series as Naive and returns that model from fit; Darts kept the unfitted
    # AutoCES and failed ('AutoCES' object has no attribute 'model_'), losing the forecast of every series
    ces = {"model": {"class": "StatsForecastModel", "params": {"model": "AutoCES", "model_kwargs": {"season_length": 12}}}}
    b = np.tile(np.arange(12, dtype=float), 4) + 1 + np.random.default_rng(0).normal(0, 0.3, 48)  # AutoCES finds no
    # model for the exact saw of window's b ('no model able to be fitted'), another failure than this one
    fc, _ = window(tmp_path, ces, a_y=np.full(48, 5.0), b_y=b)
    assert fc[fc.id == "a"].y.tolist() == [5.0] * 6
    assert fc[fc.id == "b"].y.notna().all()


def test_theta_takes_additive_seasonality_on_a_series_with_zeros(tmp_path):
    # darts' Theta and FourTheta default to multiplicative seasonality, which refuses zero and negative values: such a
    # series takes the additive mode (as statsforecast's Theta and darts' own FourTheta search do), the others keep theirs
    y = np.tile(np.arange(12, dtype=float), 4)  # one zero a year
    for cls in ("Theta", "FourTheta"):
        fc, _ = window(tmp_path, {"model": {"class": cls, "params": {"seasonality_period": 12}}}, a_y=y)
        assert fc.y.notna().all(), cls


def test_autoarima_takes_known_columns_equal_on_the_history(tmp_path):
    # known columns equal on a series' history (a closed day, a planned closed day) made AutoARIMA's xreg rank
    # deficient and lost the model ('xreg is rank deficient'; two such columns trip it or not by rounding, three always
    # do): there the copies say nothing the first column does not, and the future, where they differ, is not fitted
    rng = np.random.default_rng(0)
    n, h = 200, 14
    ts = pd.date_range("2020-01-01", periods=n + h, freq="D")
    x = rng.integers(0, 2, n + h).astype(float)
    x2 = np.r_[x[:n], np.zeros(h)]  # in the future the copies differ
    cols = {"x": x, "x2": x2, "x3": x2}
    pd.DataFrame({"id": "a", "t": ts[:n], "y": 10 + 100 * x[:n] + rng.normal(0, 1, n), **{k: v[:n] for k, v in
                                                                                         cols.items()}}
                 ).to_csv(tmp_path / "past.csv", index=False)
    pd.DataFrame({"id": "a", "t": ts[n:], **{k: v[n:] for k, v in cols.items()}}).to_csv(tmp_path / "future.csv",
                                                                                         index=False)
    (tmp_path / "task.json").write_text(json.dumps({
        "id_column": "id", "timestamp_column": "t", "target_columns": ["y"], "freq": "D", "horizon": h,
        "seasonality": 7, "metric": "MAE", "known_dynamic_columns": list(cols), "past_dynamic_columns": []}))
    (tmp_path / "r.yaml").write_text(yaml.safe_dump({"model": {"class": "StatsForecastModel", "params": {
        "model": "AutoARIMA", "model_kwargs": {"season_length": 7}}}}))
    r = subprocess.run([sys.executable, str(HERE / "forecast.py"), str(tmp_path)], capture_output=True, text=True,
                       env={**os.environ, "RECIPE": str(tmp_path / "r.yaml")})
    assert r.returncode == 0, r.stderr[-2000:]
    assert np.corrcoef(pd.read_csv(tmp_path / "forecast.csv").y, x[n:])[0, 1] > 0.95


def test_independent_keeps_the_exact_future():
    # of known columns equal on the history, the one whose future is exact (deterministic) is kept before an estimate
    # held from the cut (as_of), whatever their order; between two of a kind, the first
    sys.path.insert(0, str(HERE))
    import forecast
    from darts import TimeSeries
    x = np.tile([0.0, 1.0, 0.0, 0.0, 1.0], 8)
    c = TimeSeries.from_times_and_values(pd.date_range("2020-01-01", periods=40, freq="D"), np.c_[x, x, x],
                                         columns=["closed", "closed_planned", "closed_copy"])
    y = c["closed"][:30]
    kept = forecast.independent(c, y, {"closed": "as_of", "closed_planned": "deterministic"})
    assert list(kept.components) == ["closed_planned"]
    assert list(forecast.independent(c, y, {}).components) == ["closed"]
    kept = forecast.independent(c, y, {"closed": "forecast", "closed_planned": "as_of", "closed_copy": "deterministic"})
    assert list(kept.components) == ["closed_copy"]  # deterministic before forecast before as_of
    kept = forecast.independent(c, y, {"closed": "as_of", "closed_planned": "forecast"})
    assert list(kept.components) == ["closed_copy"]  # no kind: deterministic


def member_ctx(meta, cfg):
    return {"horizon": meta["horizon"], "season": max(1, meta["seasonality"]), "cfg": cfg, "metric": meta["metric"],
            "quantile_levels": [], "known_kind": {}}


def test_member_cache_keeps_the_store_a_learned_combine_needs(tmp_path):
    # a tune grid over ensemble.combine: mean and median read no inner-window store, stacking does. A member cached
    # for mean is reused for median, but not handed to stacking without its store (it would score as equal weights)
    sys.path.insert(0, str(HERE))
    import forecast
    window(tmp_path, {"model": {"class": "NaiveMean", "params": {}}})
    meta = json.loads((tmp_path / "task.json").read_text())
    models = [{"class": "NaiveDrift", "params": {}}, {"class": "NaiveMean", "params": {}}]
    data = forecast.load(tmp_path, meta, {})
    forecast.MEMBER_CACHE.clear()

    def member(combine):
        cfg = {"model": models[0], "ensemble": {"models": models, "combine": combine, "windows": 4}}
        return forecast.cached_member(0, models[0], data, meta, member_ctx(meta, cfg), tmp_path)
    mean = member("mean")
    assert mean[1] is None  # no store for mean
    assert member("median") is mean  # combine alone does not refit the member
    stacking = member("stacking")
    assert stacking[1], "stacking got the member cached for mean, without the inner-window store"
    assert member("inverse_error") is stacking  # both learn from the same store
