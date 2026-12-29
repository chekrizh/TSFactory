"""forecast_new.py inputs(): the future it hands forecast.py is the kind of future validation hands it (issue #3)."""
import json

import numpy as np
import pandas as pd
import pytest

from forecast_new import inputs


def task(d, hist_gaps, fut_gaps):
    """A prepared task in d: 2 daily series, known column `promo`, horizon 7; gaps = rows where promo is empty."""
    d.mkdir()
    ts = pd.date_range("2025-01-01", periods=60, freq="D")
    hist = pd.DataFrame({"id": np.repeat(["a", "b"], 60), "t": np.tile(ts, 2), "y": np.arange(120) % 7 + 1.0,
                         "promo": np.arange(120) % 3 * 10.0})
    fut = pd.DataFrame({"id": np.repeat(["a", "b"], 7), "t": np.tile(pd.date_range("2025-03-02", periods=7), 2),
                        "promo": 10.0})
    hist.loc[hist_gaps, "promo"] = np.nan
    fut.loc[fut_gaps, "promo"] = np.nan
    hist.to_csv(d / "history.csv", index=False)
    fut.to_csv(d / "future.csv", index=False)
    m = {"task_name": "t", "id_column": "id", "timestamp_column": "t", "target_columns": ["y"], "freq": "D",
         "horizon": 7, "seasonality": 7, "metric": "MAE", "known_dynamic_columns": ["promo"],
         "known_dynamic_kind": {"promo": "deterministic"}, "past_dynamic_columns": [], "static_columns": [],
         "quantile_levels": [], "history_end": "2025-03-01"}
    (d / "task.json").write_text(json.dumps(m))
    return m


def test_empty_known_cells_pass_when_validation_had_them(tmp_path):
    """The history has empty promo cells, so the validation windows' futures had them and forecast.py filled them:
    a fresh future with empty promo cells is the same kind of input, forecast as in validation, not refused."""
    m = task(tmp_path / "src", hist_gaps=[5, 17, 70], fut_gaps=[2, 9])
    (tmp_path / "out").mkdir()
    inputs(tmp_path / "src", tmp_path / "out", m)
    f = pd.read_csv(tmp_path / "out" / "future.csv")
    assert len(f) == 14 and f.promo.isna().sum() == 2  # handed over as it is: forecast.py fills it, as in validation


def test_empty_known_cells_refused_when_history_has_none(tmp_path):
    """promo is never empty in the history: no validation window had a gap there, so a gap in the new future is
    something the recipe was never checked on (e.g. a broken join): refused, as before."""
    m = task(tmp_path / "src", hist_gaps=[], fut_gaps=[2])
    (tmp_path / "out").mkdir()
    with pytest.raises(SystemExit, match=r"empty values in \['promo'\]"):
        inputs(tmp_path / "src", tmp_path / "out", m)


def test_empty_estimate_cells_refused(tmp_path):
    """An as_of column is replaced in every validation window (held at its cut), so validation never handed
    forecast.py a gap there, whatever the history has: a gap in its new future is refused."""
    m = task(tmp_path / "src", hist_gaps=[5, 17], fut_gaps=[2])
    m["known_dynamic_kind"] = {"promo": "as_of"}
    (tmp_path / "src" / "task.json").write_text(json.dumps(m))
    (tmp_path / "out").mkdir()
    with pytest.raises(SystemExit, match=r"empty values in \['promo'\]"):
        inputs(tmp_path / "src", tmp_path / "out", m)


@pytest.mark.parametrize("kind, hist_gaps, refused", [
    ("forecast", [5, 17], True), ("as_of", [5, 17], True),  # an estimate: validation never had a gap there
    ("deterministic", [5, 17], False), ("deterministic", [], True)])  # gaps as in the history pass; new ones do not
def test_prep_check_and_forecast_share_the_empty_future_rule(tmp_path, kind, hist_gaps, refused):
    """check_passport.py (at prep) and forecast_new.py (at the forecast) apply one function, so they agree."""
    import check_passport
    import forecast_new
    assert check_passport.empty_future is forecast_new.empty_future
    m = task(tmp_path / "src", hist_gaps=hist_gaps, fut_gaps=[2])
    m["known_dynamic_kind"] = {"promo": kind}
    (tmp_path / "src" / "task.json").write_text(json.dumps(m))
    at_prep = any("future.csv has empty values in ['promo']" in e for e in check_passport.check(tmp_path / "src")[0])
    (tmp_path / "out").mkdir()
    try:
        inputs(tmp_path / "src", tmp_path / "out", m)
        at_forecast = False
    except SystemExit as e:
        at_forecast = "empty values in ['promo']" in str(e)
    assert at_prep == at_forecast == refused
