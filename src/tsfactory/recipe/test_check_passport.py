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
         "known_dynamic_kind": {"hol": "deterministic"}, "validation": {"cutoffs": ["2025-04-09", "2025-04-16", "2025-04-23"], "why": "last 3 horizons"}}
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
    err, warn = make(tmp_path)  # a history shorter than a year is said, never an error
    assert err == [] and len(warn) == 1 and "less than a year" in warn[0]


def test_fewer_windows_than_asked_is_said(tmp_path):
    (tmp_path / "data").mkdir()  # settings.yaml lies in the task folder, the data folder's parent
    (tmp_path / "settings.yaml").write_text("validation:\n  checks: {windows: 40}\n")
    err, warn = make(tmp_path / "data", validation=None)
    assert err == [] and any("asked 40 windows, the history holds" in w for w in warn)



def test_windows_of_the_task_named(tmp_path):
    """A fresh prep output lies outside the task: its windows are the task's settings.yaml, not the defaults."""
    (tmp_path / "task").mkdir()
    (tmp_path / "task/settings.yaml").write_text("validation:\n  checks: {windows: 40}\n")
    (tmp_path / "out").mkdir()
    make(tmp_path / "out", validation=None)
    err, warn = check(tmp_path / "out", tmp_path / "task")
    assert err == [] and any("asked 40 windows, the history holds" in w for w in warn)
    assert not any("asked 40" in w for w in check(tmp_path / "out")[1])

@pytest.mark.parametrize("over, words", [
    ({"validation": {"cutoffs": ["2025-04-28"]}}, "after history_end"),
    ({"seasonality": 200}, "half the median series length"),
    ({"hist": lambda h: h.assign(hol=np.where(h.index % 30 == 0, "New Year", "0"))}, "text, not numbers"),
    ({"fut": lambda f: None}, "need data/future.csv"),
    ({"fut": lambda f: f.iloc[:10]}, "for 7 steps after history_end"),
    ({"fut": lambda f: f.assign(hol=np.nan), "known_dynamic_kind": {"hol": "forecast"}}, "future.csv has empty values"),
    ({"fut": lambda f: f.assign(hol=np.nan)}, "future.csv has empty values"),  # empty only in the future: an accident
    ({"history_end": "2025-04-01"}, "rows after history_end"),
    ({"known_dynamic_kind": {}}, "known_dynamic_kind must say"),
    ({"known_dynamic_kind": {"hol": "estimate"}}, "missing or wrong for: hol"),
    ({"metric": "MSE"}, "metric 'MSE' unknown"),
    ({"hist": lambda h: pd.concat([h, h.iloc[:1]])}, "repeated (id, timestamp)"),
    ({"availability": {"hol": {"lag": 2}}}, "not a past_dynamic_column"),
    ({"hist": lambda h: h.assign(y=h.y % 7, hol=(h.y % 7 == 0) * 1.0)}, "1 exactly where it is 0"),  # closed = no sales
    ({"hist": lambda h: h.assign(hol=h.y)}, "equal to it"),
    ({"hist": lambda h: h.assign(y=np.where((h.id == "b") & (h.t > "2025-04-20"), np.nan, h.y))}, "ends before the cut"),
])
def test_broken(tmp_path, over, words):
    err, _ = make(tmp_path, **over)
    assert any(words in e for e in err), err


def test_warns_unusual_season(tmp_path):
    assert any("unusual" in w for w in make(tmp_path, seasonality=10)[1])


def test_no_cutoffs_is_fine(tmp_path):
    assert make(tmp_path, validation={})[0] == []


def test_tail_gaps_allowed(tmp_path):
    late = lambda h: h.assign(y=np.where((h.id == "b") & (h.t > "2025-04-20"), np.nan, h.y))  # noqa: E731
    assert make(tmp_path, hist=late, target_tail_gaps="allowed")[0] == []


def test_vintages(tmp_path):
    ok = "id,t,issued,hol\na,2025-05-02,2025-04-30,1\n"
    late = "id,t,issued,hol\na,2025-05-02,2025-05-03,1\n"
    (tmp_path / "vintages.csv").write_text(ok)
    assert any("not as_of" in e for e in make(tmp_path)[0])  # hol is deterministic here
    assert make(tmp_path, known_dynamic_kind={"hol": "as_of"})[0] == []
    (tmp_path / "vintages.csv").write_text(late)
    assert any("after the time" in e for e in make(tmp_path, known_dynamic_kind={"hol": "as_of"})[0])


def test_target_derived_known_column_is_fine_as_of(tmp_path):
    closed = {"hist": lambda h: h.assign(y=h.y % 7, hol=(h.y % 7 == 0) * 1.0)}
    assert make(tmp_path, known_dynamic_kind={"hol": "as_of"}, **closed)[0] == []
    # a holiday flag that only sometimes meets a zero target is not read off it
    assert make(tmp_path, hist=lambda h: h.assign(y=h.y % 7, hol=(h.index % 7 == 0) * 1.0))[0] == []


def test_forecast_kind_is_accepted(tmp_path):
    assert make(tmp_path, known_dynamic_kind={"hol": "forecast"})[0] == []
    assert any("known_dynamic_kind must say" in e for e in make(tmp_path, known_dynamic_kind={"hol": "weather"})[0])
    (tmp_path / "vintages.csv").write_text("id,t,issued,hol\na,2025-05-02,2025-04-30,1\n")
    assert make(tmp_path, known_dynamic_kind={"hol": "forecast"})[0] == []  # past issues of a forecast column
    fc = {"known_dynamic_kind": {"hol": "forecast"}}
    assert make(tmp_path, **fc, known_forecast_source={"hol": "archive"})[0] == []
    assert any("not naive, archive" in e for e in make(tmp_path, **fc, known_forecast_source={"hol": "fact"})[0])
    assert any("not a forecast known" in e for e in make(tmp_path, known_forecast_source={"hol": "actual"})[0])
    (tmp_path / "vintages.csv").unlink()
    assert any("archive needs" in e for e in make(tmp_path, **fc, known_forecast_source={"hol": "archive"})[0])


def prep_md(d, *lines):
    (d / "PREP.md").write_text("# Data preparation decisions\n- metric MASE (request)\n" + "".join(l + "\n" for l in lines))


def test_prep_md_says_how_each_known_column_arrives(tmp_path):
    """With --prep (the prep stage's check), PREP.md has one line per known column: what arrives for the horizon,
    from whom, the kind (and, for a forecast column, the source); it must agree with task.json."""
    fc = {"known_dynamic_kind": {"hol": "forecast"}}
    make(tmp_path, **fc)
    assert check(tmp_path, tmp_path)[0] == []  # without --prep (forecast on new data, tsf train): no PREP.md check
    prep_md(tmp_path)
    assert any("PREP.md has no line for known column hol" in e for e in check(tmp_path, tmp_path, prep=True)[0])
    prep_md(tmp_path, "- known `hol`: on the horizon: the weather service's forecast; from: the person; kind: forecast; "
                      "source: naive")
    assert check(tmp_path, tmp_path, prep=True)[0] == []
    prep_md(tmp_path, "- known `hol`: on the horizon: the weather service's forecast; from: the person; kind: as_of")
    assert any("hol: PREP.md says kind as_of, task.json forecast" in e for e in check(tmp_path, tmp_path, prep=True)[0])
    prep_md(tmp_path, "- known `hol`: on the horizon: the weather service's forecast; from: the person; kind: forecast; "
                      "source: actual")
    assert any("hol: PREP.md says source actual, task.json naive" in e
               for e in check(tmp_path, tmp_path, prep=True)[0])
    prep_md(tmp_path, "- known `hol`: on the horizon: ; from: the person; kind: forecast; source: naive")
    assert any("PREP.md has no line for known column hol" in e for e in check(tmp_path, tmp_path, prep=True)[0])
    make(tmp_path)  # a deterministic column: no source in its line
    prep_md(tmp_path, "- known `hol`: on the horizon: the holiday calendar; from: the holidays package; kind: deterministic")
    assert check(tmp_path, tmp_path, prep=True)[0] == []


def test_known_kind_doc_names_weather_as_forecast():
    """The kit the prep agent reads must not call a weather forecast an as_of column (PREP_TASK.md: forecast)."""
    import check_passport
    doc = check_passport.check_known_kind.__doc__
    assert "weather" not in doc.split("as_of")[1].split(")")[0]
