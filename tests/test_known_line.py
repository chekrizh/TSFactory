"""tsf status: one plain line per known column saying what validation gives its future (the hand-off shows it)."""
import json

from tsfactory import cli


def test_known_lines_say_what_validation_gives_each_known_column(tmp_path):
    (tmp_path / "data").mkdir()
    (tmp_path / "data/task.json").write_text(json.dumps({
        "seasonality": 24, "known_dynamic_columns": ["hol", "temp", "rain", "closed"],
        "known_dynamic_kind": {"hol": "deterministic", "temp": "forecast", "rain": "forecast", "closed": "as_of"},
        "known_forecast_source": {"rain": "actual"}}))
    out = cli.known_lines(tmp_path)
    assert out == ["known columns (what each validation window gets for the horizon):",
                   "  hol: deterministic -> its actual future",
                   "  temp: forecast, source naive -> its seasonal-naive forecast from the cut (the last 24 steps "
                   "repeated), the lower bound of a real forecast",
                   "  rain: forecast, source actual -> its actual future (the best case: scores are optimistic)",
                   "  closed: as_of -> its value at the cut, held flat over the horizon"]
    assert cli.known_lines(tmp_path / "none") == []  # before prep: nothing to say
