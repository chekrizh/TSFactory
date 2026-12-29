"""settings.py: which zero-run models a task's settings rule out, the refusal for a recipe, the stop at a target."""
import json
import os
import subprocess
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import settings  # noqa: E402

ZM = yaml.safe_load((HERE / "zero_models.yaml").read_text())


def test_defaults_rule_out_slow_and_noncommercial_only():
    s = settings.load(Path("/nonexistent"))
    off = {n for fam in ZM.values() for n, e in fam.items() if settings.why_not(n, e, s)}
    assert {"RandomForest", "NHiTS", "TimesFM-3"} <= off
    assert not off & {"LightGBM", "AutoETS", "AutoARIMA", "Chronos-2"}
    assert all(settings.why_not(n, e, s) for n, e in ZM["neural"].items())  # the whole family is slow


def test_refusal_tells_wrapped_models_apart():
    s = dict(settings.DEFAULT, exclude=["XGBoost", "AutoARIMA"])
    arima = {"class": "StatsForecastModel", "params": {"model": "AutoARIMA"}}
    ets = {"class": "StatsForecastModel", "params": {"model": "AutoETS"}}
    assert "excluded" in settings.refusal(arima, ZM, s)
    assert settings.refusal(ets, ZM, s) is None
    assert "excluded" in settings.refusal({"class": "XGBModel"}, ZM, s)
    assert settings.refusal({"class": "RandomForestModel"}, ZM, dict(s, allow_slow=True)) is None


def test_stop_at_target(tmp_path):
    m = tmp_path / "metrics.json"
    m.write_text(json.dumps({"valid_score": 0.8}))

    def stop(target):
        settings.save(tmp_path, dict(settings.DEFAULT, target_score=target))
        return subprocess.run([sys.executable, str(HERE / "settings.py"), "stop"], cwd=tmp_path, check=False,
                              env={**os.environ, "AUTOHELIX_METRICS": str(m)}, capture_output=True).returncode
    assert stop(None) == 1
    assert stop(0.7) == 1
    assert stop(0.85) == 0


def test_known_bounds_is_off_by_default(monkeypatch):
    """The zero run's second bound for forecast columns (its best model again with the other known_forecast_source)
    costs a validation run: only when settings.yaml asks for it (known_bounds: true)."""
    import zero_run
    meta = {"known_dynamic_kind": {"temp": "forecast"}}
    called = []
    monkeypatch.setattr(zero_run, "run", lambda *a, **k: called.append(a) or ("ok", None))
    assert settings.DEFAULT["known_bounds"] is False
    assert zero_run.known_bounds(Path("/nonexistent"), "M", meta, settings.DEFAULT) is None and called == []
