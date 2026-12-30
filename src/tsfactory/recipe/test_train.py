"""Gates: the recipe ($RECIPE, default train_config.yaml) is valid and forecast.py trains and forecasts on one validation window.
A free branch sets $FORECAST (its FOLDER/forecast.py) instead: no recipe to check, its script runs on the window.
In a task (this file in its kit/) the window is the task's own; in the source tree, where there is no task, a tiny one
built in a temporary folder (two daily series, the default recipe)."""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

HERE = Path(__file__).resolve().parent
NAIVE = {"NaiveSeasonal", "NaiveDrift", "NaiveMean", "NaiveMovingAverage"}


def test_config_valid():
    if os.environ.get("FORECAST"):  # a free branch: its own code, no recipe rules
        return
    cfg = yaml.safe_load(Path(os.environ.get("RECIPE") or HERE / "train_config.yaml").read_text())  # from the task folder
    assert isinstance(cfg, dict)
    if "blend" in cfg:  # a blend of whole recipes (the ensemble branch): its own keys only (MENU.md, blend)
        assert set(cfg) <= {"blend", "combine", "by_horizon"}, "a blend has only blend, combine and by_horizon"
        return
    assert os.environ.get("FAMILY") != "ensemble", "the ensemble branch's recipe is a blend (kit/MENU.md, blend)"
    models = (cfg.get("ensemble") or {}).get("models") or [cfg.get("model")]
    assert all(isinstance(m, dict) and "class" in m for m in models), "model (or ensemble.models) needs a class"
    family = os.environ.get("FAMILY")  # a branch: only models of its family (zero_models.yaml)
    if family:
        allowed = {e["model"]["class"] for e in yaml.safe_load((HERE / "zero_models.yaml").read_text())[family].values()}
        allowed |= NAIVE | ({"SKLearnModel"} if family == "trees" else set())  # naive members: any family
        assert {m["class"] for m in models} <= allowed, f"the {family} branch uses only {sorted(allowed)}"


@pytest.fixture
def task_folder(tmp_path):
    """The task folder validate.py runs in: the kit's parent in a task, else a tiny task made for this test."""
    if HERE.name == "kit":  # copied into a task: its own data, recipe and settings
        return HERE.parent
    (tmp_path / "data").mkdir()
    ts = pd.date_range("2024-01-01", periods=120, freq="D")
    pd.concat([pd.DataFrame({"id": f"s{i}", "t": ts, "y": np.arange(len(ts)) % 7 + 1.0 + i}) for i in range(2)]
              ).to_csv(tmp_path / "data/history.csv", index=False)
    (tmp_path / "data/task.json").write_text(json.dumps({
        "id_column": "id", "timestamp_column": "t", "target_columns": ["y"], "freq": "D", "horizon": 7,
        "seasonality": 7, "metric": "MAE", "known_dynamic_columns": [], "past_dynamic_columns": [],
        "history_end": str(ts[-1].date())}))
    return tmp_path


def test_one_window_runs(task_folder):
    r = subprocess.run([sys.executable, str(HERE / "validate.py"), "--windows", "1"], cwd=task_folder,
                       capture_output=True, text=True,
                       timeout=int(os.environ.get("GATE_TIMEOUT", 1800)))  # one window; GATE_TIMEOUT seconds
    assert r.returncode == 0, f"forecast failed on one window:\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}"
