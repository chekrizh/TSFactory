"""A free branch's folder (free_forecast.py as forecast.py, beside a recipe.yaml) through validate.py ($FORECAST): the
same score as the kit with that recipe, alone and as a script member of a blend (dev test, not copied to tasks)."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from test_validate_windows import first_days

HERE = Path(__file__).parent
RECIPE = "model: {class: NaiveSeasonal, params: {K: 7}}\n"


def score(d, **env):
    r = subprocess.run([sys.executable, str(HERE / "validate.py")], cwd=d, capture_output=True, text=True,
                       env={**os.environ, "AUTOHELIX_CALL": "1", **env}, check=False)
    assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-1500:]
    return json.loads((d / "output/valid_results.json").read_text())["valid_score"]


def test_free_folder_validates_as_its_recipe(tmp_path):
    first_days(tmp_path, n_ids=2, cuts=2, recipe=RECIPE)
    want = score(tmp_path, RECIPE=str(tmp_path / "r.yaml"))
    (tmp_path / "kit").symlink_to(HERE)  # the task's kit/, which the folder's forecast.py finds
    (tmp_path / "free_par").mkdir()
    shutil.copy(HERE / "free_forecast.py", tmp_path / "free_par/forecast.py")
    (tmp_path / "free_par/recipe.yaml").write_text(RECIPE)
    assert score(tmp_path, FORECAST="free_par/forecast.py") == want
    (tmp_path / "b.yaml").write_text("blend: [{script: free_par/forecast.py, weight: 1}]\n")
    assert score(tmp_path, RECIPE=str(tmp_path / "b.yaml")) == want  # a script member of a blend (the pool's form)


def test_blend_reuses_member_forecasts_from_the_cache(tmp_path):
    """A reweighted blend scores the same from the cache as refitted; a changed member gets a new cache entry."""
    first_days(tmp_path, n_ids=2, cuts=2, recipe=RECIPE)
    (tmp_path / "a.yaml").write_text(RECIPE)
    (tmp_path / "b.yaml").write_text("model: {class: NaiveMean, params: {}}\n")
    (tmp_path / "b1.yaml").write_text("blend: [{recipe: a.yaml, weight: 1}, {recipe: b.yaml, weight: 1}]\n")
    (tmp_path / "b2.yaml").write_text("blend: [{recipe: a.yaml, weight: 3}, {recipe: b.yaml, weight: 1}]\n")
    cache = tmp_path / "cache"
    score(tmp_path, RECIPE=str(tmp_path / "b1.yaml"), TSF_BLEND_CACHE=str(cache))
    n = len(list(cache.glob("*.pkl")))
    assert n > 0
    cached = score(tmp_path, RECIPE=str(tmp_path / "b2.yaml"), TSF_BLEND_CACHE=str(cache))
    assert len(list(cache.glob("*.pkl"))) == n  # only reweighted: nothing new fitted
    assert cached == score(tmp_path, RECIPE=str(tmp_path / "b2.yaml"), TSF_BLEND_CACHE="off")
    (tmp_path / "b.yaml").write_text("model: {class: NaiveDrift, params: {}}\n")
    score(tmp_path, RECIPE=str(tmp_path / "b2.yaml"), TSF_BLEND_CACHE=str(cache))
    assert len(list(cache.glob("*.pkl"))) > n  # a changed member is refitted
