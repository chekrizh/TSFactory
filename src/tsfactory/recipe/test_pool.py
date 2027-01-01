"""pool.py: the greedy blend over every scored forecast, its leave-one-window-out score, and validate.py's pool.csv
rescored to the same score (dev test, not copied to tasks)."""
import contextlib
import json
import shutil
import subprocess

import numpy as np
import pandas as pd
import pool
import yaml
from test_validate_windows import first_days

T = pd.date_range("2024-01-01", periods=20, freq="D")


def task(d, forecasts, run_name="trees"):
    """A task folder with a 2-window pool: forecasts {name: {window: offset from the actual}}; the first name is a
    zero-run model, the others branch attempts of one AutoHelix run (recipes in git; for free-par its folder)."""
    (d / "data").mkdir(parents=True)
    pd.DataFrame({"id": "a", "t": T, "y": np.arange(20.0)}).to_csv(d / "data/history.csv", index=False)
    (d / "data/task.json").write_text(json.dumps({"id_column": "id", "timestamp_column": "t", "target_columns": ["y"],
                                                  "freq": "D", "horizon": 3, "seasonality": 1, "metric": "MAE"}))
    rows = []
    for w, cut in (("w2", 13), ("w1", 16)):
        rows.append(pd.DataFrame({"window": w, "cut": T[cut], "id": "a", "timestamp": T[cut + 1:cut + 4],
                                  "step": [1, 2, 3], "target": "y", "actual": np.arange(cut + 1.0, cut + 4)}))
    base = pd.concat(rows, ignore_index=True)

    def pool_csv(off):
        return base.assign(forecast=base.actual + base.window.map(off))

    names = list(forecasts)
    z = d / "zero/trees"
    (z / "runs").mkdir(parents=True)
    (z / "recipes").mkdir()
    (z / "results.json").write_text("{}")
    (z / "recipes" / f"{names[0]}.yaml").write_text(f"model: {{class: {names[0]}}}\n")
    pool_csv(forecasts[names[0]]).to_csv(z / "runs" / f"{names[0]}.pool.csv", index=False)
    run = d / ".autohelix/runs/20261211-0000-trees-abcd"
    run.mkdir(parents=True)
    (run / "run.json").write_text(json.dumps({"name": run_name, "created_at": 1}))
    subprocess.run(["git", "init", "-q", str(d)], check=True)
    (d / "recipes").mkdir()
    (d / "free_par").mkdir()
    hist = []
    for it, n in enumerate(names[1:], 1):
        if run_name == "free-par":
            shutil.copy(pool.Path(pool.__file__).parent / "free_forecast.py", d / "free_par/forecast.py")
            (d / "free_par/recipe.yaml").write_text(f"model: {{class: {n}}}\n")
        else:
            (d / "recipes/trees.yaml").write_text(f"model: {{class: {n}}}\n")
        subprocess.run(["git", "-C", str(d), "add", "recipes", "free_par"], check=True)
        subprocess.run(["git", "-C", str(d), "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", n],
                       check=True)
        sha = subprocess.run(["git", "-C", str(d), "rev-parse", "HEAD^{tree}"], capture_output=True, text=True,
                             check=True).stdout.strip()
        hist.append({"iteration": it, "accepted": False, "tree": sha})
        o = run / f"iterations/{it:03d}/observe/pipeline/output"
        o.mkdir(parents=True)
        pool_csv(forecasts[n]).to_csv(o / "pool.csv", index=False)
    (run / "history.jsonl").write_text("\n".join(map(json.dumps, hist)) + "\n")
    pool.main(d)
    return json.loads((d / "pool/pool.json").read_text())


def test_opposite_errors_blend_beats_both(tmp_path):
    # Hi forecasts 1 high, Lo 1 low on both windows: half and half is exact; Dup repeats Hi and is dropped
    r = task(tmp_path, {"Hi": {"w2": 1, "w1": 1}, "Lo": {"w2": -1, "w1": -1}, "Dup": {"w2": 1, "w1": 1}})
    assert r["members_distinct"] == 2
    assert {m["name"]: m["weight"] for m in r["members"]} == {"zero-trees-Hi": 0.5, "trees-abcd-i1": 0.5}
    assert r["in_sample_score"] == 0 and r["honest_score"] == 0 and r["best_single"]["score"] == 1
    blend = yaml.safe_load((tmp_path / "recipes/pool.yaml").read_text())["blend"]
    assert [yaml.safe_load((tmp_path / "recipes" / m["recipe"]).read_text())["model"]["class"] for m in blend] == \
        ["Hi", "Lo"]  # the rejected attempt's recipe, from its git tree


def test_free_par_attempt_is_a_script_member_with_its_folder(tmp_path):
    r = task(tmp_path, {"Hi": {"w2": 1, "w1": 1}, "Lo": {"w2": -1, "w1": -1}}, run_name="free-par")
    assert {m["name"] for m in r["members"]} == {"zero-trees-Hi", "free-par-abcd-i1"}
    blend = yaml.safe_load((tmp_path / "recipes/pool.yaml").read_text())["blend"]
    assert blend[1]["script"] == "../pool/members/free-par-abcd-i1/forecast.py"
    member = tmp_path / "pool/members/free-par-abcd-i1"
    assert (member / "forecast.py").exists()  # the folder at that attempt's tree, runnable on its own
    assert yaml.safe_load((member / "recipe.yaml").read_text())["model"]["class"] == "Lo"


def test_honest_score_is_scored_on_the_window_left_out(tmp_path):
    # w2: A +1, B -1 (the blend is exact); w1: A exact, B +3. On both windows A alone wins (0.5): in-sample 0.5.
    # Left out w2: picked on w1 -> A only -> w2 error 1. Left out w1: picked on w2 -> half/half -> w1 error 1.5.
    r = task(tmp_path, {"A": {"w2": 1, "w1": 0}, "B": {"w2": -1, "w1": 3}})
    assert r["in_sample_score"] == 0.5
    assert r["honest_score"] == 1.25


def test_validate_pool_csv_rescores_to_its_score_and_a_blend_validates(tmp_path):
    # validate.py on a blend recipe; pool.py, rebuilding each series' history from data/history.csv, gets its score
    for n, m in (("m1", "{class: NaiveSeasonal, params: {K: 7}}"), ("m2", "{class: NaiveMean}")):
        (tmp_path / f"{n}.yaml").write_text(f"model: {m}\n")
    first_days(tmp_path, n_ids=2, cuts=2, over={"metric": "MASE", "seasonality": 1},
               recipe="blend: [{recipe: m1.yaml, weight: 3}, {recipe: m2.yaml, weight: 1}]\n")
    want = json.loads((tmp_path / "output/valid_results.json").read_text())["valid_score"]
    z = tmp_path / "zero/x"
    (z / "runs").mkdir(parents=True)
    (z / "recipes").mkdir()
    shutil.copy(tmp_path / "output/pool.csv", z / "runs/b.pool.csv")
    (z / "recipes/b.yaml").write_text("")
    (z / "results.json").write_text("{}")
    p = pool.Pool(tmp_path, pool.candidates(tmp_path))
    assert len(p.windows) == 2
    assert abs(np.mean(p.scores(np.ones(1))) - want) < 1e-5


def test_a_rerun_with_noise_is_one_member(tmp_path):
    # Near repeats Hi with re-run noise (1e-5 here, 4th decimal on favorita's thousands): a 6-digit hash kept both;
    # the step gate's measure (move under MOVE_MIN in MASE units) makes them one
    r = task(tmp_path, {"Hi": {"w2": 1, "w1": 1}, "Lo": {"w2": -1, "w1": -1}, "Near": {"w2": 1.00001, "w1": 1.00001}})
    assert r["members_distinct"] == 2


def test_the_blend_writes_the_forecasts_it_scores(tmp_path):
    # pool/pool.pool.csv: the blend's rows in validate.py's pool.csv format, scored back to its in-sample score
    r = task(tmp_path, {"A": {"w2": 1, "w1": 0}, "B": {"w2": -1, "w1": 3}, "C": {"w2": 2, "w1": -2}})
    f = pd.read_csv(tmp_path / "pool/pool.pool.csv")
    member = pd.read_csv(tmp_path / "zero/trees/runs/A.pool.csv")
    assert list(f.columns) == list(member.columns) and len(f) == len(member)
    mae = f.assign(e=(f.forecast - f.actual).abs()).groupby("window").e.mean().mean()
    assert abs(mae - r["in_sample_score"]) < 1e-9
    assert sorted(p.name for p in (tmp_path / "pool").iterdir()) == ["POOL.md", "members", "pool.json", "pool.pool.csv"]


def test_nothing_to_blend_writes_no_forecasts(tmp_path):
    with contextlib.suppress(FileNotFoundError):  # one member: no pool.json either
        task(tmp_path, {"A": {"w2": 1, "w1": 1}})
    assert not (tmp_path / "pool/pool.pool.csv").exists()


def test_a_blend_writes_only_the_columns_it_blended(tmp_path):
    # a point metric blends the point forecasts only: no member's quantiles beside the blended point
    p = pool.Pool.__new__(pool.Pool)
    p.cols = ["forecast"]
    p.rows = pd.DataFrame({"window": "w1", "actual": [17.0], "forecast": [18.0], "forecast|0.1": [-82.0],
                           "forecast|0.9": [118.0]})
    p.write(tmp_path / "x.csv", np.array([[16.0]]))
    f = pd.read_csv(tmp_path / "x.csv")
    assert list(f.columns) == ["window", "actual", "forecast"] and f.forecast.tolist() == [16.0]
    p.cols = ["forecast", "forecast|0.1", "forecast|0.9"]  # a quantile metric: every column is the blend's
    p.write(tmp_path / "y.csv", np.array([[16.0, 1.0, 30.0]]))
    assert pd.read_csv(tmp_path / "y.csv").iloc[0].tolist() == ["w1", 17.0, 16.0, 1.0, 30.0]
