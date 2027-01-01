"""tsf errors: which champions are analysed and on which forecasts, the pinned skill, the code checks of the analysts'
and the summary's files, and ERRORS.md; the agents and the skill's report are stood in for (no model, no network)."""
import argparse
import contextlib
import csv
import json
import re
import sys
import threading
import time

import pytest
import yaml
from test_report import add_pool, make_task

from tsfactory import cli, errors
from tsfactory import errors_check as check

ZONES = ["zone", "condition", "idea", "direction", "share_rows", "share_scaled_err", "lift", "n_windows", "rows"]


def pool(path, cuts=("2020-01-10", "2020-01-20"), level=10.0):
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = ["window,cut,id,timestamp,step,target,actual,forecast"]
    rows += [f"w{k},{c},1,{c[:8]}{int(c[8:]) + s:02d},{s},y,{level + s},{level}" for k, c in enumerate(cuts)
             for s in (1, 2)]
    path.write_text("\n".join(rows) + "\n")


def branch_iteration(t, family, it):
    """A branch run's accepted iteration `it` as branch_runs reads it, with its own pool.csv."""
    d = next(t.glob(f".autohelix/runs/*-{family}"))
    out = d / "iterations" / f"{it:03d}" / "observe/pipeline/output"
    pool(out / "pool.csv", level=20.0 + it)
    (out / "valid_results.json").write_text("{}")


def finished(tmp_path):
    """A reported task: statistical from its zero run, trees from its branch (iteration 2), the trees branch the
    champion; every result with its own pool.csv, and a decoy output/pool.csv (the last validated recipe)."""
    t = make_task(tmp_path / "t", {"statistical": ("AutoTheta", 1.29), "trees": ("RF", 1.71)},
                  {"trees": [1.39, 1.2]}, {"seasonal_naive": 1.68})
    (t / "data/task.json").write_text(json.dumps({
        "task_name": "x", "id_column": "id", "timestamp_column": "timestamp", "target_columns": ["y"], "freq": "D",
        "horizon": 2, "seasonality": 1, "metric": "MASE", "known_dynamic_columns": ["promo"],
        "history_end": "2020-01-22"}))
    (t / "data/history.csv").write_text("id,timestamp,y,promo\n1,2020-01-01,5,0\n1,2020-01-02,6,1\n")
    for fam, model in (("statistical", "AutoTheta"), ("trees", "RF")):
        pool(t / "zero" / fam / "runs" / f"{model}.pool.csv", level=1.0 if fam == "trees" else 2.0)
    branch_iteration(t, "trees", 2)
    pool(t / "output/pool.csv", level=99.0)
    (t / "autohelix/prep").mkdir(parents=True)
    (t / "autohelix/prep/config.yaml").write_text(yaml.safe_dump({"agent": {"cli": "claude-code", "timeout": "2h"}}))
    cli.report(t)
    return t


def test_the_pin_is_a_tag_and_the_commit_it_names():
    tag, sha, repo = errors.pin()
    assert re.fullmatch(r"v\d+\.\d+\.\d+", tag)
    assert re.fullmatch(r"[0-9a-f]{40}", sha)
    assert repo == "https://github.com/chekrizh/forecast-error-analysis"


BRIEF_TEXT = ("# Analyst brief\nIn `<STAGE_DIR>`, to `<HISTORY_END>`: `<CHAMPION_DESCRIPTION>`, `<N_WINDOWS>` windows of "
              "`<HORIZON>`, cuts `<CUTS>`.\n6. Budget: at most `<BUDGET>` forms.\n7. Known limit: "
              "`<WHAT_THE_WINDOWS_DO_NOT_COVER>`.\nids: <ZONE>-F<n>, {\"id\": ...}\n")


def skill_repo(d):
    """A repository laid out as forecast-error-analysis: the skill folder and its stage brief; its commit's sha."""
    for name, text in (("skills/forecast-error-analysis/SKILL.md", "# the skill\n"),
                       ("skills/forecast-error-analysis/scripts/fea_report.py", "print(1)\n"),
                       ("docs/stage/ANALYST.md", BRIEF_TEXT)):
        (d / name).parent.mkdir(parents=True, exist_ok=True)
        (d / name).write_text(text)
    git = [*cli.GIT, "-C", str(d)]
    for step in (["init", "-q"], ["add", "-A"], ["commit", "-qm", "skill"],
                 ["config", "uploadpack.allowAnySHA1InWant", "true"]):  # GitHub serves any commit by its sha
        errors.subprocess.run(git + step, check=True)
    return errors.subprocess.run(git + ["rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()


def test_the_skill_is_fetched_once_at_exactly_the_pinned_commit(tmp_path, monkeypatch):
    sha = skill_repo(tmp_path / "repo")
    tag = errors.pin()[0]
    monkeypatch.setattr(errors, "pin", lambda: (tag, "0" * 40, "unused"))
    with pytest.raises(cli.Failed, match="could not be fetched"):
        errors.skill_dir(repo=str(tmp_path / "repo"), root=tmp_path / "cache")
    assert not (tmp_path / "cache/skills" / f"forecast-error-analysis-{tag}-{'0' * 12}").exists()
    monkeypatch.setattr(errors, "pin", lambda: (tag, sha, "unused"))
    d = errors.skill_dir(repo=str(tmp_path / "repo"), root=tmp_path / "cache")
    assert d == tmp_path / "cache/skills" / f"forecast-error-analysis-{tag}-{sha[:12]}"
    assert (d / "SKILL.md").read_text() == "# the skill\n" and (d / "scripts/fea_report.py").exists()
    assert (d / "ANALYST.md").read_text() == BRIEF_TEXT and not (d / ".git").exists()
    errors.shutil.rmtree(tmp_path / "repo")  # a second call reuses it
    assert errors.skill_dir(repo=str(tmp_path / "repo"), root=tmp_path / "cache") == d


def test_an_unreachable_host_is_said_plainly(tmp_path, monkeypatch):
    monkeypatch.setattr(errors, "pin", lambda: ("v0.0.1", "0" * 40, "unused"))
    with pytest.raises(cli.Failed, match="is the network up, is the host reachable"):
        errors.skill_dir(repo="https://localhost:1/none.git", root=tmp_path / "cache")


def test_champions_are_every_result_on_its_own_forecasts(tmp_path):
    t = finished(tmp_path)
    chs = {c["name"]: c for c in errors.champions(t)}
    assert set(chs) == {"statistical", "trees"}
    assert chs["trees"]["final"] and not chs["statistical"]["final"]
    assert chs["trees"]["score"] == 1.2 and "iterations/002/" in str(chs["trees"]["pool"])
    assert chs["statistical"]["pool"] == t / "zero/statistical/runs/AutoTheta.pool.csv"
    assert all(c["pool"] != t / "output/pool.csv" for c in chs.values())  # never the last validated recipe's
    assert [c["name"] for c in errors.champions(t, ["trees"])] == ["trees"]


def test_settings_switch_the_step_off_or_narrow_it(tmp_path):
    t = finished(tmp_path)
    assert errors.settings_champions(t) == "all"  # default, also in a task made before the setting
    (t / "settings.yaml").write_text("error_analysis: false\n")
    assert errors.settings_champions(t) is None
    assert errors.run(t, None) is False and not (t / "errors").exists()
    (t / "settings.yaml").write_text("error_analysis: {champions: [ensemble, trees]}\n")
    assert errors.settings_champions(t) == ["ensemble", "trees"]


def analysis(d, zones=("PAYDAY", "HOLIDAY"), kinds="ABD", nulls=("NULL-1", "NULL-2")):
    """errors/<champion>/ as an analyst writes it."""
    d.mkdir(parents=True, exist_ok=True)
    (d / "ANALYSIS.md").write_text("# Analysis\n")
    with open(d / "zones.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(ZONES)
        for i, z in enumerate(zones):
            w.writerow([z, f"cond {z}", f"the model does not know {z}", "under", 0.3, 0.4 - i / 10, 1.5, 6, 100])
    fs = [{"id": f"{z}-F{k + 1}", "zone": z, "kind": kind, "idea": "i", "spec": "s",
           "external_data": "public calendar" if kind == "D" else None, "oracle": False, "not_checked_on": None}
          for z in zones for k, kind in enumerate(kinds)]
    fs += [{"id": n, "zone": "NULL", "kind": "A", "idea": "noise", "spec": "s", "external_data": None,
            "oracle": False, "not_checked_on": "2020-02-01..2020-02-02" if n == "NULL-2" else None} for n in nulls]
    (d / "forms.json").write_text(json.dumps(fs))


def test_the_analysis_check_passes_a_complete_analysis_and_names_what_is_missing(tmp_path):
    analysis(tmp_path / "ok")
    assert check.analysis(tmp_path / "ok") == []
    analysis(tmp_path / "bad", kinds="AAB", nulls=("NULL-1",))
    bad = "\n".join(check.analysis(tmp_path / "bad"))
    assert "lacks the null form NULL-2" in bad and "zone PAYDAY: 3 form(s) of 2 kind(s)" in bad
    (tmp_path / "ok/forms.json").write_text(json.dumps([{"id": "X-F1"}]))
    assert "lacks the key(s) zone, kind" in "\n".join(check.analysis(tmp_path / "ok"))
    want = f"missing file(s) in {tmp_path / 'none'}: ANALYSIS.md, zones.csv, forms.json"
    assert check.analysis(tmp_path / "none") == [want]


def test_the_summary_check_finds_a_lost_or_invented_zone(tmp_path):
    analysis(tmp_path / "trees")
    analysis(tmp_path / "statistical", zones=("PAYDAY",))
    s = {"common": [{"name": "paydays", "seen": "x", "zones": [{"champion": "trees", "zone": "PAYDAY"},
                                                               {"champion": "statistical", "zone": "PAYDAY"}]}],
         "own": {"trees": [{"zone": "QUAKE"}]}}
    (tmp_path / "summary.json").write_text(json.dumps(s))
    bad = check.summary(tmp_path, ["statistical", "trees"])
    assert bad == ["zone HOLIDAY of trees is in no common error and not in trees's own errors",
                   "own errors of trees: QUAKE is not a zone of trees (its zones.csv)"]
    s["own"]["trees"] = [{"zone": "HOLIDAY"}]
    (tmp_path / "summary.json").write_text(json.dumps(s))
    assert check.summary(tmp_path, ["statistical", "trees"]) == []


def stand_ins(monkeypatch, t, broken=()):
    """The skill's report and the agents, stood in for: each analyst writes a complete analysis (one in `broken` an
    incomplete one, twice); the summary agent puts PAYDAY of every champion in one common error."""
    def fea(t_, env, c, ctx):
        d = t_ / "errors" / c["name"]
        d.mkdir(parents=True)
        errors.shutil.copy(c["pool"], d / "pool.csv")
        (d / "fea").mkdir()
        (d / "fea/report.json").write_text(json.dumps({  # the fields ERRORS.md reads, as fea_report.py writes them
            "info": {"naive_benchmark": {"season": 1, "mase_model": 1.2, "mase_naive": 1.5, "series": 2,
                                         "series_where_model_loses": 1}},
            "hints": {"concentration": {"worst10pct_series_share_scaled": 0.3, "worst10pct_dates_share_scaled": 0.25},
                      "per_origin": [{"origin": "2020-01-11", "mase": 1.1}, {"origin": "2020-01-21", "mase": 1.3}]}}))
        return {"reproduced": c["name"] != "statistical" or "statistical" not in broken, "why": "stated not reproduced"}

    calls = []

    def run_agents(t_, env, configs, roles, **k):
        calls.append((configs, roles))
        assert errors.git(t_, "status", "--porcelain", "--untracked-files=no").stdout == ""  # AutoHelix refuses else
        for cfg in configs:
            if cfg == errors.SUMMARY:
                names = sorted(p.parent.name for p in (t_ / "errors").glob("*/zones.csv")
                               if not check.analysis(p.parent))
                s = {"common": [{"name": "paydays", "seen": "after payday under", "zones": [
                    {"champion": n, "zone": "PAYDAY", "nuance": f"{n} nuance"} for n in names]}],
                     "own": {n: [{"zone": "HOLIDAY", "seen": "holiday under"}] for n in names}}
                (t_ / "errors/summary.json").write_text(json.dumps(s))
            else:
                name = cfg[len(errors.ANALYST) + 1:]
                analysis(t_ / "errors" / name, kinds="AAB" if name in broken else "ABD")
        cli.commit(t_, "agents", "errors")
        return {}  # every run ended cleanly

    monkeypatch.setattr(errors, "fea", fea)
    monkeypatch.setattr(errors, "run_agents", run_agents)
    skill = t / "skill"
    skill.mkdir()
    (skill / "SKILL.md").write_text("# the skill\n")
    (skill / "ANALYST.md").write_text(BRIEF_TEXT)
    monkeypatch.setattr(errors, "skill_dir", lambda: skill)  # copied into the task
    return calls


def frozen(t):
    """What report() wrote: RESULT.md, champion/ (score.json included)."""
    return {p.relative_to(t): p.read_bytes() for p in [t / "RESULT.md", *sorted((t / "champion").rglob("*"))]
            if p.is_file()}


def test_the_step_writes_errors_and_leaves_the_report_as_it_was(tmp_path, monkeypatch):
    t = finished(tmp_path)
    before = frozen(t)
    calls = stand_ins(monkeypatch, t)
    assert errors.run(t, None) is True
    after = frozen(t)
    res = after.pop(errors.Path("RESULT.md")).decode()
    was = before.pop(errors.Path("RESULT.md")).decode()
    assert was.endswith("\n") and res.startswith(was + errors.RESULT_LINE)  # its bytes, then one line
    assert res.count("\n", len(was)) == 1
    assert after == before  # champion/ and score.json byte for byte
    assert calls[0][1] == {"error-analyst-statistical": "error-analyst", "error-analyst-trees": "error-analyst"}
    md = (t / "errors/ERRORS.md").read_text()
    assert md.startswith("# Error analysis: x\n\nChampions analysed: 2 of 2, every stated score reproduced.\n"
                         "Zones: 4 (common 2, own 2). Forms: 12 + 4 null.\n"
                         "Validation: 2 windows of 2 steps (freq D), 2020-01-11 .. 2020-01-22.\n"
                         "Not checked on: the windows span 2020-01-11 .. 2020-01-22; no validation window covers "
                         "Feb, Mar, Apr, May, Jun, Jul, Aug, Sep, Oct, Nov, Dec, so events of those months are not "
                         "seen in them; the forecast itself lies after 2020-01-22. 2 of 16 forms name dates outside "
                         "the windows (by form at the end).\n")
    assert md.endswith("## Not checked on (by form)\n- trees NULL-2: 2020-02-01..2020-02-02\n"
                       "- statistical NULL-2: 2020-02-01..2020-02-02\n")
    assert "| trees (final champion) | 1.2 | yes | 1 | 1 | 6 + 2 null | accepted |" in md
    assert "| 1 | paydays | statistical 40%, trees 40% | statistical 1.5, trees 1.5 | statistical 6, trees 6 | after " \
           "payday under |" in md
    assert "| paydays | statistical: the model does not know PAYDAY, trees: the model does not know PAYDAY | " \
           "statistical: PAYDAY-F1 (A), statistical: PAYDAY-F2 (B), statistical: PAYDAY-F3 (D), trees: PAYDAY-F1" in md
    assert "| statistical, trees | statistical: PAYDAY-F3, trees: PAYDAY-F3 | no |" in md
    assert md.count("| null |") == 1 and "| trees, statistical | no | no |" in md
    sec = md[md.index("## trees (final champion)"):]
    assert ("Against the seasonal naive (lag 1): model MASE 1.2, naive 1.5; the model loses to it on 1 of 2 series.\n"
            "Concentration: the worst 10% of series carry a share 0.3 of the scaled error, the worst 10% of dates "
            "0.25.\nMASE per validation window: 2020-01-11 1.1, 2020-01-21 1.3.\n") in sec
    assert "- paydays: trees nuance" in sec and "| 1 | HOLIDAY | 30% | 1.5 | 6 | holiday under |" in sec
    hyp = json.loads((t / "errors/hypotheses.json").read_text())
    assert len(hyp) == 16
    pay = next(h for h in hyp if h["champion"] == "trees" and h["id"] == "PAYDAY-F1")
    assert (pay["champions"], pay["common_error"]) == (["statistical", "trees"], "paydays")
    assert all(h["not_accepted"] is None for h in hyp)
    assert (t / "errors/trees/pool.csv").read_text() == (next(t.glob(".autohelix/runs/*-trees")) / (
        "iterations/002/observe/pipeline/output/pool.csv")).read_text()
    goal = yaml.safe_load((t / "autohelix/error-analyst-trees/config.yaml").read_text())
    assert "errors/trees/pool.csv" in goal["goal"] and goal["scope"]["editable"] == ["errors/trees/"]
    assert (t / "autohelix/error-analyst-trees/check.py").exists()
    log = cli.sh("git", "-C", t, "status", "--porcelain", "errors", "RESULT.md", capture_output=True, text=True).stdout
    assert log == ""  # committed


def test_a_champion_whose_score_does_not_reproduce_or_whose_analysis_fails_twice_is_reported(tmp_path, monkeypatch):
    t = finished(tmp_path)
    stand_ins(monkeypatch, t, broken=("statistical", "trees"))
    errors.run(t, None)
    md = (t / "errors/ERRORS.md").read_text()
    assert "Champions analysed: 0 of 2, stated score reproduced for 1 of 2." in md
    assert "Analysis skipped: stated not reproduced" in md
    assert "Analysis not accepted: zone PAYDAY: 3 form(s) of 2 kind(s)" in md
    assert "errors/hypotheses.json (the forms of analyses not accepted are there too, marked not_accepted)." in md
    hyp = json.loads((t / "errors/hypotheses.json").read_text())
    assert hyp and {h["champion"] for h in hyp} == {"trees"}  # the skipped one wrote nothing
    assert all(h["not_accepted"].startswith("zone PAYDAY: 3 form(s) of 2 kind(s)") and h["champions"] == ["trees"]
               and h["common_error"] is None for h in hyp)
    assert {h["id"] for h in hyp} == {f["id"] for f in check.forms(t / "errors/trees")}


def test_report_runs_the_step_also_when_not_accepted_and_still_fails(tmp_path, monkeypatch):
    t = make_task(tmp_path / "t", {"statistical": ("AutoTheta", 1.9)}, {}, {"seasonal_naive": 1.68})
    ran = []
    monkeypatch.setattr(errors, "run", lambda t_, env, **k: ran.append(t_))
    monkeypatch.setattr(cli, "ensure_env", lambda: None)
    with pytest.raises(cli.NotAccepted):
        cli.cmd_report(argparse.Namespace(dir=str(t), foreground=True))
    assert ran == [t]


@pytest.mark.parametrize("parallel, threads", [(False, 1), (True, 3)])
def test_the_analysts_run_as_the_branches_do_one_at_a_time_or_all_at_once_with_parallel(
        tmp_path, monkeypatch, parallel, threads):
    seen = []
    monkeypatch.setattr(cli, "autohelix_run", lambda t_, env, config, a, **k: seen.append(threading.get_ident())
                        or time.sleep(0.2))
    monkeypatch.setattr(cli, "merge_run", lambda *a: None)
    configs = ["a", "b", "c"]
    errors.run_agents(tmp_path, None, configs, dict.fromkeys(configs, "error-analyst"), parallel=parallel)
    assert len(set(seen)) == threads


@pytest.mark.parametrize("command", ["report", "errors", "batch"])
def test_parallel_is_the_same_flag_as_train(command, monkeypatch):
    got = []
    monkeypatch.setattr(cli, f"cmd_{command}", lambda a: got.append(a.parallel))
    monkeypatch.setattr(cli, "sandbox_tools", lambda: None)
    for argv, want in ((["tsf", command, "x", "--foreground"], False), (["tsf", command, "x", "--foreground", "--parallel"], True)):
        monkeypatch.setattr(sys, "argv", argv)
        cli.main()
        assert got.pop() is want


def test_the_step_after_the_report_keeps_parallel(tmp_path, monkeypatch):
    t = finished(tmp_path)
    got, ran = [], []
    monkeypatch.setattr(cli, "start_background", lambda a, where, argv=None, held=None: got.append(argv))
    cli.errors_after_report(t, argparse.Namespace(dir=str(t), foreground=False, parallel=True))
    assert got == [["errors", str(t), "--parallel"]]
    monkeypatch.setattr(errors, "run", lambda t_, env, parallel=False, out=None: ran.append(parallel) or out.update(analysed=0, champions=0))
    monkeypatch.setattr(cli, "ensure_env", lambda: None)
    cli.errors_after_report(t, argparse.Namespace(dir=str(t), foreground=True, parallel=True))
    cli.errors_after_report(t, argparse.Namespace(dir=str(t), foreground=True))  # tsf batch without --parallel
    assert ran == [True, False]


@pytest.mark.parametrize("command", ["report", "errors"])
def test_there_is_no_one_by_one_flag(command, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["tsf", command, "x", "--one-by-one"])
    with pytest.raises(SystemExit) as e:
        cli.main()
    assert e.value.code == 2 and "unrecognized arguments: --one-by-one" in capsys.readouterr().err


def test_a_blend_champion_reads_the_forecasts_its_script_wrote_like_any_other(tmp_path, monkeypatch):
    t = finished(tmp_path)
    add_pool(t, honest=1.0, in_sample=0.9)
    assert errors.blend_pool(t, {"recipe": t / "recipes/pool.yaml"}) == ("pool.py", None)  # an older task: none yet
    pool(t / "pool/pool.pool.csv", level=3.0)  # kit/pool.py writes the blend's forecasts beside pool.json
    ens = next(c for c in errors.champions(t) if c["name"] == "ensemble")
    assert (ens["pool"], ens["score"], ens["blend_script"]) == (t / "pool/pool.pool.csv", 0.9, "pool.py")
    assert errors.blend_pool(t, {"recipe": t / "recipes/dwabi_tsf.yaml"}) == ("dwabi_tsf.py", None)
    assert errors.blend_pool(t, {"recipe": t / "recipes/trees.yaml"}) == (None, None)


def test_an_older_blend_gets_its_file_from_its_scripts_or_stops(tmp_path, monkeypatch):
    t = finished(tmp_path)
    add_pool(t, honest=1.0, in_sample=0.9)
    cli.commit(t, "pool", "pool", "recipes")
    ran = []

    def scripts(t_, env, same=True):  # kit/pool.py and kit/dwabi_tsf.py again: no model runs, only saved forecasts
        ran.append(t_)
        pool(t_ / "pool/pool.pool.csv", level=3.0)
        (t_ / "pool/members/m1.yaml").unlink()  # a file today's scripts no longer write: put back
        (t_ / "recipes/dwabi_tsf.yaml").write_text("blend: []\n")  # a blend this task did not train: not kept
        pool(t_ / "pool/dwabi_tsf.pool.csv", level=3.0)
        if not same:
            (t_ / "pool/pool.json").write_text("{}")

    monkeypatch.setattr(errors, "rerun_blends", scripts)
    c = {"name": "ensemble", "pool": None, "blend_script": "pool.py"}
    assert errors.blend_file(t, None, c) == t / "pool/pool.pool.csv" and ran == [t]
    assert (t / "pool/members/m1.yaml").exists()
    assert not (t / "recipes/dwabi_tsf.yaml").exists() and not (t / "pool/dwabi_tsf.pool.csv").exists()
    (t / "pool/pool.pool.csv").unlink()
    monkeypatch.setattr(errors, "rerun_blends", lambda t_, env: scripts(t_, env, same=False))
    why = errors.blend_file(t, None, c)
    assert isinstance(why, str) and "does not give the blend that was trained" in why
    assert not (t / "pool/pool.pool.csv").exists()  # put back as it was
    assert json.loads((t / "pool/pool.json").read_text())["honest_score"] == 1.0



# ---- the Fable review's bugs (PR 36) and the rules' missing tests


def scored_task(d, metric="MAE", weights=None, kinds=None):
    """A task whose pool.csv scores by hand: one series y = 0..19 (one a day), windows w2 (cut 2020-01-10) and w1 (cut
    2020-01-15) of 2 steps, forecast = actual + 1 on w2 and + 3 on w1 (MAE 1 and 3); window_weight when `weights`."""
    (d / "data").mkdir(parents=True)
    (d / "data/task.json").write_text(json.dumps({"id_column": "id", "timestamp_column": "timestamp",
                                                  "target_columns": ["y"], "freq": "D", "horizon": 2,
                                                  "seasonality": 1, "metric": metric}))
    (d / "data/history.csv").write_text("id,timestamp,y\n" + "".join(
        f"1,2020-01-{k + 1:02d},{k}\n" for k in range(20)))
    rows = ["window,cut,id,timestamp,step,target,actual,forecast" + (",window_weight" if weights else "")]
    for w, cut, off in (("w2", 10, 1), ("w1", 15, 3)):
        for s in (1, 2):
            rows.append(f"{w},2020-01-{cut:02d},1,2020-01-{cut + s:02d},{s},y,{cut + s - 1},{cut + s - 1 + off}"
                        + (f",{weights[w]}" if weights else ""))
    (d / "pool.csv").write_text("\n".join(rows) + "\n")
    return d / "pool.csv"


@pytest.fixture
def python_here(monkeypatch):
    """`python` in the commands the step runs is this test's own (pandas, numpy, yaml), not a shared environment."""
    import os
    import sys
    bin_ = str(errors.Path(sys.executable).parent)
    monkeypatch.setattr(cli, "in_env", lambda env: {**os.environ, "PATH": bin_ + os.pathsep + os.environ["PATH"]})


def fake_skill(d, reproduced):
    """A stand-in fea_report.py: records its command line and writes a report.json with this score check."""
    (d / "scripts").mkdir(parents=True)
    (d / "scripts/fea_report.py").write_text(
        "import json, sys, pathlib\n"
        "out = pathlib.Path(sys.argv[sys.argv.index('--out') + 1]); out.mkdir(parents=True)\n"
        "(out.parent / 'argv.json').write_text(json.dumps(sys.argv[1:]))\n"
        f"(out / 'report.json').write_text(json.dumps({{'info': {{'score_check': {{'reproduced': {reproduced}}}}}}}))\n")
    return d


def fea_ctx(t, skill, metric):
    hist = t / "h.csv"
    errors.long_history(t, json.loads((t / "data/task.json").read_text()), hist)
    return {"meta": json.loads((t / "data/task.json").read_text()), "metric": metric, "skill": skill, "history": hist,
            "skill_metrics": {"mase", "mae", "rmse", "mape", "smape", "wape"}}  # the pinned skill's list


def test_the_score_is_checked_by_the_factorys_metric_code_with_its_window_weights(tmp_path, python_here):
    # bugs 2-4: the score validate.py would give (weighted mean over windows), at its 6 decimals
    assert errors.factory_score(tmp_path / "a", None, scored_task(tmp_path / "a")) == 2.0
    p = scored_task(tmp_path / "b", weights={"w2": 0.25, "w1": 0.75})
    assert errors.factory_score(tmp_path / "b", None, p) == 2.5
    t = tmp_path / "b"
    c = {"name": "trees", "pool": p, "score": 2.5}
    st = errors.fea(t, None, c, fea_ctx(t, fake_skill(tmp_path / "s1", False), "MAE"))
    assert st == {"reproduced": True, "why": ""}  # weighted: the skill cannot check it, and does not stop it
    assert "--stated-score" not in json.loads((t / "errors/trees/argv.json").read_text())
    errors.shutil.rmtree(t / "errors")
    st = errors.fea(t, None, {**c, "score": 2.500001}, fea_ctx(t, tmp_path / "s1", "MAE"))
    assert st["reproduced"] is False and "its pool.csv gives 2.5" in st["why"]  # no tolerance beyond 6 decimals


def test_a_task_trained_with_an_older_kit_is_scored_by_the_factorys_code(tmp_path, python_here):
    p = scored_task(tmp_path)
    (tmp_path / "kit").mkdir(exist_ok=True)
    (tmp_path / "kit/pool.py").write_text("class Pool:\n    pass\n")  # a kit made before Pool.mean existed
    assert errors.factory_score(tmp_path, None, p) == 2.0


def test_a_metric_the_skill_cannot_recompute_is_checked_by_the_factory_alone(tmp_path, python_here):
    t = tmp_path / "t"
    p = scored_task(t, metric="RMSSE")
    got = errors.factory_score(t, None, p)
    st = errors.fea(t, None, {"name": "trees", "pool": p, "score": round(got, 6)},
                    fea_ctx(t, fake_skill(tmp_path / "s", False), "RMSSE"))
    assert st == {"reproduced": True, "why": ""}


def test_the_skill_checks_the_score_second_where_it_can_with_six_decimals(tmp_path, python_here):
    t = tmp_path / "t"
    p = scored_task(t)
    st = errors.fea(t, None, {"name": "trees", "pool": p, "score": 2.0}, fea_ctx(t, fake_skill(tmp_path / "s", False),
                                                                                  "MAE"))
    assert st["reproduced"] is False and "the skill's report does not" in st["why"]
    argv = json.loads((t / "errors/trees/argv.json").read_text())
    assert argv[argv.index("--stated-score") + 1] == "2.000000" and argv[argv.index("--stated-metric") + 1] == "mae"
    assert argv[argv.index("--history") + 1].endswith("h.csv") and "--quiet" in argv
    assert "--model-inputs" not in argv  # pool.csv has no input columns: the flag had no effect


def test_no_champion_reproduced_is_a_report_not_a_crash(tmp_path, monkeypatch):
    # bug 1: zero analysts to run
    errors.run_agents(tmp_path, None, [], {})
    t = finished(tmp_path)
    stand_ins(monkeypatch, t, broken=())
    monkeypatch.setattr(errors, "fea", lambda t_, env, c, ctx: (t_ / "errors" / c["name"]).mkdir(parents=True) or (
        errors.shutil.copy(c["pool"], t_ / "errors" / c["name"] / "pool.csv")) and {"reproduced": False, "why": "no"})
    assert errors.run(t, None) is True
    md = (t / "errors/ERRORS.md").read_text()
    assert "Champions analysed: 0 of 2, stated score reproduced for 0 of 2." in md and "Analysis skipped: no" in md


def test_a_bug_in_the_step_does_not_stop_the_report_or_the_batch(tmp_path, monkeypatch, capsys):
    t = finished(tmp_path)

    def boom(*a, **k):
        raise ValueError("a bug")

    monkeypatch.setattr(errors, "run", boom)
    monkeypatch.setattr(cli, "ensure_env", lambda: None)
    cli.errors_after_report(t, argparse.Namespace(dir=str(t), foreground=True))
    assert "ValueError: a bug" in capsys.readouterr().err


def test_the_step_starts_in_the_background(tmp_path, monkeypatch):
    t = finished(tmp_path)
    got = []
    monkeypatch.setattr(cli, "start_background", lambda a, where, argv=None, held=None: got.append((where, argv)))
    cli.errors_after_report(t, argparse.Namespace(dir=str(t), foreground=False))
    assert got == [(t, ["errors", str(t)])]


@pytest.mark.parametrize("value, want", [
    (False, None), (None, None), (True, "all"), ({"champions": "all"}, "all"), ({"champions": False}, None),
    ({"champions": True}, "all"), ({"champions": "ensemble"}, ["ensemble"]), (["trees", "ensemble"], ["trees", "ensemble"]),
    ({"champions": 3}, cli.Failed), ({"champions": ["trees", 3]}, cli.Failed), ("all", "all")])
def test_settings_are_read_or_refused_before_any_work(tmp_path, monkeypatch, value, want):
    # bug 5
    monkeypatch.setattr(errors.task_settings, "load", lambda t: {"error_analysis": value})
    if want is cli.Failed:
        with pytest.raises(cli.Failed, match="not understood"):
            errors.settings_champions(tmp_path)
    else:
        assert errors.settings_champions(tmp_path) == want


@pytest.mark.parametrize("freq, stamps, missing", [
    ("D", ["2020-01-31", "2020-02-01"], "Mar Apr May Jun Jul Aug Sep Oct Nov Dec"),
    ("QS", ["2020-01-01", "2020-04-01", "2020-07-01", "2020-10-01"], ""),  # each stamp covers its quarter
    ("Q", ["2020-03-31", "2020-06-30"], "Jul Aug Sep Oct Nov Dec"),  # stamped at the quarter's end
    ("Y", ["2020-12-31"], ""), ("MS", ["2020-01-01", "2020-02-01"], "Mar Apr May Jun Jul Aug Sep Oct Nov Dec"),
    ("W-SUN", ["2020-02-02"], "Mar Apr May Jun Jul Aug Sep Oct Nov Dec"),  # the week Jan 27 .. Feb 2
    ("h", ["2020-05-01 13:00:00"], "Jan Feb Mar Apr Jun Jul Aug Sep Oct Nov Dec"),
    ("2MS", ["2020-11-01"], "Jan Feb Mar Apr May Jun Jul Aug Sep Oct")])
def test_window_coverage_follows_the_datas_frequency(tmp_path, freq, stamps, missing):
    # bug 6
    p = tmp_path / "pool.csv"
    p.write_text("window,cut,timestamp\n" + "".join(f"w1,2019-12-31,{s}\n" for s in stamps))
    assert " ".join(errors.windows(p, freq)["missing_months"]) == missing


def test_one_champion_without_forecasts_stops_alone(tmp_path, monkeypatch):
    # bug 7
    def fail(*a):
        raise cli.Failed("validate.py failed")

    monkeypatch.setattr(errors, "validated_pool", fail)
    st = errors.fea(tmp_path, None, {"name": "simple-baseline", "pool": None, "score": 1.0}, {})
    assert st == {"reproduced": False, "why": "no forecasts to analyse: validate.py failed"}


def test_malformed_agent_output_is_not_accepted_never_a_crash(tmp_path):
    # bugs 9-11
    d = tmp_path / "errors/trees"
    analysis(d)
    fs = json.loads((d / "forms.json").read_text())
    fs[0]["kind"], fs[1]["zone"] = ["A"], ["PAYDAY"]
    (d / "forms.json").write_text(json.dumps(fs))
    bad = check.analysis(d)
    assert any("kind is ['A']" in x for x in bad) and any("zone is ['PAYDAY']" in x for x in bad)
    assert check.main(["analysis", str(d)]) == 1  # the agent gets the text and its retry
    analysis(d)
    zs = (d / "zones.csv").read_text().replace("\nPAYDAY,", "\n PAYDAY,")  # a stray space in the agent's zone name
    (d / "zones.csv").write_text(zs)
    assert check.analysis(d) == []
    s = {"common": [{"name": "paydays", "zones": [{"champion": "trees", "zone": "PAYDAY"}]}],
         "own": {"trees": [{"zone": "HOLIDAY"}]}}
    (tmp_path / "errors/summary.json").write_text(json.dumps(s))
    assert check.summary(tmp_path / "errors", ["trees"]) == []  # stripped on both sides
    s["common"][0]["zones"][0]["zone"] = ["PAYDAY"]
    (tmp_path / "errors/summary.json").write_text(json.dumps(s))
    assert any("needs a champion and a zone" in x for x in check.summary(tmp_path / "errors", ["trees"]))
    assert errors.checked(lambda: 1 / 0) == ["the check could not read the files: ZeroDivisionError: division by zero"]


def test_own_errors_may_be_null_when_every_zone_is_common(tmp_path):
    d = tmp_path / "errors/trees"
    analysis(d)
    s = {"common": [{"name": "all", "zones": [{"champion": "trees", "zone": z} for z in ("PAYDAY", "HOLIDAY")]}],
         "own": {"trees": None}}
    (tmp_path / "errors/summary.json").write_text(json.dumps(s))
    assert check.summary(tmp_path / "errors", ["trees"]) == []
    data = {"trees": {"zones": {z["zone"]: z for z in check.zones(d)}, "forms": check.forms(d)}}
    assert errors.groups_of({"common": s["common"], "own": {"trees": []}}, data)[1] == {"trees": []}


def test_a_repeat_of_the_final_champion_keeps_the_final_mark(tmp_path, monkeypatch):
    # bug 12: the free branch's step is the same forecast as the family's, and the final champion is the free one
    p = tmp_path / "a/pool.csv"
    pool(p)
    (p.parent / "valid_results.json").write_text("{}")
    a = {"family": "trees", "where": "w1", "score": 1.0, "results": p.parent / "valid_results.json", "script": "x"}
    b = {**a, "family": "free-par", "where": "w2"}
    monkeypatch.setattr(cli, "families", lambda t: [a])
    monkeypatch.setattr(cli, "free_rows", lambda t: [b])
    monkeypatch.setattr(cli, "ensemble_row", lambda t: None)
    monkeypatch.setattr(errors, "final_row", lambda t, rows: b)
    chs = errors.champions(tmp_path)
    assert [(c["name"], c["final"]) for c in chs] == [("trees", True)]


def test_long_history_and_validate_once(tmp_path, monkeypatch):
    t = finished(tmp_path)
    errors.long_history(t, json.loads((t / "data/task.json").read_text()), tmp_path / "h.csv")
    assert (tmp_path / "h.csv").read_text() == "id,target,timestamp,actual\n1,y,2020-01-01,5\n1,y,2020-01-02,6\n"
    got = []
    monkeypatch.setattr(cli, "sh", lambda *cmd, **kw: got.append((cmd, kw)))
    monkeypatch.setattr(cli, "in_env", lambda env: {})
    assert errors.validated_pool(t, None, {"name": "x", "RECIPE": "recipes/x.yaml"}) == t / "output/pool.csv"
    cmd, kw = got[0]
    assert cmd == ("python", "kit/validate.py") and kw["cwd"] == t
    assert kw["env"]["RECIPE"] == "recipes/x.yaml" and kw["env"]["AUTOHELIX_CALL"] == "tsf-errors"


def test_result_md_keeps_its_bytes_and_a_rerun_replaces_only_its_own_line(tmp_path):
    (tmp_path / "RESULT.md").write_bytes(b"# R\r\nline\x0cform \xe2\x80\xa8 sep\n")
    errors.add_result_line(tmp_path)
    once = (tmp_path / "RESULT.md").read_bytes()
    assert once.startswith(b"# R\r\nline\x0cform \xe2\x80\xa8 sep\n" + errors.RESULT_LINE.encode())
    errors.add_result_line(tmp_path)
    assert (tmp_path / "RESULT.md").read_bytes() == once


def test_the_analysts_role_is_set_on_each_config(tmp_path, monkeypatch):
    t = finished(tmp_path)
    d = t / "autohelix/error-analyst-trees"
    d.mkdir(parents=True)
    (d / "config.yaml").write_text("agent:\n  cli: claude-code\n  timeout: 2h\n")
    monkeypatch.setattr(cli, "agents_for", lambda t_, role: {"model": f"m-{role}"})
    assert cli.set_agent(t, "error-analyst-trees", role="error-analyst") is True
    assert "  model: m-error-analyst\n" in (d / "config.yaml").read_text()


def test_an_analyst_runs_no_model_and_reads_no_other_champion(tmp_path, monkeypatch):
    t = finished(tmp_path)
    monkeypatch.setattr(cli, "copies", lambda task: errors.Path("/c"))
    block = errors.agent_block(t, others=["neural"])
    s = json.loads(yaml.safe_load("x: " + block["extra_args"].split(":", 1)[1])["x"][1])
    assert s["env"]["TSF_ANALYST"] == "1"
    assert "/c/**/errors/neural" in s["sandbox"]["filesystem"]["denyRead"]
    assert "Read(//c/**/errors/neural/**)" in s["permissions"]["deny"]
    assert "TSF_ANALYST" not in json.loads(yaml.safe_load(
        "x: " + errors.agent_block(t)["extra_args"].split(":", 1)[1])["x"][1]).get("env", {})  # the summary: all
    import os
    import subprocess
    import sys
    for script in ("forecast.py", "forecast_new.py", "validate.py", "zero_run.py"):
        r = subprocess.run([sys.executable, str(cli.RECIPE / script)], env={**os.environ, "TSF_ANALYST": "1"},
                           capture_output=True, text=True, check=False)
        assert r.returncode == 1 and "runs no model" in r.stderr, script


def test_report_lines_come_from_report_json_and_skip_what_it_lacks(tmp_path):
    (tmp_path / "report.json").write_text(json.dumps({"info": {}, "hints": {"per_origin": [
        {"origin": "2020-01-11", "mase": 0.5}]}}))
    assert errors.report_lines(tmp_path / "report.json") == ["MASE per validation window: 2020-01-11 0.5."]
    assert errors.report_lines(tmp_path / "missing.json") == []


# ---- the brief, the pin, restore on failure, escaping, the final champion, agent exit codes


def test_the_analysts_brief_is_the_pinned_skills_own_filled_in(tmp_path):
    t = tmp_path
    (t / errors.SKILL_IN_TASK).mkdir(parents=True)
    (t / errors.SKILL_IN_TASK / errors.BRIEF).write_text(BRIEF_TEXT)
    ctx = {"meta": {"history_end": "2020-01-22", "horizon": 2}, "not_covered": "no window covers Dec.",
           "w": {"n": 2, "cuts": ["2020-01-10", "2020-01-20"]}}
    b = errors.brief(t, {"code": "its recipe recipes/trees.yaml"}, ctx)
    assert "  In `this task folder`, to `2020-01-22`: `its recipe recipes/trees.yaml`, `2` windows of `2`, cuts " \
           "`2020-01-10, 2020-01-20`." in b and "no window covers Dec." in b and '{"id": ...}' in b
    assert "<BUDGET>" not in b and "no budget is set here" in b
    (t / errors.SKILL_IN_TASK / errors.BRIEF).write_text(BRIEF_TEXT + "8. <NEW_THING>\n")
    with pytest.raises(cli.Failed, match="<NEW_THING>"):
        errors.brief(t, {"code": "x"}, ctx)


def test_a_step_that_fails_half_way_leaves_the_previous_analysis(tmp_path, monkeypatch):
    t = finished(tmp_path)
    stand_ins(monkeypatch, t)
    errors.run(t, None)
    before = {p: (t / p).read_bytes() for p in ("errors/ERRORS.md", "RESULT.md")}

    def boom(*a):
        raise RuntimeError("half way")

    monkeypatch.setattr(errors, "render", boom)
    with pytest.raises(RuntimeError):
        errors.run(t, None)
    assert (t / "errors/ERRORS.md").read_bytes() == before["errors/ERRORS.md"]
    res = (t / "RESULT.md").read_bytes()
    kept = before["RESULT.md"][:before["RESULT.md"].rindex(b"Error analysis:")]
    assert res.startswith(kept) and res.count(b"\n", len(kept)) == 1  # still one line of ours: the failure
    assert b"Error analysis: failed (RuntimeError: half way)" in res and b"the previous one is kept" in res
    st = errors.subprocess.run(cli.GIT + ["-C", str(t), "status", "--porcelain", "--", "errors", "RESULT.md"],
                               capture_output=True, text=True, check=True).stdout
    assert st == ""  # and committed so


def test_the_long_history_stays_for_the_analysts(tmp_path, monkeypatch):
    t = finished(tmp_path)
    stand_ins(monkeypatch, t)
    errors.run(t, None)
    assert (t / errors.HISTORY).read_text().startswith("id,target,timestamp,actual\n")
    assert "errors/history_long.csv" in (cli.RECIPE / "config.error-analyst.yaml.tmpl").read_text()


def test_agent_text_cannot_break_the_tables_and_nan_is_no_number():
    assert errors.cell("a | b\nc") == "a \\| b c"
    assert not check.number("nan") and not check.number("inf") and check.number("0.3")


def test_the_final_champion_is_found_by_family_and_source_and_a_stale_report_is_refused(tmp_path):
    t = finished(tmp_path)
    s = json.loads((t / "champion/score.json").read_text())
    rows = [{"family": s["family"], "source": s["source"], "score": s["valid_score"], "where": "renamed"}]
    assert errors.final_row(t, rows) is rows[0]  # not by its text
    rows[0]["score"] = s["valid_score"] / 2  # trained again after the report
    with pytest.raises(cli.Failed, match="run `tsf report` again first"):
        errors.final_row(t, rows)


def test_nothing_to_analyse_is_said_here_before_the_background(tmp_path, monkeypatch, capsys):
    t = finished(tmp_path)
    monkeypatch.setattr(errors.task_settings, "load", lambda t_: {"error_analysis": {"champions": ["neural"]}})
    started = []
    monkeypatch.setattr(cli, "start_background", lambda *a, **k: started.append(a))
    cli.errors_after_report(t, argparse.Namespace(dir=str(t), foreground=False))
    assert started == [] and "which is no champion of this task" in capsys.readouterr().err
    (t / "champion/score.json").unlink()
    with pytest.raises(cli.Failed, match="no champion yet"):
        errors.plan(t)


def test_an_agents_failed_run_or_merge_is_named(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "autohelix_run", lambda *a, **k: 3)
    monkeypatch.setattr(cli, "merge_run", lambda *a: 1)
    got = errors.run_agents(tmp_path, None, ["error-analyst-trees"], {"error-analyst-trees": "error-analyst"})
    assert got == {"error-analyst-trees": "its run ended with exit 3 and its files could not be merged "
                                          "(.tsf/error-analyst-trees.log)"}


# ---- one lock per task, the step's state in RESULT.md


def hold(t, command):
    """Another tsf command holding the task's lock (as a second process would)."""
    (t / ".tsf").mkdir(exist_ok=True)
    lk = open(t / cli.TASK_LOCK, "a+")  # noqa: SIM115 -- held until the test closes it
    errors.fcntl.flock(lk, errors.fcntl.LOCK_EX | errors.fcntl.LOCK_NB)
    lk.truncate(0)
    lk.write(f"{command} {errors.os.getpid()}\n")
    lk.flush()
    return lk


def test_while_the_error_analysis_runs_train_report_and_errors_refuse(tmp_path, monkeypatch, capsys):
    t = finished(tmp_path)
    was = (t / "RESULT.md").read_bytes()
    lk = hold(t, "errors")
    for call in (lambda: cli.train(t, None, argparse.Namespace()), lambda: errors.run(t, None),
                 lambda: cli.cmd_report(argparse.Namespace(dir=str(t), foreground=True))):
        with pytest.raises(cli.Failed, match="`tsf errors` is already running in .*; follow it with `tsf status"):
            call()
    assert (t / "RESULT.md").read_bytes() == was
    started = spawned(monkeypatch, t)
    cli.errors_after_report(t, argparse.Namespace(dir=str(t), foreground=False))
    assert started == [] and "`tsf errors` is already running" in capsys.readouterr().err  # said here, not in a log
    lk.close()
    hold(t, "train").close()  # free again once it ends
    assert errors.plan(t)


def test_report_refuses_while_train_runs(tmp_path):
    t = finished(tmp_path)
    lk = hold(t, "train")
    with pytest.raises(cli.Failed, match="`tsf train` is already running"):
        cli.cmd_report(argparse.Namespace(dir=str(t), foreground=True))
    lk.close()


def test_result_md_says_running_then_the_result(tmp_path, monkeypatch):
    t = finished(tmp_path)
    stand_ins(monkeypatch, t)
    seen = []
    real = errors.render
    monkeypatch.setattr(errors, "render", lambda *a: seen.append((t / "RESULT.md").read_text()) or real(*a))
    errors.run(t, None)
    assert seen[0].rstrip("\n").splitlines()[-1].startswith("Error analysis: running (started ")
    last = (t / "RESULT.md").read_text().rstrip("\n").splitlines()
    assert last[-1].startswith(errors.RESULT_LINE) and not any("running" in x for x in last)


def test_the_check_reads_hypotheses_json_too(tmp_path):
    e = tmp_path / "errors"
    analysis(e / "trees")
    analysis(e / "neural", kinds="AAB")
    ids = {ch: [f["id"] for f in check.forms(e / ch)] for ch in ("trees", "neural")}

    def write(rows):
        (e / "hypotheses.json").write_text(json.dumps(rows))
        return check.hypotheses(e, ["trees"], {"neural": "zone PAYDAY: 3 form(s) of 2 kind(s)"})

    good = [{"champion": "trees", "id": i, "not_accepted": None} for i in ids["trees"]] + [
        {"champion": "neural", "id": i, "not_accepted": "zone PAYDAY: 3 form(s) of 2 kind(s)"} for i in ids["neural"]]
    assert write(good) == []
    assert write(good[1:]) == [f"form {ids['trees'][0]} of trees is not in hypotheses.json"]
    assert write([{**good[0], "not_accepted": "x"}, *good[1:]]) == [
        f"form {ids['trees'][0]} of trees: its analysis is accepted, but it is marked not_accepted"]
    assert write([*good[:-1], {**good[-1], "not_accepted": None}]) == [
        f"form {ids['neural'][-1]} of neural: its analysis is not accepted, but not_accepted gives no reason"]
    assert write([*good, {"champion": "ensemble", "id": "X-F1", "not_accepted": None}]) == [
        "form X-F1 of ensemble: ensemble was not analysed"]
    assert write({"x": 1}) == ["hypotheses.json must be a list of forms"]


# ---- a form's own keys, old kits, signals, setup, settings, NULL zones, the cache, git, batch


def test_a_forms_own_champion_key_does_not_move_it(tmp_path, monkeypatch):
    t = finished(tmp_path)
    stand_ins(monkeypatch, t)
    real = errors.analyse

    def analyse(*a):
        data = real(*a)
        f = t / "errors/trees/forms.json"
        fs = json.loads(f.read_text())
        fs[0]["champion"] = "LightGBM branch"  # an agent's extra key
        f.write_text(json.dumps(fs))
        cli.commit(t, "the agent's files", "errors")  # as its run's merge would
        data["trees"]["forms"][0]["champion"] = "LightGBM branch"
        return data

    monkeypatch.setattr(errors, "analyse", analyse)
    assert errors.run(t, None) is True
    hyp = json.loads((t / "errors/hypotheses.json").read_text())
    assert {h["champion"] for h in hyp} == {"statistical", "trees"}


@pytest.mark.parametrize("sig", [errors.signal.SIGTERM, errors.signal.SIGHUP])  # kill; the terminal closed
def test_a_stopped_step_puts_everything_back(tmp_path, monkeypatch, sig):
    t = finished(tmp_path)
    stand_ins(monkeypatch, t)
    errors.run(t, None)
    (t / "recipes/trees.yaml").write_text("trained\n")
    (t / "pool").mkdir(exist_ok=True)
    cli.commit(t, "trained", "recipes", "pool")
    before = {p: (t / p).read_bytes() for p in ("errors/ERRORS.md", "recipes/trees.yaml")}
    ended = []
    monkeypatch.setattr(cli, "stop_children", lambda signum: ended.append(("children", signum)))

    def exit_(code):
        ended.append(("exit", code))
        errors.GIT_LOCK.release()  # the process ends here: its lock with it
        raise SystemExit(code)

    monkeypatch.setattr(errors.os, "_exit", exit_)

    def stopped(*a):  # a kill in the middle: as blend_file leaves pool/ and recipes/
        (t / "recipes/trees.yaml").write_text("rewritten\n")
        (t / "pool/pool.pool.csv").write_text("x\n")
        errors.signal.getsignal(sig)(sig, None)

    monkeypatch.setattr(errors, "render", stopped)
    with pytest.raises(SystemExit):
        errors.run(t, None)
    assert ended == [("children", sig), ("children", sig), ("exit", 128 + sig)]  # again once no run can start
    assert {p: (t / p).read_bytes() for p in before} == before and not (t / "pool/pool.pool.csv").exists()
    assert f"Error analysis: failed (stopped by signal {sig})" in (t / "RESULT.md").read_text()
    assert errors.signal.getsignal(errors.signal.SIGTERM) is not None


def old_kit(t):
    """kit/ as a task made before the error analysis has it: the four scripts without the analyst's guard."""
    (t / "kit").mkdir(exist_ok=True)
    for f in errors.GUARDED:
        text = (cli.RECIPE / f).read_text()
        i = text.index('if os.environ.get("TSF_ANALYST")')
        (t / "kit" / f).write_text(text[:i] + text[text.index("\n\n", i) + 2:])
    cli.commit(t, "old kit", "kit")
    return {f: (t / "kit" / f).read_bytes() for f in errors.GUARDED}


def test_an_analyst_other_than_claude_code_is_refused_plainly(tmp_path):
    t = finished(tmp_path)
    (t / "autohelix/prep/config.yaml").write_text(yaml.safe_dump({"agent": {"cli": "codex", "timeout": "2h"}}))
    with pytest.raises(cli.Failed, match="needs Claude Code"):
        errors.plan(t)


def test_setup_says_an_unreachable_skill_host_plainly(monkeypatch, capsys):
    monkeypatch.setattr(cli, "ensure_env", lambda: "env")

    def no_net():
        raise cli.Failed("the error-analysis skill could not be fetched (is the network up, is the host reachable?)")

    monkeypatch.setattr(errors, "skill_dir", no_net)
    monkeypatch.setattr(sys, "argv", ["tsf", "setup"])
    with pytest.raises(SystemExit) as e:
        cli.main()
    assert str(e.value.code).startswith("tsf: the error-analysis skill could not be fetched")  # a message, exit 1


def test_a_custom_baseline_champion_whose_results_are_gone_is_said_plainly(tmp_path):
    t = finished(tmp_path)
    s = json.loads((t / "champion/score.json").read_text())
    (t / "champion/score.json").write_text(json.dumps({**s, "family": "custom baseline", "source": "custom"}))
    with pytest.raises(cli.Failed, match="custom baseline.*results are gone"):
        errors.plan(t)


def test_a_misspelt_champion_name_is_refused(tmp_path):
    t = finished(tmp_path)
    (t / "settings.yaml").write_text("error_analysis: {champions: [trees, statistcal]}\n")
    with pytest.raises(cli.Failed, match="statistcal.*statistical, trees"):
        errors.plan(t)


def test_a_zone_named_null_is_refused(tmp_path):
    analysis(tmp_path / "e/trees", zones=("NULL", "HOLIDAY"))
    assert any("NULL" in x and "reserved" in x for x in check.analysis(tmp_path / "e/trees"))


def test_the_skill_cache_is_keyed_by_the_commit(tmp_path, monkeypatch):
    sha = skill_repo(tmp_path / "repo")
    monkeypatch.setattr(errors, "pin", lambda: ("v9.9.9", sha, "unused"))
    d = errors.skill_dir(repo=str(tmp_path / "repo"), root=tmp_path / "cache")
    assert d.name == f"forecast-error-analysis-v9.9.9-{sha[:12]}"


def test_an_analyst_cannot_read_the_others_through_git(tmp_path):
    t = finished(tmp_path)
    s = json.loads(json.loads(re.search(r"extra_args: (.*)", errors.agent_block(t, ["trees"])["extra_args"]).group(1))[1])
    assert f"{cli.copies(t)}/**/.git" in s["sandbox"]["filesystem"]["denyRead"]
    assert f"Read(/{cli.copies(t)}/**/.git/**)" in s["permissions"]["deny"]


def test_the_step_commits_only_its_own_paths(tmp_path, monkeypatch):
    t = finished(tmp_path)
    stand_ins(monkeypatch, t)
    (t / "pool").mkdir(exist_ok=True)
    (t / "pool/mine.txt").write_text("the person's own work\n")
    errors.run(t, None)
    st = errors.subprocess.run(cli.GIT + ["-C", str(t), "status", "--porcelain", "-uall", "pool"], capture_output=True,
                               text=True, check=True).stdout
    assert st == "?? pool/mine.txt\n"  # not taken into the step's commit


def test_batch_reports_under_the_task_lock(tmp_path, monkeypatch):
    t = finished(tmp_path)
    held = []
    real = cli.task_lock

    def lock(t_, command):
        held.append(command)
        return real(t_, command)

    monkeypatch.setattr(cli, "task_lock", lock)
    monkeypatch.setattr(cli, "train", lambda *a: [])
    monkeypatch.setattr(cli, "errors_after_report", lambda *a: "error analysis: x")
    monkeypatch.setattr(cli, "ensure_env", lambda: None)
    (t / "RESULT.md").unlink()
    (t / "champion/score.json").unlink()  # not reported yet: batch trains and reports it
    with contextlib.suppress(SystemExit):
        cli.cmd_batch(argparse.Namespace(dir=str(tmp_path), foreground=True))
    assert "report" in held


def test_a_failing_restore_does_not_hide_the_first_error(tmp_path, monkeypatch, capsys):
    t = finished(tmp_path)
    stand_ins(monkeypatch, t)

    def boom(*a):
        raise RuntimeError("the first error")

    def bad_restore(*a):
        raise OSError("disk full")

    monkeypatch.setattr(errors, "render", boom)
    monkeypatch.setattr(errors, "restore", bad_restore)
    with pytest.raises(RuntimeError, match="the first error"):
        errors.run(t, None)
    assert "disk full" in capsys.readouterr().err


def test_the_metrics_the_skill_checks_come_from_its_own_command_line(tmp_path):
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts/fea_report.py").write_text(
        "import argparse\np = argparse.ArgumentParser()\n"
        "p.add_argument('--stated-metric', choices=['mase', 'rmsse'])\np.parse_args()\n")
    assert errors.skill_metrics(None, tmp_path) == {"mase", "rmsse"}


def test_a_summary_not_accepted_is_said_plainly_and_every_zone_kept_under_its_champion(tmp_path, monkeypatch):
    t = finished(tmp_path)
    calls = stand_ins(monkeypatch, t)
    real = errors.run_agents

    def agents(t_, env, configs, roles, **k):
        got = real(t_, env, configs, roles)
        if configs == [errors.SUMMARY]:  # both of its turns: a summary that loses every zone
            (t_ / "errors/summary.json").write_text(json.dumps({"common": [], "own": {}}))
        return got

    monkeypatch.setattr(errors, "run_agents", agents)
    assert errors.run(t, None) is True and calls
    md = (t / "errors/ERRORS.md").read_text()
    assert "The summary of the champions' errors was not accepted (zone HOLIDAY of statistical is in no common " \
           "error and not in statistical's own errors" in md and "every zone is listed under its own champion." in md
    assert "Zones: 4 (common 0, own 4)." in md


def test_a_blend_champion_shows_both_its_scores_labelled(tmp_path):
    t = finished(tmp_path)
    add_pool(t, honest=1.0, in_sample=0.9)
    pool(t / "pool/pool.pool.csv", level=3.0)
    ens = next(c for c in errors.champions(t) if c["name"] == "ensemble")
    assert (ens["score"], ens["held_out"]) == (0.9, 1.0)
    ens.update(status={"reproduced": True, "why": ""}, analysis="skipped", why="x")
    line = errors.champion_section(t, ens, {}, {"metric": "MASE"})[1]
    assert "MASE 0.9 on the windows its weights were fitted on (the score checked here)" in line
    assert "held out 1.0 (each window scored with weights picked on the others, as in RESULT.md)" in line
    trees = next(c for c in errors.champions(t) if c["name"] == "trees")
    assert trees["held_out"] is None and "held out" not in errors.champion_section(t, {
        **trees, "analysis": "skipped", "why": "x"}, {}, {"metric": "MASE"})[1]


def test_the_agents_configs_are_final_and_committed_before_any_run_starts(tmp_path, monkeypatch):
    # runs start all at once: a config one of them still had to write and commit would move the others' checkout
    t = finished(tmp_path)
    (t / "settings.yaml").write_text("agents: {default: {model: some-model, effort: high}}\n")
    cli.commit(t, "agents", "settings.yaml")
    calls = stand_ins(monkeypatch, t)
    real = calls.copy

    def check_then(t_, env, configs, roles, **k):
        for c in configs:
            assert not cli.set_agent(t_, c, roles[c]), c  # nothing left for autohelix_run to write
        return stand(t_, env, configs, roles)

    stand = errors.run_agents
    monkeypatch.setattr(errors, "run_agents", check_then)
    assert errors.run(t, None) is True and real
    assert "model: some-model" in (t / "autohelix/error-analyst-trees/config.yaml").read_text()


def spawned(monkeypatch, t):
    """subprocess.Popen in start_background, recorded: whether the task was locked while the job started, and how."""
    got = []

    class P:
        pid = 4242

        def __init__(self, cmd, **k):
            try:
                cli.lock_free(t, "train")
                got.append(("free", k))
            except cli.Failed as e:
                got.append((str(e), k))

    monkeypatch.setattr(cli.subprocess, "Popen", P)
    return got


@pytest.mark.parametrize("command", ["errors", "train"])
def test_a_background_job_starts_holding_the_task_lock_and_hands_it_over(tmp_path, monkeypatch, command):
    t = finished(tmp_path)
    got = spawned(monkeypatch, t)
    monkeypatch.setattr(cli, "prep_written", lambda t_: True)
    cli.start_background(argparse.Namespace(command=command, dir=str(t)), t, [command, str(t)])
    (why, k), = got
    assert f"`tsf {command}` is already running" in why  # no moment with the task free for another command
    fd = int(k["env"]["TSF_LOCK_FD"])
    assert k["pass_fds"] == (fd,)


def test_the_report_hands_its_own_lock_to_the_analysis_it_starts(tmp_path, monkeypatch):
    t = finished(tmp_path)
    got = spawned(monkeypatch, t)
    monkeypatch.setattr(cli, "report", lambda t_: "reported")
    cli.cmd_report(argparse.Namespace(dir=str(t), foreground=False))
    (why, k), = got
    assert "`tsf errors` is already running" in why and "TSF_LOCK_FD" in k["env"]
    cli.lock_free(t, "train")  # the report itself has let go


def test_a_job_takes_over_the_lock_it_was_handed(tmp_path, monkeypatch):
    import fcntl
    import os
    t = finished(tmp_path)
    (t / ".tsf").mkdir(exist_ok=True)
    with open(t / cli.TASK_LOCK, "a+") as lk:  # the parent's lock, inherited: this process holds it
        fcntl.flock(lk, fcntl.LOCK_EX | fcntl.LOCK_NB)
        monkeypatch.setenv("TSF_LOCK_FD", str(os.dup(lk.fileno())))
    with cli.task_lock(t, "errors"), pytest.raises(cli.Failed, match="`tsf errors` is already running"):
        cli.lock_free(t, "train")
    cli.lock_free(t, "train")  # freed when the job's step ends
    assert "TSF_LOCK_FD" not in os.environ


def test_the_step_takes_the_lock_before_it_commits_anything(tmp_path, monkeypatch):
    t = finished(tmp_path)
    seen = []
    monkeypatch.setattr(cli, "migrate_agents", lambda t_: seen.append(pytest.raises(cli.Failed, cli.lock_free, t_, "x")))
    monkeypatch.setattr(errors, "skill_dir", lambda: (_ for _ in ()).throw(cli.Failed("stop here")))
    with pytest.raises(cli.Failed, match="stop here"):
        errors.run(t, None)
    assert seen


def test_the_handed_lock_stays_held_by_a_real_job_after_the_caller_lets_go(tmp_path):
    import subprocess
    t = finished(tmp_path)
    job = ("import sys, time; from pathlib import Path; from tsfactory import cli\n"
           "with cli.task_lock(Path(sys.argv[1]), 'errors'):\n    print('in', flush=True); time.sleep(3)\n")
    with cli.task_lock(t, "errors") as lk:
        p = subprocess.Popen([sys.executable, "-c", job, str(t)], pass_fds=(lk.fileno(),), stdout=subprocess.PIPE,
                             text=True, env={**__import__("os").environ, cli.LOCK_FD: str(lk.fileno())})
    assert p.stdout.readline() == "in\n"  # the job took the lock over, with the caller gone from it
    with pytest.raises(cli.Failed, match="`tsf errors` is already running"):
        cli.lock_free(t, "train")
    p.wait(10)
    cli.lock_free(t, "train")


def test_status_says_when_the_running_line_is_left_by_a_step_that_died(tmp_path, capsys, monkeypatch):
    t = finished(tmp_path)
    errors.add_result_line(t, "running (started 2026-01-01 10:00; `tsf status t`)")
    monkeypatch.setattr(cli, "families", lambda t_: [])
    lk = hold(t, "errors")  # still at work: nothing to say
    cli.cmd_status(argparse.Namespace(dir=str(t)))
    assert "stopped" not in capsys.readouterr().out
    lk.close()  # gone without putting the task back (kill -9, out of memory, a restart): the lock goes with it
    (t / cli.TASK_LOCK).write_text("errors 999999999\n")  # and its record names a pid that no longer runs
    cli.cmd_status(argparse.Namespace(dir=str(t)))
    out = capsys.readouterr().out
    assert "error analysis: RESULT.md says it is running, but no tsf command holds the task" in out
    assert f"run `tsf errors {t}` again" in out
    cli.lock_free(t, "train")  # status only looked
    errors.add_result_line(t)
    cli.cmd_status(argparse.Namespace(dir=str(t)))
    assert "error analysis:" not in capsys.readouterr().out


def test_a_step_that_died_half_way_is_put_back_by_the_next_one(tmp_path, monkeypatch):
    t = finished(tmp_path)
    was = old_kit(t)
    result = (t / "RESULT.md").read_text()
    stand_ins(monkeypatch, t)

    def died(t_, env, configs, roles, **k):  # kill -9 while the analysts work: its commits stay, nothing put back
        raise SystemExit("killed")

    agents, restore = errors.run_agents, errors.restore
    monkeypatch.setattr(errors, "run_agents", died)
    monkeypatch.setattr(errors, "restore", lambda *a, **k: None)
    with pytest.raises(SystemExit):
        errors.run(t, None)
    monkeypatch.setattr(errors, "run_agents", agents)
    monkeypatch.setattr(errors, "restore", restore)
    assert errors.run(t, None) is True
    assert {f: (t / "kit" / f).read_bytes() for f in errors.GUARDED} == was
    assert (t / "RESULT.md").read_text().startswith(result.rstrip("\n").rsplit("\nError analysis:", 1)[0])
    assert "running" not in (t / "RESULT.md").read_text().splitlines()[-1]


@pytest.mark.parametrize("outcome, want", [
    ("accepted", "error analysis: 2 of 2 champions analysed"),
    ("failed", "error analysis failed (no skill here)"),
    ("bug", "error analysis failed (a bug, see above: ValueError: a bug)"),
    ("off", "error analysis: switched off")])
def test_batch_shows_the_error_analysis_in_its_table(tmp_path, monkeypatch, capsys, outcome, want):
    t = finished(tmp_path)
    stand_ins(monkeypatch, t)
    monkeypatch.setattr(cli, "train", lambda *a: [])
    monkeypatch.setattr(cli, "report", lambda t_: "reported")
    monkeypatch.setattr(cli, "ensure_env", lambda: None)
    if outcome == "failed":
        monkeypatch.setattr(errors, "skill_dir", lambda: (_ for _ in ()).throw(cli.Failed("no skill here")))
    if outcome == "bug":
        monkeypatch.setattr(errors, "context", lambda *a: (_ for _ in ()).throw(ValueError("a bug")))
    if outcome == "off":
        (t / "settings.yaml").write_text("error_analysis: false\n")
        cli.commit(t, "off", "settings.yaml")
    (t / "champion/score.json").rename(t / "score.json")
    monkeypatch.setattr(cli, "report", lambda t_: (t / "score.json").rename(t / "champion/score.json"))
    with contextlib.suppress(SystemExit):
        cli.cmd_batch(argparse.Namespace(dir=str(tmp_path), foreground=True, parallel=False))
    row = next(x for x in capsys.readouterr().out.splitlines() if x.startswith("| t |"))
    assert want in row, row


@pytest.mark.parametrize("command", ["prep", "custom-baseline"])
def test_prep_and_custom_baseline_refuse_while_another_command_holds_the_task(tmp_path, monkeypatch, command):
    t = finished(tmp_path)
    monkeypatch.setattr(cli, "ensure_env", lambda: None)
    head = errors.git(t, "rev-parse", "HEAD").stdout
    lk = hold(t, "errors")
    a = argparse.Namespace(dir=str(t), redo=True, request=None, src=str(tmp_path), note=None, replace=True)
    with pytest.raises(cli.Failed, match="`tsf errors` is already running"):
        cli.cmd_prep(a) if command == "prep" else cli.cmd_custom_baseline(a)
    assert errors.git(t, "rev-parse", "HEAD").stdout == head  # nothing committed
    lk.close()


def test_a_background_prep_starts_holding_the_task_lock(tmp_path, monkeypatch):
    t = finished(tmp_path)
    got = spawned(monkeypatch, t)
    cli.start_background(argparse.Namespace(command="prep", dir=str(t)), t, ["prep", str(t)])
    assert "`tsf prep` is already running" in got[0][0]


@pytest.mark.parametrize("command", ["prep", "train", "batch", "errors"])
def test_a_foreground_job_stops_its_children_when_the_terminal_closes(command, monkeypatch):
    got = {}
    monkeypatch.setattr(sys, "argv", ["tsf", command, "x", "--foreground"])
    monkeypatch.setattr(cli, "sandbox_tools", lambda: None)
    monkeypatch.setattr(cli, f"cmd_{command}", lambda a: got.update(
        {s: cli.signal.getsignal(s) for s in (cli.signal.SIGTERM, cli.signal.SIGHUP)}))
    old = {s: cli.signal.getsignal(s) for s in (cli.signal.SIGTERM, cli.signal.SIGHUP)}
    try:
        cli.main()
    finally:
        for s, h in old.items():
            cli.signal.signal(s, h)
    assert got[cli.signal.SIGTERM] is cli.stop_with_children and got[cli.signal.SIGHUP] is cli.stop_with_children


def test_stopping_the_children_survives_a_closed_terminal(monkeypatch):
    sent = []
    monkeypatch.setattr(cli, "descendants", lambda pid: [111])
    monkeypatch.setattr(cli, "alive", lambda p: not sent)
    monkeypatch.setattr(cli.os, "kill", lambda p, s: sent.append((p, s)))

    def gone(*a, **k):
        raise OSError(5, "Input/output error")  # print to a terminal that is gone

    monkeypatch.setattr("builtins.print", gone)
    cli.stop_children(cli.signal.SIGHUP)
    assert sent == [(111, cli.signal.SIGTERM)]


def test_a_stop_lets_no_new_analyst_start(tmp_path, monkeypatch):
    # one after another: the worker would start the next analyst as soon as the stop kills the first one's run
    errors.STOPPING.clear()  # a stop in an earlier test ends no process here
    started, gate = [], threading.Event()

    def autohelix_run(t_, env, config, a, lock=None, **k):
        with lock:  # as cli.autohelix_run: the run starts under the lock
            started.append(config)
        gate.wait(5)  # the run, until the stop kills it (5 s: a bound in case the test is wrong, never reached)
        return 143

    monkeypatch.setattr(cli, "autohelix_run", autohelix_run)
    monkeypatch.setattr(cli, "merge_run", lambda *a: None)

    def agents():
        with contextlib.suppress(Exception):  # the stopped worker's own error: the process would be ending
            errors.run_agents(tmp_path, None, ["a", "b"], dict.fromkeys("ab", "error-analyst"))

    th = threading.Thread(target=agents, daemon=True)
    th.start()
    end = time.time() + 5  # a bound in case the test is wrong: the first run starts at once
    while not started and time.time() < end:
        time.sleep(0.01)
    errors.halt()  # what a stop does first: no run starts after it
    gate.set()  # the first run ends (killed); the worker goes on to the next one
    th.join(5)  # a bound in case the test is wrong: the worker ends at once
    errors.STOPPING.clear()
    assert started == ["a"] and not th.is_alive()


def dead_step(monkeypatch, t, at="agents", before=None):
    """errors.run killed with kill -9: at the agents (its commits made), or in the commit of its running line; nothing
    put back, as a process that dies leaves it. `before`: done to the task just before it dies. After stand_ins()."""
    agents, restore, commit = errors.run_agents, errors.restore, cli.commit

    def killed(*a, **k):
        if before:
            before()
        raise SystemExit("killed")

    if at == "agents":
        monkeypatch.setattr(errors, "run_agents", killed)
    else:
        monkeypatch.setattr(cli, "commit", lambda t_, msg, *p: killed() if msg == "Error analysis: running"
                            else commit(t_, msg, *p))
    def no_put_back(*a, **k):  # a dead process puts nothing back
        raise RuntimeError("dead")

    monkeypatch.setattr(errors, "restore", no_put_back)
    with pytest.raises(SystemExit):
        errors.run(t, None)
    monkeypatch.setattr(errors, "run_agents", agents)
    monkeypatch.setattr(errors, "restore", restore)
    monkeypatch.setattr(cli, "commit", commit)


def test_a_report_after_a_step_that_died_puts_its_files_back_first(tmp_path, monkeypatch):
    t = finished(tmp_path)
    was = old_kit(t)
    stand_ins(monkeypatch, t)
    dead_step(monkeypatch, t)
    cli.report(t)  # what the person runs next: it rewrites RESULT.md, the running line with it
    assert errors.run(t, None) is True
    assert {f: (t / "kit" / f).read_bytes() for f in errors.GUARDED} == was
    assert (t / "champion/forecast.py").read_bytes() == (t / "kit/forecast.py").read_bytes()


def test_a_step_that_died_before_committing_its_running_line_brings_back_no_older_report(tmp_path, monkeypatch):
    t = finished(tmp_path)
    stand_ins(monkeypatch, t)
    assert errors.run(t, None) is True  # an earlier analysis, all well
    new = (t / "RESULT.md").read_text().replace("# Result", "# NEW REPORT", 1)
    (t / "RESULT.md").write_text(new)
    cli.commit(t, "a new report", "RESULT.md")
    dead_step(monkeypatch, t, at="running")
    assert errors.run(t, None) is True
    assert (t / "RESULT.md").read_text().startswith("# NEW REPORT")


def test_a_step_that_died_in_the_blend_rerun_gets_pool_and_recipes_back(tmp_path, monkeypatch):
    t = finished(tmp_path)
    (t / "pool").mkdir(exist_ok=True)
    cli.commit(t, "trained", "recipes", "pool")
    was = {p: p.read_bytes() for p in (t / "recipes").glob("*")}

    def rewritten():  # what kit/pool.py leaves half way
        (t / "recipes/trees.yaml").write_text("half written\n")
        (t / "pool/pool.pool.csv").write_text("half")

    stand_ins(monkeypatch, t)
    dead_step(monkeypatch, t, before=rewritten)
    errors.died(t)
    assert {p: p.read_bytes() for p in (t / "recipes").glob("*")} == was
    assert not (t / "pool/pool.pool.csv").exists()


def test_a_copy_without_tsf_still_knows_where_the_dead_step_began(tmp_path, monkeypatch):
    t = finished(tmp_path)
    was = old_kit(t)
    stand_ins(monkeypatch, t)
    dead_step(monkeypatch, t)
    errors.shutil.rmtree(t / ".tsf")  # not in git: a copy or clone of the task has none
    errors.died(t)
    assert {f: (t / "kit" / f).read_bytes() for f in errors.GUARDED} == was


def test_nohup_still_keeps_a_foreground_run_alive_when_the_terminal_closes(tmp_path, monkeypatch):
    S = cli.signal
    old = {s: S.getsignal(s) for s in (S.SIGTERM, S.SIGHUP)}
    S.signal(S.SIGHUP, S.SIG_IGN)  # as nohup starts it
    try:
        got = {}
        monkeypatch.setattr(sys, "argv", ["tsf", "train", "x", "--foreground"])
        monkeypatch.setattr(cli, "sandbox_tools", lambda: None)
        monkeypatch.setattr(cli, "cmd_train", lambda a: got.update(main=S.getsignal(S.SIGHUP)))
        cli.main()
        t = finished(tmp_path)
        stand_ins(monkeypatch, t)
        monkeypatch.setattr(errors, "render", lambda *a, **k: got.update(step=S.getsignal(S.SIGHUP)) or "")
        with contextlib.suppress(Exception):
            errors.run(t, None)
        assert got == {"main": S.SIG_IGN, "step": S.SIG_IGN}
    finally:
        for s, h in old.items():
            S.signal(s, h)


def test_status_looks_at_a_dead_step_without_the_lock_and_without_tsf(tmp_path, monkeypatch):
    t = finished(tmp_path)
    errors.add_result_line(t, "running (started 2026-01-01 10:00 from commit " + "a" * 40 + "; `tsf status t`)")
    took = []
    monkeypatch.setattr(cli.fcntl, "flock", lambda *a: took.append(a))
    assert not (t / ".tsf").exists()  # a copy of the task: .tsf/ is not in git
    assert "run `tsf errors" in cli.stale_analysis(t)
    (t / ".tsf").mkdir()
    (t / cli.TASK_LOCK).write_text("errors 999999999\n")  # its holder is gone
    assert "run `tsf errors" in cli.stale_analysis(t)
    (t / cli.TASK_LOCK).write_text(f"errors {errors.os.getpid()}\n")  # it runs
    assert cli.stale_analysis(t) is None
    assert took == []  # a look only: a command starting now is not refused by it


def test_the_lock_names_its_holder_and_its_pid(tmp_path):
    t = finished(tmp_path)
    with cli.task_lock(t, "errors"):
        assert (t / cli.TASK_LOCK).read_text().split() == ["errors", str(errors.os.getpid())]
        with pytest.raises(cli.Failed, match=r"`tsf errors` is already running"):
            cli.lock_free(t, "train")


def test_a_handed_lock_is_checked_and_not_passed_on(tmp_path, monkeypatch):
    import fcntl
    import os
    t = finished(tmp_path)
    (t / ".tsf").mkdir(exist_ok=True)
    with open(tmp_path / "other", "a+") as other:  # not this task's lock: a stale or foreign TSF_LOCK_FD
        monkeypatch.setenv(cli.LOCK_FD, str(other.fileno()))
        with cli.task_lock(t, "errors") as lk:
            assert os.fstat(lk.fileno()).st_ino == os.stat(t / cli.TASK_LOCK).st_ino
        assert not other.closed and other.read() == ""  # left alone
    with open(t / cli.TASK_LOCK, "a+") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fd = os.dup(lk.fileno())
        os.set_inheritable(fd, True)  # as pass_fds hands it to the job
        monkeypatch.setenv(cli.LOCK_FD, str(fd))
    with cli.task_lock(t, "errors") as got:
        assert got.fileno() == fd and not os.get_inheritable(fd)  # the job's own children do not get it


def test_the_batch_note_comes_from_the_step_not_from_errors_md_text(tmp_path, monkeypatch):
    t = finished(tmp_path)
    stand_ins(monkeypatch, t)
    monkeypatch.setattr(cli, "ensure_env", lambda: None)
    monkeypatch.setattr(errors, "render", lambda *a, **k: "# some other header\n")
    note = cli.errors_after_report(t, argparse.Namespace(dir=str(t), foreground=True))
    assert note == "error analysis: 2 of 2 champions analysed"


def test_a_batch_cell_is_one_line_without_column_bars():
    assert cli.one_cell("failed (a | b\nc)") == "failed (a \\| b c)"


def test_a_put_back_clears_a_git_index_lock_a_stop_left(tmp_path, monkeypatch):
    t = finished(tmp_path)
    start = errors.git(t, "rev-parse", "HEAD").stdout.strip()
    (t / "RESULT.md").write_text("half\n")
    (t / ".git/index.lock").write_text("")  # a git of the step killed half way
    errors.restore(t, start, "stopped")
    assert not (t / ".git/index.lock").exists()
    assert errors.git(t, "status", "--porcelain", "--untracked-files=no").stdout == ""



MODEL_SCRIPTS = ("free_par/forecast.py", "custom_baseline_branch/forecast.py", "custom_baseline/forecast.py",
                 "custom_baseline/kit/validate.py", "champion/forecast.py", "pool/members/m1/forecast.py")


def test_the_step_edits_no_model_script_and_the_agents_shells_cannot_read_one(tmp_path, monkeypatch):
    t = finished(tmp_path)
    was = old_kit(t)  # a kit made before the analyst's guard: left as it is too
    for rel in MODEL_SCRIPTS:
        (t / rel).parent.mkdir(parents=True, exist_ok=True)
        (t / rel).write_text("print('trained a model')\n")
    cli.commit(t, "the branches' code", *{r.split("/")[0] for r in MODEL_SCRIPTS})
    start = errors.git(t, "rev-parse", "HEAD").stdout.strip()
    before = {r: (t / r).read_bytes() for r in MODEL_SCRIPTS}
    stand_ins(monkeypatch, t)
    assert errors.run(t, None) is True
    paths = [*MODEL_SCRIPTS, *[f"kit/{f}" for f in errors.GUARDED]]
    assert errors.git(t, "log", "--oneline", f"{start}..HEAD", "--", *paths).stdout == ""  # no commit touched one
    assert {r: (t / r).read_bytes() for r in MODEL_SCRIPTS} == before
    assert {f: (t / "kit" / f).read_bytes() for f in errors.GUARDED} == was
    monkeypatch.setattr(cli, "copies", lambda task: errors.Path("/c"))
    for others in (["neural"], []):  # an analyst's settings, the summary agent's
        block = errors.agent_block(t, others=others)
        s = json.loads(yaml.safe_load("x: " + block["extra_args"].split(":", 1)[1])["x"][1])
        fs = s["sandbox"]["filesystem"]
        assert {f"/c/**/{n}" for n in errors.GUARDED} <= set(fs["denyRead"])  # its shell: none opens (runs, copies)
        assert not [r for r in fs["allowRead"] if r.endswith("/.git/objects")]  # nor rebuilds one from git
        assert s["env"]["TSF_ANALYST"] == "1"


def test_a_command_after_a_dead_step_puts_it_back_first_so_its_own_work_stays(tmp_path, monkeypatch):
    t = finished(tmp_path)
    (t / "pool").mkdir(exist_ok=True)
    cli.commit(t, "trained", "recipes", "pool")
    stand_ins(monkeypatch, t)
    dead_step(monkeypatch, t)  # kill -9 in the analysis
    with cli.task_lock(t, "train"):  # what `tsf train` does next: a new recipe, a branch's code, a pool
        (t / "recipes/trees.yaml").write_text("retrained\n")
        (t / "free_par").mkdir(exist_ok=True)
        (t / "free_par/forecast.py").write_text("print('new')\n")
        (t / "pool").mkdir(exist_ok=True)
        (t / "pool/pool.yaml").write_text("new\n")
        cli.commit(t, "trained again", "recipes", "free_par", "pool")
    assert "stopped half way" in (t / "RESULT.md").read_text()  # put back when train took the lock, not after it
    errors.died(t)  # what `tsf report` does first
    assert (t / "recipes/trees.yaml").read_text() == "retrained\n" and (t / "pool/pool.yaml").exists()
    assert (t / "free_par/forecast.py").read_text() == "print('new')\n"


def test_a_step_killed_after_its_last_commit_is_not_rolled_back(tmp_path, monkeypatch):
    t = finished(tmp_path)
    stand_ins(monkeypatch, t)
    record = []
    unlink = errors.Path.unlink

    def killed(self, *a, **k):  # kill -9 between the last commit and the removal of its record
        if self.name == errors.Path(errors.STARTED).name:
            record.append(self.read_text())
            raise SystemExit("killed")
        return unlink(self, *a, **k)

    monkeypatch.setattr(errors.Path, "unlink", killed)
    with pytest.raises(SystemExit):
        errors.run(t, None)
    monkeypatch.setattr(errors.Path, "unlink", unlink)
    assert record and (t / errors.STARTED).exists()
    done = (t / "errors/ERRORS.md").read_bytes()
    errors.died(t)
    assert (t / "errors/ERRORS.md").read_bytes() == done and not (t / errors.STARTED).exists()
    assert "failed" not in (t / "RESULT.md").read_text().splitlines()[-1]


def test_a_failed_step_leaves_uncommitted_files_of_others_alone(tmp_path, monkeypatch):
    t = finished(tmp_path)
    (t / "custom_baseline").mkdir(exist_ok=True)
    (t / "custom_baseline/forecast.py").write_text("v1\n")
    cli.commit(t, "a custom baseline", "custom_baseline")
    (t / "custom_baseline/forecast.py").write_text("v2, not committed\n")
    (t / "free_par").mkdir(exist_ok=True)
    (t / "free_par/forecast.py").write_text("untracked\n")
    stand_ins(monkeypatch, t)
    monkeypatch.setattr(errors, "run_agents", lambda *a, **k: (_ for _ in ()).throw(cli.Failed("the agents failed")))
    with pytest.raises(cli.Failed):
        errors.run(t, None)
    assert (t / "custom_baseline/forecast.py").read_text() == "v2, not committed\n"
    assert (t / "free_par/forecast.py").read_text() == "untracked\n"



def test_a_second_stop_while_the_first_is_handled_changes_nothing(tmp_path, monkeypatch):
    t = finished(tmp_path)
    stand_ins(monkeypatch, t)
    ended = []

    def children(signum):  # a second `kill` while the first stop waits for the agents to end
        ended.append(("children", signum))
        if len(ended) == 1:
            errors.signal.getsignal(errors.signal.SIGTERM)(errors.signal.SIGTERM, None)

    def exit_(code):
        ended.append(("exit", code))
        errors.GIT_LOCK.release()  # the process ends here: its lock with it
        raise SystemExit(code)

    monkeypatch.setattr(cli, "stop_children", children)
    monkeypatch.setattr(errors.os, "_exit", exit_)
    monkeypatch.setattr(errors, "render", lambda *a: errors.signal.getsignal(errors.signal.SIGTERM)(15, None))
    with pytest.raises(SystemExit):  # before the fix: hangs here (the second stop waits for the lock the first holds)
        errors.run(t, None)
    assert ended == [("children", 15), ("children", 15), ("exit", 143)]  # the second stop: nothing of its own
    assert "Error analysis: failed (stopped by signal 15)" in (t / "RESULT.md").read_text()

