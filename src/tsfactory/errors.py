"""The error-analysis step (`tsf errors DIR`; also at the end of `tsf report` and `tsf batch`): where each champion of
a finished task errs, and hypotheses about what it lacks, in errors/ERRORS.md and errors/hypotheses.json.

1. Champions: each family's result, the free branches' best accepted steps, the ensemble branch's result and the final
   champion (champion/score.json), without repeats; settings.yaml `error_analysis: {champions: ...}` narrows them.
2. Each champion's own forecasts on the validation windows (its pool.csv, kit/pool.py's members; never the task's
   output/pool.csv, which holds the last validated recipe; a blend of tsf train's: pool/pool.pool.csv or
   pool/dwabi_tsf.pool.csv, which kit/pool.py and kit/dwabi_tsf.py write; a task trained before they did: those
   scripts once more, kept only if the blend comes out the same). A champion without one (a baseline) is validated
   once (kit/validate.py).
3. The skill's deterministic report (forecast-error-analysis, pinned in FEA_VERSION) on it, with the history and the
   champion's stated score: a score that does not reproduce stops that champion's analysis.
4. One analyst agent per champion (an AutoHelix run, autohelix/error-analyst-<champion>/; settings.yaml agents role
   error-analyst), all at once (--one-by-one: one after another): it writes errors/<champion>/ (ANALYSIS.md, zones.csv, forms.json).
5. A check by code (errors_check.py) after its turn; failed, the agent gets the check's text and one more turn; failed
   again, the analysis is not accepted (the step goes on).
6. A summary agent (autohelix/error-summary/, role error-summary) arranges the accepted zones into errors shared by
   champions and their own (errors/summary.json); 7. checked by code the same way. ERRORS.md and hypotheses.json are
   built by code from it and the analysts' files: every number is copied, none computed by an agent.
Then one line in RESULT.md points to errors/ERRORS.md, and errors/ is committed."""
import argparse
import csv
import fcntl
import hashlib
import json
import shutil
import subprocess
import tarfile
import tempfile
import threading
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

from tsfactory import cli
from tsfactory import errors_check as check
from tsfactory.recipe import settings as task_settings

PIN = cli.PKG / "FEA_VERSION"
SKILL_IN_ARCHIVE = "skills/forecast-error-analysis"  # the skill's folder in the repository
SKILL_IN_TASK = f"{cli.KIT}/forecast-error-analysis"  # where the agents read it (their sandbox reads only the task)
ANALYST, SUMMARY = "error-analyst", "error-summary"  # settings.yaml agents roles
METRICS = {"mase", "mae", "rmse", "mape", "smape", "wape"}  # what fea_report.py recomputes (--stated-metric)
RESULT_LINE = "Error analysis: errors/ERRORS.md"
# The three lines per champion that ERRORS.md copies from its fea report.md (their first words there).
REPORT_LINES = ("- **Against the seasonal naive", "Concentration:", "Per origin")


# ---- the skill, pinned


def pin() -> tuple:
    """(tag, sha256 of GitHub's archive of it, repository URL) from FEA_VERSION's first two lines."""
    lines = PIN.read_text().splitlines()
    tag, sha = lines[0].split()
    return tag, sha, lines[1].strip()


def skill_dir(url: str | None = None, sha: str | None = None, root: Path | None = None) -> Path:
    """The pinned skill's folder in the tsfactory cache, downloaded once from its GitHub archive (or `url`) and
    refused when the archive's sha256 is not the pinned one."""
    tag, want, repo = pin()
    want = sha or want
    root = root or cli.cache_root()
    d = root / "skills" / f"forecast-error-analysis-{tag}"
    if (d / "SKILL.md").exists():
        return d
    d.parent.mkdir(parents=True, exist_ok=True)
    with open(d.parent / f"{d.name}.lock", "w") as lk:  # two tsf commands at once: the second waits, then reuses
        fcntl.flock(lk, fcntl.LOCK_EX)
        if not (d / "SKILL.md").exists():
            fetch(url or f"{repo}/archive/refs/tags/{tag}.tar.gz", want, d)
    return d


def fetch(url: str, sha: str, d: Path):
    with tempfile.TemporaryDirectory() as tmp:
        arc = Path(tmp) / "skill.tar.gz"
        try:
            with urllib.request.urlopen(url, timeout=120) as r:  # the pinned archive (a test: a file)
                arc.write_bytes(r.read())
        except OSError as e:
            raise cli.Failed(f"the error-analysis skill could not be downloaded from {url}: {e}") from None
        got = hashlib.sha256(arc.read_bytes()).hexdigest()
        if got != sha:
            raise cli.Failed(f"the error-analysis skill's archive {url} has sha256 {got}, FEA_VERSION pins {sha}: "
                             "not installed")
        with tarfile.open(arc) as tf:
            tf.extractall(Path(tmp) / "x", filter="data")
        src = next((Path(tmp) / "x").glob(f"*/{SKILL_IN_ARCHIVE}"), None)
        if src is None or not (src / "SKILL.md").exists():
            raise cli.Failed(f"the archive {url} has no {SKILL_IN_ARCHIVE}/SKILL.md")
        shutil.rmtree(d, ignore_errors=True)
        shutil.copytree(src, d, ignore=shutil.ignore_patterns("__pycache__"))


# ---- which champions


def settings_champions(t: Path):
    """settings.yaml error_analysis: None (switched off), "all", or a list of champion names."""
    ea = task_settings.load(t).get("error_analysis", {"champions": "all"})
    if ea is False or ea is None:
        return None
    ch = ea.get("champions", "all") if isinstance(ea, dict) else ea
    return "all" if ch in (None, "all") else [str(x) for x in ch]


def own_pool(results) -> Path | None:
    """A result's own pool.csv beside its valid_results.json: an iteration's observe/pipeline/output/, or a zero-run
    model's runs/<model>.pool.csv beside runs/<model>.json."""
    if not results:
        return None
    r = Path(results)
    p = r.parent / "pool.csv" if r.name == "valid_results.json" else r.with_name(r.stem + ".pool.csv")
    return p if p.exists() else None


def code_of(t: Path, r: dict) -> dict:
    """How to validate the result again (kit/validate.py's RECIPE or FORECAST), and its code in words."""
    if r.get("folder"):
        rel = Path(r["folder"]).relative_to(t)
        return {"FORECAST": f"{rel}/forecast.py", "code": f"its folder {rel}/ (forecast.py)"}
    if r.get("script"):
        return {"FORECAST": r["script"], "code": r["script"]}
    rel = Path(r["recipe"]).relative_to(t)
    return {"RECIPE": str(rel), "code": f"its recipe {rel} (run by kit/forecast.py; kit/MENU.md explains it)"}


BLENDS = {"pool.yaml": ("pool.py", "pool.pool.csv"), "dwabi_tsf.yaml": ("dwabi_tsf.py", "dwabi_tsf.pool.csv")}


def blend_pool(t: Path, r: dict):
    """(the script that writes it, its pool.csv or None) of a blend of tsf train's (recipes/pool.yaml, kit/pool.py;
    recipes/dwabi_tsf.yaml, kit/dwabi_tsf.py: the ensemble branch's start); (None, None) for any other result."""
    rec = Path(r["recipe"]) if r.get("recipe") else None
    if rec is None or rec.parent != t / "recipes" or rec.name not in BLENDS:
        return None, None
    script, name = BLENDS[rec.name]
    return script, (t / "pool" / name if (t / "pool" / name).exists() else None)


def final_row(t: Path, rows: list):
    """The final champion (champion/score.json) as a row: one of `rows`, or the bar it fell back to."""
    try:
        s = json.loads((t / "champion/score.json").read_text())
    except (OSError, ValueError):
        return None
    if mine := next((r for r in rows if r["where"] == s.get("from")), None):
        return mine
    if s.get("source") == "custom":
        return {**cli.custom_row(t), "family": "custom-baseline"}
    if s.get("source") == "simple baseline":
        return {"family": "simple-baseline", "score": s["valid_score"], "where": s["from"], "results": None,
                "script": s.get("script") or "champion/forecast.py"}
    return None


def champions(t: Path, names="all") -> list:
    """Per champion: name, where it comes from, the score to reproduce, its pool.csv (None: to validate) and code."""
    rows = [r for r in cli.families(t) + cli.free_rows(t) + [x for x in [cli.ensemble_row(t)] if x]
            if r["score"] is not None]
    fin = final_row(t, rows)
    if fin is not None and fin not in rows:
        rows.append(fin)
    out, seen = [], set()
    for r in rows:
        script, blended = blend_pool(t, r)
        pool = own_pool(r.get("results")) or blended
        key = hashlib.sha256(pool.read_bytes()).hexdigest() if pool else r["where"]
        if key in seen or (names != "all" and r["family"] not in names):
            continue
        seen.add(key)
        out.append({"name": r["family"], "where": r["where"], "score": r.get("in_sample", r["score"]),
                    "final": r is fin, "pool": pool, "blend_script": script,
                    **code_of(t, r)})
    return out


# ---- the deterministic part


def long_history(t: Path, meta: dict, out: Path):
    """data/history.csv as (id, target, timestamp, actual), the pool's columns (kit/pool.py KEYS): its series are
    (id, target)."""
    with open(t / "data/history.csv", newline="") as f, open(out, "w", newline="") as g:
        w = csv.writer(g)
        w.writerow(["id", "target", "timestamp", "actual"])
        for row in csv.DictReader(f):
            for c in meta["target_columns"]:
                w.writerow([row[meta["id_column"]], c, row[meta["timestamp_column"]], row[c]])


def rerun_blends(t: Path, env: Path):
    """kit/pool.py, then kit/dwabi_tsf.py (as tsf train runs them), today's versions: they run no model, only blend the
    saved forecasts, and now also write each blend's pool.csv."""
    for script in ("pool.py", "dwabi_tsf.py"):
        cli.sh("python", cli.RECIPE / script, cwd=t, env=cli.in_env(env))


def blend_file(t: Path, env: Path, c: dict):
    """The pool.csv of a blend from a task trained before kit/pool.py wrote it: its scripts once more, kept only if
    every file they wrote before comes out the same (the same blend); pool/ and recipes/ are then as trained, plus
    the pool.csv of each blend the task has (else all put back). The path, or why not."""
    name = c["blend_script"]
    paths = ["pool", "recipes"]

    def status():
        return subprocess.run(cli.GIT + ["-C", str(t), "status", "--porcelain", "--", *paths], capture_output=True,
                              text=True, check=True).stdout.splitlines()

    def tracked(p):
        return subprocess.run(cli.GIT + ["-C", str(t), "ls-files", "--error-unmatch", p], capture_output=True,
                              check=False).returncode == 0

    if status():
        return f"pool/ or recipes/ has uncommitted changes; kit/{name} not run again"
    rerun_blends(t, env)
    changed = [x[3:] for x in status() if "M" in x[:2]]  # deleted: an older script's file today's do not write
    subprocess.run(cli.GIT + ["-C", str(t), "checkout", "--", *paths], check=True)  # back as trained
    keep = [] if changed else [f"pool/{f}" for r, (_, f) in BLENDS.items() if tracked(f"recipes/{r}")]
    subprocess.run(cli.GIT + ["-C", str(t), "clean", "-fdq", *[x for k in keep for x in ("-e", k)], "--", *paths],
                   check=True)  # what it just wrote, but the trained blends' pool.csv (a blend it did not train: gone)
    if changed:
        return (f"kit/{name} run again makes another blend than the one trained ({', '.join(changed[:3])} differ); "
                "pool/ and recipes/ put back")
    p = blend_pool(t, {"recipe": t / "recipes" / next(k for k, v in BLENDS.items() if v[0] == name)})[1]
    return p or f"kit/{name} run again wrote no forecasts of the blend"


def validated_pool(t: Path, env: Path, c: dict) -> Path:
    """kit/validate.py once on a champion that has no pool.csv of its own and is no blend (a simple baseline, a
    custom baseline without one)."""
    print(f"errors: {c['name']} has no forecasts of its own on the validation windows; validating it once", flush=True)
    cli.sh("python", f"{cli.KIT}/validate.py", cwd=t, env={
        **cli.in_env(env), "RECIPE": c.get("RECIPE", ""), **({"FORECAST": c["FORECAST"]} if "FORECAST" in c else {}),
        "AUTOHELIX_CALL": "tsf-errors", "AUTOHELIX_PREVIOUS": "/nonexistent"})
    return t / "output/pool.csv"


def fea(t: Path, env: Path, c: dict, ctx: dict) -> dict:
    """errors/<champion>/pool.csv and fea/ (the skill's report); the champion's status: reproduced or why not."""
    d = t / "errors" / c["name"]
    d.mkdir(parents=True)
    src = c["pool"]
    if src is None and c.get("blend_script"):
        src = blend_file(t, env, c)
        if isinstance(src, str):
            return {"reproduced": False, "why": f"no forecasts to analyse: {src}"}
    shutil.copy(src or validated_pool(t, env, c), d / "pool.csv")
    meta, metric = ctx["meta"], ctx["metric"]
    if metric.lower() not in METRICS:
        return {"reproduced": False, "why": f"the skill's report cannot recompute {metric}"}
    cmd = ["python", "-I", ctx["skill"] / "scripts/fea_report.py", d / "pool.csv", "--out", d / "fea", "--series",
           "id", "target", "--history", ctx["history"], "--history-date", "timestamp", "--history-value", "actual", "--stated-score", str(c["score"]), "--stated-metric", metric.lower(), "--quiet"]
    cmd += ["--model-inputs", ",".join(meta["known_dynamic_columns"])] if meta.get("known_dynamic_columns") else []
    r = subprocess.run([str(x) for x in cmd], cwd=t, env=cli.in_env(env), capture_output=True, text=True, check=False)
    if r.returncode or not (d / "fea/report.json").exists():
        return {"reproduced": False, "why": f"the skill's report failed: {(r.stderr or r.stdout).strip()[-500:]}"}
    sc = json.loads((d / "fea/report.json").read_text())["info"].get("score_check") or {}
    if not sc.get("reproduced"):
        near = (sc.get("closest") or {}).get("value")
        return {"reproduced": False, "why": f"stated {metric} {c['score']} not reproduced from its pool.csv "
                                            f"(closest {near}; errors/{c['name']}/fea/report.md)"}
    return {"reproduced": True, "why": ""}


def windows(pool: Path) -> dict:
    """The validation windows from a pool.csv: their count, first and last date, and the calendar months they miss."""
    cuts, first, last, months = set(), None, None, set()
    with open(pool, newline="") as f:
        for row in csv.DictReader(f):
            cuts.add(row["cut"])
            ts = row["timestamp"]
            first, last = min(first or ts, ts), max(last or ts, ts)
            months.add(ts[5:7])
    names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    miss = [names[i] for i in range(12) if f"{i + 1:02d}" not in months]
    return {"n": len(cuts), "first": first[:10], "last": last[:10], "cuts": sorted(c[:10] for c in cuts),
            "missing_months": miss}


def windows_text(w: dict, meta: dict) -> tuple:
    """(the windows in one line, what they do not cover)."""
    line = f"{w['n']} windows of {meta['horizon']} steps (freq {meta['freq']}), {w['first']} .. {w['last']}"
    gap = (f"no validation window has dates in {', '.join(w['missing_months'])}, so events of those months are not "
           "seen in them" if w["missing_months"] else "every calendar month has dates in some window, but each "
                                                       "yearly event is seen in a few windows at most")
    return line, (f"the windows span {w['first']} .. {w['last']}; {gap}; the forecast itself lies after "
                  f"{meta['history_end']}.")


# ---- the agents


def agent_block(t: Path) -> dict:
    """The agent CLI and turn limit of the task's prep agent; for Claude Code its sandbox as `tsf init` writes it, for
    the task where it is now (a copied task's configs name the folder it was made in), and no scoring tool: the
    analysts run no model."""
    ag = yaml.safe_load((t / "autohelix/prep/config.yaml").read_text())["agent"]
    args = ["--settings", json.dumps(cli.sandbox_settings(t)), "--strict-mcp-config"]
    return {"agent": ag["cli"], "agent_timeout": str(ag["timeout"]),
            "extra_args": f"  extra_args: {json.dumps(args)}\n" if ag["cli"] == "claude-code" else ""}


def write_config(t: Path, config: str, tmpl: str, **values):
    d = t / "autohelix" / config
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    (d / "config.yaml").write_text(cli.render(cli.RECIPE / tmpl, **values, **agent_block(t)))
    shutil.copy(Path(check.__file__), d / "check.py")  # $AUTOHELIX_EXPERIMENT/check.py


def run_agents(t: Path, env: Path, configs: list, roles: dict, parallel: bool) -> None:
    """One AutoHelix run per config (2 iterations: the work, and one retry with the check's text; it stops once the
    check passes), landing manually and merged when it ends, as the branches are (cli.branches)."""
    a = argparse.Namespace(command="errors", iterations=2, time=None, cost=None)
    lock = threading.Lock()

    def one(config):
        run = {}
        log = t / ".tsf" / f"{config}.log"
        with open(log, "w") as lg:
            cli.autohelix_run(t, env, config, a, land_manual=True, log=lg, lock=lock, run=run, role=roles[config],
                              no_report=True)
        with lock:
            cli.merge_run(t, config, run.get("dir"))

    (t / ".tsf").mkdir(exist_ok=True)
    with ThreadPoolExecutor(len(configs) if parallel else 1) as ex:
        list(ex.map(one, configs))


# ---- ERRORS.md and hypotheses.json


def pct(v) -> str:
    return f"{float(v):.0%}"


def per(items: list, key: str, fmt=str, sep=" ") -> str:
    """'ensemble 29%, trees 31%' for (champion, zone row) pairs; the bare value when there is one."""
    vals = [(ch, fmt(z.get(key, ""))) for ch, z in items]
    return vals[0][1] if len(vals) == 1 else ", ".join(f"{ch}{sep}{v}" for ch, v in vals)


def forms_cell(fs: list, multi: bool) -> tuple:
    """(forms (kind), external data, oracle) cells for (champion, form) pairs."""
    def name(ch, f):
        return (f"{ch}: " if multi else "") + f["id"]
    lab = [f"{name(ch, f)} ({f['kind']})" for ch, f in fs]
    ext = [name(ch, f) for ch, f in fs if f.get("external_data")]
    orc = [name(ch, f) for ch, f in fs if f.get("oracle")]
    return ", ".join(lab), ", ".join(ext) or "no", ", ".join(orc) or "no"


def zone_tables(groups: list, data: dict) -> list:
    """The errors table and the hypotheses table of a list of (name, seen, [(champion, zone)]) groups."""
    err = ["| # | zone | share of error per champion | lift | windows | what is seen |", "|---|---|---|---|---|---|"]
    hyp = ["| zone | the model does not know | forms (kind) | champions | external data | oracle |",
           "|---|---|---|---|---|---|"]
    for i, (name, seen, members) in enumerate(groups, 1):
        zs = [(ch, data[ch]["zones"][z]) for ch, z in members]
        err.append(f"| {i} | {name} | {per(zs, 'share_scaled_err', pct)} | {per(zs, 'lift')} | "
                   f"{per(zs, 'n_windows')} | {seen} |")
        fs = [(ch, f) for ch, z in members for f in data[ch]["forms"] if f["zone"] == z]
        chs = sorted({ch for ch, _ in members})
        cells = forms_cell(fs, len(chs) > 1)
        idea = per(zs, "idea", sep=": ")
        hyp.append(f"| {name} | {idea} | {cells[0]} | {', '.join(chs)} | {cells[1]} | {cells[2]} |")
    return err, hyp


def groups_of(summary: dict, data: dict) -> tuple:
    """(common groups, own groups per champion) as (name, seen, [(champion, zone)]), ordered by the largest share."""
    def share(members):
        return max(float(data[ch]["zones"][z]["share_scaled_err"]) for ch, z in members)
    common = [(c["name"], c.get("seen", ""), [(z["champion"], z["zone"]) for z in c["zones"]])
              for c in summary.get("common", [])]
    own = {ch: [(z["zone"], z.get("seen", ""), [(ch, z["zone"])]) for z in summary.get("own", {}).get(ch, [])]
           for ch in data}
    return sorted(common, key=lambda g: -share(g[2])), {ch: sorted(g, key=lambda x: -share(x[2]))
                                                        for ch, g in own.items()}


def fallback_summary(data: dict) -> dict:
    """Every zone under its own champion: what ERRORS.md shows when the summary was not accepted."""
    return {"common": [], "own": {ch: [{"zone": z, "seen": d["zones"][z].get("direction", "")} for z in d["zones"]]
                                   for ch, d in data.items()}}


def hypotheses(summary: dict, data: dict) -> list:
    """Every form of every accepted champion, with the champions its zone's error belongs to."""
    common = {(z["champion"], z["zone"]): c for c in summary.get("common", []) for z in c["zones"]}
    out = []
    for ch, d in data.items():
        for f in d["forms"]:
            c = common.get((ch, f["zone"]))
            chs = sorted({z["champion"] for z in c["zones"]}) if c else [ch]
            out.append({"champion": ch, **f, "champions": chs, "common_error": c["name"] if c else None})
    return out


def header(task_name: str, chs: list, data: dict, ctx: dict) -> list:
    rep = sum(c["status"]["reproduced"] for c in chs)
    nz = sum(len(d["zones"]) for d in data.values())
    common = sum(len(g[2]) for g in ctx["groups"][0])
    nf = sum(len(d["forms"]) for d in data.values())
    nn = sum(1 for d in data.values() for f in d["forms"] if f["id"] in check.NULLS)
    nco = sum(1 for d in data.values() for f in d["forms"] if f.get("not_checked_on"))
    return [f"# Error analysis: {task_name}", "",
            f"Champions analysed: {len(data)} of {len(chs)}, " + (
                "every stated score reproduced." if rep == len(chs) else f"stated score reproduced for {rep} of "
                                                                          f"{len(chs)}."),
            f"Zones: {nz} (common {common}, own {nz - common}). Forms: {nf - nn} + {nn} null.",
            f"Validation: {ctx['windows']}.",
            f"Not checked on: {ctx['not_covered']} " + (
                f"{nco} of {nf} forms name dates outside the windows (by form at the end)." if nco else
                "No form names dates outside them."),
            "Hypotheses for phase 2: errors/hypotheses.json. Each champion's full analysis: errors/<champion>/.", ""]


def summary_table(chs: list, data: dict, ctx: dict) -> list:
    own = {ch: sum(len(g[2]) for g in gs) for ch, gs in ctx["groups"][1].items()}
    md = [f"| champion | {ctx['metric']} | score reproduced | common zones | own zones | forms | analysis |",
          "|---|---|---|---|---|---|---|"]
    for c in chs:
        d = data.get(c["name"])
        nf = [f["id"] in check.NULLS for f in d["forms"]] if d else []
        md.append(f"| {label(c)} | {c['score']} | {'yes' if c['status']['reproduced'] else 'no'} | "
                  + (f"{len(d['zones']) - own.get(c['name'], 0)} | {own.get(c['name'], 0)} | "
                     f"{nf.count(False)} + {nf.count(True)} null" if d else " |  | ") + f" | {c['analysis']} |")
    return md + [""]


def label(c: dict) -> str:
    return c["name"] + (" (final champion)" if c["final"] else "")


def champion_section(t: Path, c: dict, data: dict, ctx: dict) -> list:
    md = [f"## {label(c)}", f"From the {c['where']}; {ctx['metric']} {c['score']}."]
    rep = t / "errors" / c["name"] / "fea/report.md"
    lines = rep.read_text().splitlines() if rep.exists() else []
    md += [x.replace("**", "").lstrip("- ") for p in REPORT_LINES for x in lines[:200] if x.startswith(p)][:3]
    if c["name"] not in data:
        return md + ["", f"Analysis {c['analysis']}: {c['why']}", ""]
    nuances = [f"- {g['name']}: {z['nuance']}" for g in ctx["summary"].get("common", []) for z in g["zones"]
               if z["champion"] == c["name"] and z.get("nuance")]
    own = ctx["groups"][1].get(c["name"], [])
    err, hyp = zone_tables(own, data)
    return md + ["", "### Nuances of common errors", *(nuances or ["(none)"]), "", "### Own errors",
                 *(err if own else ["(none)"]), "", "### Own hypotheses", *(hyp if own else ["(none)"]), ""]


def null_row(data: dict) -> list:
    """The null forms of every champion in one row (they show the noise level, never pass)."""
    fs = [(ch, f) for ch in data for f in data[ch]["forms"] if f["id"] in check.NULLS]
    chs = list(dict.fromkeys(ch for ch, _ in fs))
    return [f"| null | noise; shuffled dates | {forms_cell(fs, len(chs) > 1)[0]} | {', '.join(chs)} | no | no |"
            ] if fs else []


def render(t: Path, chs: list, data: dict, ctx: dict) -> str:
    meta = ctx["meta"]
    md = header(meta.get("task_name", t.name), chs, data, ctx) + summary_table(chs, data, ctx)
    if ctx.get("summary_problem"):
        md += [(f"The summary of the champions' errors was not accepted ({ctx['summary_problem']}): every zone is "
                "listed under its own champion."), ""]
    if data:
        err, hyp = zone_tables(ctx["groups"][0], data)
        md += ["## Common errors (all champions)", "", *err, "", "### Hypotheses for common errors", *hyp,
               *null_row(data), ""]
    for c in chs:
        md += champion_section(t, c, data, ctx)
    nco = [f"- {ch} {f['id']}: {f['not_checked_on']}" for ch, d in data.items() for f in d["forms"]
           if f.get("not_checked_on")]
    md += ["## Not checked on (by form)", *nco, ""] if nco else []
    return "\n".join(md).rstrip() + "\n"


# ---- the step


def analyse(t: Path, env: Path, chs: list, ctx: dict, parallel: bool) -> dict:
    """The analysts of the reproduced champions; their accepted files (zones by name, forms) per champion."""
    todo = [c for c in chs if c["status"]["reproduced"]]
    for c in chs:
        c["analysis"], c["why"] = ("skipped", c["status"]["why"]) if c not in todo else ("not accepted", "")
    for c in todo:
        write_config(t, f"{ANALYST}-{c['name']}", "config.error-analyst.yaml.tmpl", champion=label(c),
                     where=c["where"], metric=ctx["metric"], score=str(c["score"]), name=c["name"], code=c["code"],
                     history_end=ctx["meta"]["history_end"], windows=ctx["windows"], not_covered=ctx["not_covered"])
    cli.commit(t, "Error analysis: champions' forecasts, the skill's reports, the analysts' configs", "errors",
               "autohelix", SKILL_IN_TASK)
    run_agents(t, env, [f"{ANALYST}-{c['name']}" for c in todo], dict.fromkeys(
        (f"{ANALYST}-{c['name']}" for c in todo), ANALYST), parallel)
    data = {}
    for c in todo:
        d = t / "errors" / c["name"]
        if bad := check.analysis(d):
            c["why"] = "; ".join(bad[:5]) + (f" (and {len(bad) - 5} more)" if len(bad) > 5 else "")
            continue
        c["analysis"] = "accepted"
        data[c["name"]] = {"zones": {z["zone"].strip(): z for z in check.zones(d)}, "forms": check.forms(d)}
    return data


def summarise(t: Path, env: Path, data: dict) -> tuple:
    """(summary, the reason it was not accepted or ''): the summary agent's errors/summary.json, checked."""
    names = sorted(data)
    write_config(t, SUMMARY, "config.error-summary.yaml.tmpl", champions=", ".join(names), names=" ".join(names))
    cli.commit(t, "Error analysis: the summary agent's config", "autohelix")
    run_agents(t, env, [SUMMARY], {SUMMARY: SUMMARY}, False)
    if bad := check.summary(t / "errors", names):
        return fallback_summary(data), "; ".join(bad[:5])
    return json.loads((t / "errors/summary.json").read_text()), ""


def add_result_line(t: Path):
    res = t / "RESULT.md"
    if not res.exists():
        return
    lines = [x for x in res.read_text().splitlines() if not x.startswith(RESULT_LINE)]
    res.write_text("\n".join(lines).rstrip("\n") + "\n\n" + f"{RESULT_LINE} (where each champion errs and what "
                   "it may lack; hypotheses: errors/hypotheses.json).\n")


def context(t: Path, chs: list) -> dict:
    meta = json.loads((t / "data/task.json").read_text())
    pools = [p for c in chs if (p := t / "errors" / c["name"] / "pool.csv").exists()]
    if not pools:
        raise cli.Failed(f"{t}: no champion has forecasts to analyse (see above)")
    w = windows(pools[0])
    line, gap = windows_text(w, meta)
    return {"meta": meta, "metric": meta.get("metric") or "MASE", "windows": line, "not_covered": gap}


def run(t: Path, env: Path, parallel: bool = True) -> bool:
    """The step on task t; False when settings.yaml switches it off or there is nothing to analyse."""
    names = settings_champions(t)
    if names is None:
        print("errors: switched off (settings.yaml error_analysis: false)", flush=True)
        return False
    chs = champions(t, names)
    if not chs:
        print(f"errors: no champion to analyse (settings.yaml error_analysis: {names})", flush=True)
        return False
    print(f"errors: {len(chs)} champion(s): {', '.join(c['name'] for c in chs)}", flush=True)
    cli.migrate_agents(t)  # a task made before settings.yaml agents
    skill = skill_dir()
    shutil.rmtree(t / "errors", ignore_errors=True)  # the previous analysis is in git
    shutil.rmtree(t / SKILL_IN_TASK, ignore_errors=True)
    shutil.copytree(skill, t / SKILL_IN_TASK, ignore=shutil.ignore_patterns("__pycache__"))
    meta = json.loads((t / "data/task.json").read_text())
    with tempfile.TemporaryDirectory() as tmp:
        hist = Path(tmp) / "history_long.csv"
        long_history(t, meta, hist)
        ctx0 = {"meta": meta, "metric": meta.get("metric") or "MASE", "skill": t / SKILL_IN_TASK, "history": hist}
        for c in chs:
            c["status"] = fea(t, env, c, ctx0)
            print(f"errors: {c['name']}: " + ("score reproduced" if c["status"]["reproduced"] else c["status"]["why"]),
                  flush=True)
    ctx = context(t, chs)
    data = analyse(t, env, chs, ctx, parallel)
    summary, problem = summarise(t, env, data) if data else ({"common": [], "own": {}}, "")
    ctx.update(summary=summary, summary_problem=problem, groups=groups_of(summary, data))
    (t / "errors/hypotheses.json").write_text(json.dumps(hypotheses(summary, data), indent=1) + "\n")
    (t / "errors/ERRORS.md").write_text(render(t, chs, data, ctx))
    if bad := check.summary(t / "errors", sorted(data)) if data and not problem else []:
        raise cli.Failed(f"errors/hypotheses.json misses forms: {bad[:3]}")  # code built it: a bug, not the agent's
    add_result_line(t)
    cli.commit(t, f"Error analysis: errors/ERRORS.md ({sum(c['analysis'] == 'accepted' for c in chs)} of {len(chs)} "
               "champions accepted)", "errors", "RESULT.md", *(["pool"] if (t / "pool").exists() else []))  # a blend's pool.csv
    print(f"errors: {t / 'errors/ERRORS.md'}", flush=True)
    return True
