"""The pool: nothing tried is thrown away. Every forecast scored on the validation windows (each zero-run model of
every family, each branch attempt, accepted or rejected) is a member; a greedy ensemble (Caruana et al. 2004) picks
from them: start empty, add with replacement the member that most lowers the score of the ensemble's mean, repeat;
the weights are the pick counts. A rejected attempt, worse alone, enters when it errs differently from the others.
Usage (from the task folder, after the branches): python kit/pool.py
Members: zero/<family>/runs/<model>.pool.csv (recipe zero/<family>/recipes/<model>.yaml) and every iteration's
.autohelix/runs/<run>/iterations/NNN/observe/pipeline/output/pool.csv (recipe: `git show <tree>:recipes/<family>.yaml`,
the candidate's tree, else its commit, else the run's base; the free-par branch's attempts: its folder free_par/ at
that tree, a script member; so are custom-baseline-branch's, and the custom baseline itself,
zero/custom_baseline/runs/custom_baseline.pool.csv, its folder custom_baseline/ as committed). validate.py writes pool.csv. A member whose rows or
actuals differ from the most common set (other windows, other data) is dropped, so is a forecast equal to an earlier
member's. Scored with the task metric (metrics.series_error) exactly as validate.py does: per window the mean over
series and targets (series where the metric is undefined left out), then the mean over windows (weighted when
validate.py weighted them: its pool.csv then has a window_weight column).
PICKS = 10: weights in tenths. The validation windows are few (13 by default, 2-5 in older tasks), and finer weights
would fit them, not the future; AutoGluon's 100 picks assume many more scored points. MAX_MEMBERS = 5 distinct members: the blend refits each
member at every forecast, so its cost stays within five recipes.
Honest score: leave one window out (pick on the other windows, score the one left out, average over windows), the
number to compare with the branches. The in-sample score (picked and scored on all windows) is optimistic. With one
window there is no honest score and the blend is no champion candidate.
Writes recipes/pool.yaml (blend: [{recipe: ../pool/members/<name>.yaml, weight}] or, for a free-par attempt,
{script: ../pool/members/<name>/forecast.py, weight}; forecast.py runs it), pool/members/, pool/pool.json,
pool/POOL.md and pool/pool.pool.csv: the blend's forecasts on the validation windows, the rows its in-sample score is
scored on, in validate.py's pool.csv format (what a champion's error analysis reads, as any other's pool.csv)."""
import hashlib
import io
import json
import shutil
import subprocess
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from metrics import MOVE_MIN, QUANTILE_METRICS, mase_move, series_error

PICKS, MAX_MEMBERS = 10, 5
KEYS = ["window", "id", "timestamp", "target"]
SCRIPT_RUNS = {"free-par": "free_par",  # free branches whose attempts are a folder with its own forecast.py
               "custom-baseline-branch": "custom_baseline_branch"}
CUSTOM = "custom_baseline"  # the custom baseline (tsf custom-baseline): a folder, scored in zero/custom_baseline/


def git(root: Path, *args, **kw):
    return subprocess.run(["git", "-C", str(root), *args], capture_output=True, check=False, **kw)


def candidates(root: Path) -> list:
    """(name, source, pool.csv, accepted) of every scored forecast: zero runs first, then branch attempts. The source is
    a recipe's text, or (folder, git ref) for a free-par attempt (its folder at that tree)."""
    out = []
    for res in sorted(root.glob("zero/*/results.json")):
        fam = res.parent.name
        if fam == CUSTOM:  # one forecast, from the folder as committed
            p = res.parent / "runs" / f"{CUSTOM}.pool.csv"
            if p.exists() and git(root, "cat-file", "-e", f"HEAD:{CUSTOM}/forecast.py").returncode == 0:
                out.append((f"zero-{CUSTOM}", (CUSTOM, "HEAD"), p, True))
            continue
        for p in sorted((res.parent / "runs").glob("*.pool.csv")):
            model = p.name[:-len(".pool.csv")]
            rp = res.parent / "recipes" / f"{model}.yaml"
            if rp.exists():
                out.append((f"zero-{fam}-{model}", rp.read_text(), p, True))
    runs = [(json.loads(rj.read_text()), rj.parent) for rj in root.glob(".autohelix/runs/*/run.json")]
    for run, d in sorted(runs, key=lambda x: (x[0].get("created_at", 0), x[1].name)):
        if run.get("name") == "ensemble":  # the ensemble branch's attempts blend these members: no members themselves
            continue
        h = d / "history.jsonl"
        last = {}
        for line in (h.read_text().splitlines() if h.exists() else []):
            if line.strip():
                r = json.loads(line)
                last[r["iteration"]] = r  # a retried iteration keeps its last record
        for it, r in sorted(last.items()):
            p = d / "iterations" / f"{it:03d}" / "observe/pipeline/output/pool.csv"
            ref = r.get("tree") or r.get("commit") or r.get("base") or run.get("base_commit")
            if not p.exists() or not ref:
                continue
            name = f"{run['name']}-{d.name[-4:]}-i{it}"
            if folder := SCRIPT_RUNS.get(run["name"]):
                if git(root, "cat-file", "-e", f"{ref}:{folder}/forecast.py").returncode == 0:
                    out.append((name, (folder, ref), p, bool(r.get("accepted"))))
                continue
            g = git(root, "show", f"{ref}:recipes/{run['name']}.yaml", text=True)
            if g.returncode == 0:
                out.append((name, g.stdout, p, bool(r.get("accepted"))))
    return out


class Pool:
    """The members' forecasts aligned on the common rows, and the task metric on any weighted mean of them."""

    def __init__(self, root: Path, cands: list):
        meta = json.loads((root / "data/task.json").read_text())
        self.metric, self.s = meta.get("metric") or "MASE", max(1, meta["seasonality"])
        qs = [str(q) for q in meta.get("quantile_levels") or []] if self.metric in QUANTILE_METRICS else []
        cols = ["forecast"] + [f"forecast|{q}" for q in qs]
        frames = {}
        for name, _, p, _ in cands:
            f = pd.read_csv(p, dtype={"id": str})
            if all(c in f for c in cols):
                frames[name] = f.sort_values(KEYS + ["step"]).reset_index(drop=True)
        keyset = {n: hashlib.sha1(f[KEYS].to_csv(index=False).encode()).hexdigest() for n, f in frames.items()}
        common = pd.Series(list(keyset.values())).mode()
        ref = next((f for n, f in frames.items() if keyset[n] == common.iloc[0]), None) if len(common) else None
        self.names, seen, P = [], set(), []
        for name, f in frames.items():
            if ref is None or keyset[name] != common.iloc[0] or not np.allclose(f.actual, ref.actual, equal_nan=True):
                continue  # incomplete, other windows or other data
            fp = hashlib.sha1(np.round(f[cols].to_numpy(float), 6).tobytes()).hexdigest()
            if fp in seen or not np.isfinite(f[cols].to_numpy(float)).all():
                continue  # the same forecast as an earlier member (or a broken one)
            seen.add(fp)
            self.names.append(name)
            P.append(f[cols].to_numpy(float))
        self.P = np.stack(P) if P else np.zeros((0, 0, len(cols)))  # members x rows x (point, quantiles)
        self.qs, self.cols, self.rows = [float(q) for q in qs], cols, ref
        self.windows, self.units, self.wweights = [], [], None
        if ref is None:
            return
        hist = pd.read_csv(root / "data/history.csv", parse_dates=[meta["timestamp_column"]])
        idc, tsc = meta["id_column"], meta["timestamp_column"]
        hist[idc] = hist[idc].astype(str)
        hg = dict(tuple(hist.groupby(idc, sort=False)))  # file order kept, as validate.py's past
        self.windows = sorted(ref.window.unique(), key=lambda w: -int(w[1:]))  # oldest first (w5 ... w1)
        if "window_weight" in ref:  # validate.py's window weights (settings.yaml validation.checks.weights)
            ww = ref.groupby("window").window_weight.first()
            self.wweights = np.array([float(ww[w]) for w in self.windows])
        for (w, i, t), g in ref.groupby(["window", "id", "target"], sort=False):
            y = hg[i]
            y = y[y[tsc] <= pd.Timestamp(g.cut.iloc[0])][t].to_numpy(float)
            self.units.append((self.windows.index(w), g.index.to_numpy(), g.actual.to_numpy(float), y))
        keep = []  # near-duplicates (a re-run of the same attempt: moved under MOVE_MIN in MASE units, the step gate's
        for j in range(len(self.names)):  # measure) are one member; digits alone depend on the data's units
            if all(np.mean([mase_move(self.P[j][idx, 0], self.P[k][idx, 0], y, self.s) for _, idx, _, y in self.units])
                   >= MOVE_MIN for k in keep):
                keep.append(j)
        self.names, self.P = [self.names[j] for j in keep], self.P[keep]

    def scores(self, w: np.ndarray, only=None, f=None) -> np.ndarray:
        """Per window, the metric of the weighted mean of the members (weights w; or of the forecast f, rows x
        columns, e.g. kit/dwabi_tsf.py's median); nan for windows not in `only`."""
        f = np.tensordot(w / w.sum(), self.P, axes=1) if f is None else f  # rows x (point, quantiles)
        errs = [[] for _ in self.windows]
        for k, idx, a, y in self.units:
            if only is not None and k not in only:
                continue
            qf = {q: f[idx, j + 1] for j, q in enumerate(self.qs)} if self.qs else None
            e = series_error(self.metric, a, f[idx, 0], y, self.s, qf)
            if np.isfinite(e):
                errs[k].append(e)
        return np.array([np.mean(e) if e else np.nan for e in errs])

    def write(self, path: Path, f: np.ndarray):
        """The forecast f (rows x (point, quantiles)) on the members' common rows, as validate.py's pool.csv; a member's
        forecast columns that were not blended (quantiles, when the metric scores the point only) are left out."""
        rest = [c for c in self.rows if c.startswith("forecast") and c not in self.cols]
        self.rows.drop(columns=rest).assign(**{c: f[:, j] for j, c in enumerate(self.cols)}).to_csv(path, index=False)

    def mean(self, per_window, only=None) -> float:
        """The mean over windows (with `only`: over those, nan ones left out), weighted as validate.py weighted them."""
        v = np.asarray(per_window, float)
        if self.wweights is None and only is None:
            return float(np.mean(v))  # as before window weights: a nan window makes the mean nan
        k = [j for j in range(len(v)) if (only is None or j in only) and np.isfinite(v[j])]
        if self.wweights is None:
            return float(np.nanmean(v[k])) if k else float("nan")
        return float(np.average(v[k], weights=self.wweights[k])) if k else float("nan")

    def caruana(self, only) -> np.ndarray:
        """Pick counts after PICKS greedy picks, chosen on the windows `only`."""
        n = np.zeros(len(self.names))
        for _ in range(PICKS):
            allowed = np.flatnonzero(n) if np.count_nonzero(n) >= MAX_MEMBERS else range(len(n))
            best = min(allowed, key=lambda j: self.mean(self.scores(n + np.eye(len(n))[j], only), only))  # ties: earlier
            n[best] += 1
        return n


def main(root=Path(".")):
    cands = candidates(root)
    pool = Pool(root, cands)
    out = root / "pool"
    shutil.rmtree(out, ignore_errors=True)
    (out / "members").mkdir(parents=True)
    (root / "recipes/pool.yaml").unlink(missing_ok=True)
    md = ["# Pool: every attempt, blended", ""]
    if len(pool.names) < 2:
        md.append(f"{len(cands)} scored forecast(s) found, {len(pool.names)} complete and distinct: nothing to blend.")
        (out / "POOL.md").write_text("\n".join(md) + "\n")
        print(md[-1])
        return
    allw = set(range(len(pool.windows)))
    single = {n: pool.mean(pool.scores(np.eye(len(pool.names))[j])) for j, n in enumerate(pool.names)}
    n = pool.caruana(allw)
    in_sample = pool.mean(pool.scores(n))
    honest = None
    if len(allw) > 1:  # leave one window out: pick on the others, score the one left out
        honest = pool.mean([pool.scores(pool.caruana(allw - {k}), {k})[k] for k in sorted(allw)])
    rec = {n_: text for n_, text, _, _ in cands}
    accepted = {n_ for n_, _, _, a in cands if a and not n_.startswith("zero-")}
    members, blend = [], []
    for j in np.flatnonzero(n):
        name, src = pool.names[j], rec[pool.names[j]]
        w = round(float(n[j]) / PICKS, 4)
        if isinstance(src, str):
            (out / "members" / f"{name}.yaml").write_text(src)
            blend.append({"recipe": f"../pool/members/{name}.yaml", "weight": w})
        else:  # a free-par attempt: its folder at that tree, runnable on its own (its forecast.py finds kit/)
            folder, ref = src
            (out / "members" / name).mkdir()
            with tarfile.open(fileobj=io.BytesIO(git(root, "archive", f"{ref}:{folder}").stdout)) as tar:
                tar.extractall(out / "members" / name, filter="data")
            blend.append({"script": f"../pool/members/{name}/forecast.py", "weight": w})
        members.append({"name": name, "weight": w, "score": round(single[name], 6)})
    (root / "recipes").mkdir(exist_ok=True)
    (root / "recipes/pool.yaml").write_text(
        "# The pool's blend (kit/pool.py, pool/POOL.md): the weighted mean of its members' forecasts.\n"
        + yaml.safe_dump({"blend": blend}, sort_keys=False))
    pool.write(out / "pool.pool.csv", np.tensordot(n / n.sum(), pool.P, axes=1))  # as scores(n): the in-sample rows
    best = min(single, key=single.get)
    acc = {k: v for k, v in single.items() if k in accepted}
    best_acc = min(acc, key=acc.get) if acc else None
    res = {"metric": pool.metric, "windows": len(allw), "candidates": len(cands), "members_distinct": len(pool.names),
           "picks": PICKS, "max_members": MAX_MEMBERS, "honest_score": None if honest is None else round(honest, 6),
           "in_sample_score": round(in_sample, 6), "members": members,
           "best_single": {"name": best, "score": round(single[best], 6)},
           "best_branch_step": {"name": best_acc, "score": round(acc[best_acc], 6)} if best_acc else None}
    (out / "pool.json").write_text(json.dumps(res, indent=2) + "\n")
    md += [(f"{len(cands)} scored forecasts, {len(pool.names)} complete and distinct, on {len(allw)} validation "
            f"window(s); {pool.metric}, lower is better. Greedy ensemble: {PICKS} picks with replacement, at most "
            f"{MAX_MEMBERS} distinct members; weight = picks / {PICKS}."), "",
           (f"Honest score (leave one window out: picked on the other windows, scored on the one left out): {honest:.6f}."
            if honest is not None else "One validation window: no honest score; the blend is not a champion candidate."),
           f"In-sample score (picked and scored on all windows; optimistic): {in_sample:.6f}.",
           f"Best single member: {best} {single[best]:.6f}."
           + (f" Best accepted branch step: {best_acc} {acc[best_acc]:.6f}." if best_acc else ""), "",
           f"| member | weight | {pool.metric} alone |", "|---|---|---|"]
    md += [f"| {m['name']} | {m['weight']} | {m['score']} |" for m in members]
    md += ["", "Recipe: recipes/pool.yaml (members in pool/members/)."]
    (out / "POOL.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
