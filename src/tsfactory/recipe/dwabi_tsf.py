"""D-wabi-TSF: the factory's version of D-wabi, the weighted median of the task's pretrained (foundation) models, a
second blend beside kit/pool.py's. Not D-wabi itself: D-wabi's rule, our roster (ROSTER below).
A port of D-wabi's point rule (Abishek Sriramulu, github.com/AbishekSriramulu/dwabi, MIT; v0.1.2,
src/dwabi/point_policy.py: _median_patterns, PointHistory._ordinal, center; its fev-bench entry, docs/FEV.md).
Usage (from the task folder, after kit/pool.py): python kit/dwabi_tsf.py
Members: the models of ROSTER that this task's zero run scored on the validation windows
(zero/<family>/runs/<model>.pool.csv), complete and distinct as in the pool. Fewer than 2: nothing written.
The rule, as D-wabi's code: each member gets an integer share 0..3n of 3n shares (n members; equal = 3 each); the
point is the first member value in sorted order whose cumulative shares reach half (metrics.wmedian). Of all share
allocations only those giving different medians are kept, nearest-to-equal first. Fit on the windows' absolute
errors (D-wabi: WAPE with the caller's case weights; here the weights make it the task metric when that is MASE, MAE
or WAPE, else WAPE's): fewer than 3 windows: equal shares (thin evidence); exactly 3: the allocation with the lowest
mean loss; more: the lowest worst leave-one-window-out mean excess loss over equal shares. Ties: nearest to equal.
Not ported: D-wabi's WAPE point adjustment from member deciles (wape.py), its cross-task peer menu, and its quantile
rule (the 3 best by quantile loss, plain median); here quantile columns take the same weighted median.
Honest score: leave one window out as kit/pool.py (fit on the other windows, score the one left out, average).
Window weights (settings.yaml validation.checks.weights: decay) weight the scores' means over windows, as kit/pool.py;
the allocation is still chosen by D-wabi's rule above, which weighs windows equally.
Writes recipes/dwabi_tsf.yaml (blend: [{recipe: ../zero/<family>/recipes/<model>.yaml, weight: shares}], combine: median),
pool/dwabi_tsf.json and pool/dwabi_tsf.pool.csv: the median's forecasts on the validation windows, the rows its
in-sample score is scored on, in validate.py's pool.csv format (as kit/pool.py's pool/pool.pool.csv)."""
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import yaml
from metrics import series_error, wmedian
from pool import Pool, candidates

# D-wabi's seven (t0-gamma, ci-proto, Timestral-209M, TiRex-2, TimesFM-3, Chronos-2, Toto-2.0-1B) with every member's
# weights free for commercial use: Simons for Timestral, TimesFM-2.5 for TimesFM-3 (both non-commercial), Chronos-3 for
# Chronos-2. Chosen on 4 fev-bench tasks (gfc14, epf_de, rohlik_orders, favorita; 18.12.2026): test MASE 10.8% below
# D-wabi's roster as a geometric mean, lower on each task. Change it only on a new measurement.
ROSTER = ["T0", "ci-proto", "Simons", "TiRex-2", "TimesFM-2.5", "Chronos-3", "Toto-2"]
LINEAR = ("MASE", "MAE", "WAPE")  # metrics that are a weighted sum of absolute errors per window


def patterns(n: int):
    """D-wabi's _median_patterns: (allocations, majority profiles) of every integer allocation of 3n shares over n
    members that gives a different weighted median, nearest-to-equal first. profile[mask] = 1 when the members in mask
    hold at least half the shares."""
    shares, space = 3 * n, range(4 * n - 1)
    cuts = np.array(list(combinations(space, n - 1)), dtype=np.int16).reshape(-1, n - 1)
    borders = np.column_stack((np.full(len(cuts), -1), cuts, np.full(len(cuts), len(space))))
    alloc = np.diff(borders, axis=1).astype(np.int16) - 1
    alloc = alloc[np.argsort(np.abs(alloc - 3).sum(axis=1), kind="stable")]
    subsets = ((np.arange(1 << n)[:, None] >> np.arange(n)) & 1).astype(np.int16)
    major = (alloc @ subsets.T) >= (shares + 1) // 2
    _, first = np.unique(np.packbits(major, axis=1), axis=0, return_index=True)
    keep = np.sort(first)
    return alloc[keep], major[keep].astype(float)


def costs(X: np.ndarray, a: np.ndarray, mass: np.ndarray):
    """D-wabi's observe(): the loss of any allocation on these rows is profile @ cost + constant (rows x members X)."""
    o = np.argsort(X, axis=1, kind="stable")
    ae = np.abs(a[:, None] - np.take_along_axis(X, o, axis=1))
    prefix = (1 << o).cumsum(axis=1)[:, :-1]
    change = mass[:, None] * (ae[:, :-1] - ae[:, 1:])
    return np.bincount(prefix.ravel(), weights=change.ravel(), minlength=1 << X.shape[1]), float(mass @ ae[:, -1])


def fit(alloc, prof, cost, const, only) -> np.ndarray:
    """D-wabi's _ordinal on the windows `only`: the allocation (integer shares per member)."""
    k = sorted(only)
    pick = 0
    if len(k) > 3:
        c = cost[k].T  # 2^n x windows
        excess = prof @ c - prof[0] @ c
        risk = (excess.sum(axis=1) - excess.min(axis=1)) / (len(k) - 1)
    elif len(k) == 3:
        risk = prof @ cost[k].mean(axis=0) + const[k].mean()
    if len(k) >= 3:
        tol = 16.0 * np.finfo(float).eps * max(1.0, np.abs(risk).max())
        pick = int(np.flatnonzero(risk <= risk.min() + tol)[0])
    return alloc[pick].astype(float)


def main(root=Path(".")):
    out = root / "pool"
    out.mkdir(exist_ok=True)
    (root / "recipes/dwabi_tsf.yaml").unlink(missing_ok=True)
    found, cands = {}, []  # name -> (family, model); the members in ROSTER order
    for c in candidates(root):
        model = c[2].name[:-len(".pool.csv")]
        if c[0].startswith("zero-") and model in ROSTER:
            found[c[0]] = (c[2].parent.parent.name, model)
            cands.append(c)
    cands.sort(key=lambda c: ROSTER.index(found[c[0]][1]))
    pool = Pool(root, cands)
    res = {"rule": "D-wabi-TSF: D-wabi's weighted median, our roster", "metric": pool.metric, "windows": len(pool.windows),
           "roster_found": [found[n][1] for n in pool.names], "honest_score": None}
    if len(pool.names) < 2:
        res["note"] = f"{len(pool.names)} member(s) of the roster scored here: no blend"
        (out / "dwabi_tsf.json").write_text(json.dumps(res, indent=2) + "\n")
        print(f"dwabi: {res['note']}")
        return
    allw = set(range(len(pool.windows)))
    n = len(pool.names)
    cost, const = np.zeros((len(allw), 1 << n)), np.zeros(len(allw))
    for k in allw:
        units = [u for u in pool.units if u[0] == k]
        mass = []
        for _, idx, a, y in units:  # a row without an actual weighs 0, as series_error leaves it out of the metric
            known = np.isfinite(a)
            m = series_error(pool.metric if pool.metric in LINEAR else "WAPE", a, a + 1, y, pool.s) / max(1, sum(known))
            mass.append(np.where(known, m if np.isfinite(m) else 0.0, 0.0))
        mass = np.concatenate(mass) / max(1, sum(1 for x in mass if x.any()))  # the mean over series, as the metric
        idx = np.concatenate([u[1] for u in units])
        a = np.concatenate([u[2] for u in units])
        cost[k], const[k] = costs(pool.P[:, idx, 0].T, np.where(np.isfinite(a), a, 0.0), mass)
    alloc, prof = patterns(n)

    def score(w, k=None):
        s = pool.scores(None, None if k is None else {k}, f=wmedian(pool.P, w))
        return pool.mean(s) if k is None else float(s[k])

    w = fit(alloc, prof, cost, const, allw)
    honest = pool.mean([score(fit(alloc, prof, cost, const, allw - {k}), k) for k in sorted(allw)]) \
        if len(allw) > 1 else None
    blend = [{"recipe": f"../zero/{found[nm][0]}/recipes/{found[nm][1]}.yaml", "weight": int(w[j])}
             for j, nm in enumerate(pool.names) if w[j] > 0]
    (root / "recipes/dwabi_tsf.yaml").write_text(
        "# D-wabi-TSF's blend (kit/dwabi_tsf.py, pool/dwabi_tsf.json): the weighted median of the pretrained models.\n"
        + yaml.safe_dump({"blend": blend, "combine": "median"}, sort_keys=False))
    pool.write(out / "dwabi_tsf.pool.csv", wmedian(pool.P, w))  # as score(w): the in-sample rows
    res.update(honest_score=None if honest is None else round(honest, 6), in_sample_score=round(score(w), 6),
               equal_shares_score=round(score(np.ones(n)), 6),
               members=[{"name": nm, "weight": int(w[j]),
                         "score": round(pool.mean(pool.scores(np.eye(n)[j])), 6)}
                        for j, nm in enumerate(pool.names)])
    (out / "dwabi_tsf.json").write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
