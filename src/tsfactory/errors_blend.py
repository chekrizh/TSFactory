"""A blend's forecasts on the validation windows from its members' own (pool.csv files), by the blend's own rule:
the weighted mean, or the weighted median (`combine: median`), with other weights or combine per step range
(`by_horizon`), as kit/forecast.py's blend() combines them at forecast time. Used by `tsf errors` for a blend champion
without forecasts of its own (the pool's or D-wabi-TSF's blend, the ensemble branch's start): validating it again would
refit every member (hours for neural members on a CPU). The stated-score check of the skill's report then verifies it.

  python errors_blend.py SPEC.json OUT.csv   SPEC: {"members": [[pool.csv, weight], ...], "combine", "by_horizon"}

Standalone (numpy, pandas): run with the task's environment."""
import json
import sys

import numpy as np
import pandas as pd

KEYS = ["window", "id", "timestamp", "target", "step"]


def wmedian(P, w):
    """kit/metrics.wmedian: per cell, the first value in sorted order whose cumulative weight reaches half the total.
    ponytail: a copy, so tasks whose kit predates it work too; keep it equal to metrics.wmedian."""
    w = np.asarray(w, float)
    o = np.argsort(P, axis=0, kind="stable")
    stop = np.argmax(np.cumsum(w[o], axis=0) >= w.sum() / 2, axis=0)
    return np.take_along_axis(P, np.take_along_axis(o, stop[None], 0), 0)[0]


def mix(P, w, how):
    w = np.asarray(w, float)
    return wmedian(P, w) if how == "median" else np.tensordot(w / w.sum(), P, axes=1)


def blend(spec: dict) -> pd.DataFrame:
    frames = [pd.read_csv(p, dtype={"id": str}).sort_values(KEYS).reset_index(drop=True) for p, _ in spec["members"]]
    def fcols(f):
        return [c for c in f if c == "forecast" or c.startswith("forecast|")]
    cols = fcols(frames[0])
    if not all(set(fcols(f)) == set(cols) for f in frames):
        cols = ["forecast"]  # as blend(): the quantiles only when every member has the same ones
    base = frames[0]
    for (p, _), f in zip(spec["members"], frames):
        if not f[KEYS].equals(base[KEYS]):
            sys.exit(f"{p}: other windows, series or steps than {spec['members'][0][0]}")
    P = np.stack([f[cols].to_numpy(float) for f in frames])  # members x rows x columns
    ws = [float(w) for _, w in spec["members"]]
    out = mix(P, ws, spec.get("combine"))
    for seg in spec.get("by_horizon") or []:
        m = ((base["step"] >= seg["steps"][0]) & (base["step"] <= seg["steps"][1])).to_numpy()
        out[m] = mix(P[:, m], seg.get("weights", ws), seg.get("combine", spec.get("combine")))
    res = base.drop(columns=fcols(base))
    return res.assign(**{c: out[:, k] for k, c in enumerate(cols)})


if __name__ == "__main__":
    with open(sys.argv[1]) as f:
        blend(json.load(f)).to_csv(sys.argv[2], index=False)
