"""Checks of the error-analysis step (tsf errors), by code: one champion's analysis, and the summary.

  python check.py analysis errors/<champion>   exit 0 when the analyst's files pass, 1 with what is wrong
  python check.py analysis errors/<champion> --stop   AutoHelix's stop command: 0 passes (stop), 1 not yet (also
      files it cannot read), 2 a wrong command line
  python check.py summary errors   the summary (errors/summary.json) against every accepted analysis

Standalone (no tsfactory import): AutoHelix runs it from the analyst's experiment folder in the task's environment.
The rules are the stage brief's (forecast-error-analysis docs/stage/ANALYST.md): the files, the required fields, per
idea 3 forms of 3 different kinds (A-E), the two null forms, and on every form the oracle flag and "not checked on"."""
import csv
import json
import math
import sys
from pathlib import Path

FILES = ("ANALYSIS.md", "zones.csv", "forms.json")
ZONE_COLUMNS = ("zone", "condition", "idea", "direction", "share_rows", "share_scaled_err", "lift", "n_windows")
NUMBERS = ("share_rows", "share_scaled_err", "lift", "n_windows")
FORM_KEYS = ("id", "zone", "kind", "idea", "spec", "external_data", "oracle", "not_checked_on")
KINDS = set("ABCDE")
NULLS = ("NULL-1", "NULL-2")
NULL_ZONE = "NULL"  # the null forms' zone
FORMS_PER_IDEA = 3  # the brief: 3 forms of 3 different kinds per idea


def zones(d: Path) -> list:
    with open(d / "zones.csv", newline="") as f:
        return list(csv.DictReader(f))


def forms(d: Path) -> list:
    return json.loads((d / "forms.json").read_text())


def zone_rows(zs: list) -> list:
    """What is wrong in zones.csv's rows."""
    out, cols = [], set(zs[0]) if zs else set()
    if not zs:
        return ["zones.csv has no zone rows"]
    if miss := [c for c in ZONE_COLUMNS if c not in cols]:
        out.append(f"zones.csv lacks the column(s) {', '.join(miss)} (required: {', '.join(ZONE_COLUMNS)})")
    names = [z.get("zone", "").strip() for z in zs]
    if dup := sorted({n for n in names if names.count(n) > 1}):
        out.append(f"zones.csv: zone named more than once: {', '.join(dup)}")
    if NULL_ZONE in names:
        out.append(f"zones.csv: the zone name {NULL_ZONE} is reserved for the null forms (NULL-1, NULL-2): rename it")
    for i, z in enumerate(zs, 2):  # line 1 is the header
        out += [f"zones.csv line {i} ({z.get('zone')}): empty {c}" for c in ("zone", "condition", "idea")
                if c in cols and not (z.get(c) or "").strip()]
        out += [f"zones.csv line {i} ({z.get('zone')}): {c} is not a number: {z[c]!r}" for c in NUMBERS
                if c in cols and not number(z[c])]
    return out


def number(v) -> bool:
    """A finite number (nan and inf are not measurements)."""
    try:
        return math.isfinite(float(v))
    except (TypeError, ValueError):
        return False


def form_fields(x: dict) -> list:
    """What is wrong with one form's fields."""
    fid = x.get("id", "?")
    if miss := [k for k in FORM_KEYS if k not in x]:
        return [f"form {fid}: lacks the key(s) {', '.join(miss)}"]
    bad = {"id": not isinstance(x["id"], str) or not x["id"].strip(),
           "zone": not isinstance(x["zone"], str) or not x["zone"].strip(),
           "kind": not isinstance(x["kind"], str) or x["kind"] not in KINDS, "oracle": not isinstance(x["oracle"], bool),
           "not_checked_on": not isinstance(x["not_checked_on"], (str, type(None))),
           "external_data": not isinstance(x["external_data"], (str, type(None))),
           "idea": not str(x["idea"] or "").strip(), "spec": not str(x["spec"] or "").strip()}
    want = {"id": "a name (text)", "zone": "a zone of zones.csv (text)", "kind": "one of A-E", "oracle": "true or false", "not_checked_on": "dates (text) or null",
            "external_data": "text or null", "idea": "not empty", "spec": "not empty"}
    return [f"form {fid}: {k} is {x[k]!r}, it must be {want[k]}" for k, b in bad.items() if b]


def zone_of(x) -> str | None:
    """A form's or a summary entry's zone name as zones.csv's are compared (stripped), None when it is no text."""
    z = x.get("zone") if isinstance(x, dict) else None
    return z.strip() if isinstance(z, str) else None


def form_set(fs: list, names: list) -> list:
    """What is wrong with the forms as a whole: ids, the null forms, 3 forms of 3 kinds per zone's idea."""
    ids = [str(x.get("id")) for x in fs]
    out = [f"forms.json: form id used more than once: {i}" for i in sorted({str(i) for i in ids if ids.count(i) > 1})]
    for n in NULLS:
        x = next((f for f in fs if f.get("id") == n), None)
        if x is None or x.get("kind") != "A":
            out.append(f"forms.json lacks the null form {n}" if x is None else
                       f"null form {n}: kind {x.get('kind')!r}, the brief says A")
    real = [x for x in fs if x.get("id") not in NULLS]
    for z in names:
        kinds = [k for x in real if zone_of(x) == z and isinstance(k := x.get("kind"), str)]
        if len(kinds) < FORMS_PER_IDEA or len(set(kinds) & KINDS) < FORMS_PER_IDEA:
            out.append(f"zone {z}: {len(kinds)} form(s) of {len(set(kinds) & KINDS)} kind(s); its idea needs "
                       f"{FORMS_PER_IDEA} forms of {FORMS_PER_IDEA} different kinds (A-E)")
    if stray := sorted({str(zone_of(x)) for x in real} - set(names)):
        out.append(f"forms.json: forms of zone(s) not in zones.csv: {', '.join(stray)}")
    return out


def analysis(d: Path) -> list:
    """What is wrong with the analysis in folder d (errors/<champion>/): a list of plain lines, empty when it passes."""
    d = Path(d)
    if missing := [f for f in FILES if not (d / f).is_file()]:
        return [f"missing file(s) in {d}: {', '.join(missing)}"]
    out = [] if (d / "ANALYSIS.md").read_text().strip() else ["ANALYSIS.md is empty"]
    try:
        zs = zones(d)
    except (OSError, csv.Error, UnicodeDecodeError) as e:
        return out + [f"zones.csv does not read as CSV: {e}"]
    try:
        fs = forms(d)
    except (OSError, ValueError) as e:
        return out + [f"forms.json does not read as JSON: {e}"]
    if not isinstance(fs, list) or not all(isinstance(x, dict) for x in fs):
        return out + zone_rows(zs) + ["forms.json is not a list of objects"]
    out += zone_rows(zs)
    for x in fs:
        out += form_fields(x)
    return out + form_set(fs, [z.get("zone", "").strip() for z in zs])


def placed(s: dict) -> tuple:
    """(champion, zone) -> where summary.json places it; and what is malformed."""
    out, seen = [], {}
    for i, c in enumerate(s["common"], 1):
        zs = c.get("zones") if isinstance(c, dict) else None
        if not isinstance(zs, list) or not zs or not str(c.get("name") or "").strip():
            out.append(f"common error {i}: needs a name and a non-empty list of zones")
            continue
        for z in zs:
            if not isinstance(z, dict) or not isinstance(z.get("champion"), str) or zone_of(z) is None:
                out.append(f"common error {c['name']}: every zone needs a champion and a zone (text): {z!r}")
                continue
            seen.setdefault((z["champion"], zone_of(z)), []).append(f"common error {c['name']}")
    for ch, zs in s["own"].items():
        if zs is not None and not isinstance(zs, list):  # null: none of its own (every zone is common)
            out.append(f"own errors of {ch}: a list (or null), not {zs!r}")
            continue
        for z in zs or []:
            if zone_of(z) is None:
                out.append(f"own errors of {ch}: every entry needs a zone (text): {z!r}")
                continue
            seen.setdefault((ch, zone_of(z)), []).append(f"own errors of {ch}")
    return seen, out


def summary(errors: Path, champions: list) -> list:
    """What is wrong with errors/summary.json against the accepted analyses of `champions` (names): every zone of every
    champion in a common error tagged with that champion or in that champion's own errors (once), nothing that is not
    a zone of that champion."""
    errors = Path(errors)
    try:
        s = json.loads((errors / "summary.json").read_text())
    except (OSError, ValueError) as e:
        return [f"summary.json does not read: {e}"]
    if not isinstance(s, dict) or not isinstance(s.get("common"), list) or not isinstance(s.get("own"), dict):
        return ['summary.json must be {"common": [...], "own": {"<champion>": [...]}}']
    seen, out = placed(s)
    want = {(ch, (z.get("zone") or "").strip()) for ch in champions for z in zones(errors / ch)}
    out += [f"zone {z} of {ch} is in no common error and not in {ch}'s own errors"
            for ch, z in sorted(want - set(seen))]
    out += [f"{', '.join(seen[k])}: {k[1]} is not a zone of {k[0]} (its zones.csv)"
            for k in sorted(set(seen) - want, key=str)]
    out += [f"zone {k[1]} of {k[0]} is placed more than once: {', '.join(seen[k])}" for k in sorted(want)
            if len(seen.get(k, [])) > 1]
    return out


def hypotheses(errors: Path, accepted: list, not_accepted: dict) -> list:
    """What is wrong with errors/hypotheses.json (code writes it): every form of every accepted analysis in it with
    not_accepted null; a form of an analysis that was not accepted (`not_accepted`: champion -> why) with that reason;
    no form of a champion that was not analysed."""
    h = json.loads((Path(errors) / "hypotheses.json").read_text())
    if not isinstance(h, list) or not all(isinstance(x, dict) for x in h):
        return ["hypotheses.json must be a list of forms"]
    out, got = [], {(x.get("champion"), x.get("id")) for x in h}
    out += [f"form {f['id']} of {ch} is not in hypotheses.json" for ch in accepted for f in forms(Path(errors) / ch)
            if (ch, f["id"]) not in got]
    for x in h:
        ch, why = x.get("champion"), x.get("not_accepted")
        if ch in accepted and why is not None:
            out.append(f"form {x.get('id')} of {ch}: its analysis is accepted, but it is marked not_accepted")
        elif ch in not_accepted and not (isinstance(why, str) and why.strip()):
            out.append(f"form {x.get('id')} of {ch}: its analysis is not accepted, but not_accepted gives no reason")
        elif ch not in accepted and ch not in not_accepted:
            out.append(f"form {x.get('id')} of {ch}: {ch} was not analysed")
    return out


def main(argv) -> int:
    try:
        if argv[:1] == ["analysis"] and len(argv) in (2, 3):
            bad = analysis(Path(argv[1]))
            stop = argv[2:] == ["--stop"]
        elif argv[:1] == ["summary"] and len(argv) >= 2:
            bad, stop = summary(Path(argv[1]), argv[2:]), False
        else:
            print(__doc__, file=sys.stderr)
            return 2
    except Exception as e:  # noqa: BLE001 -- files it cannot read: the agent's to fix, so 1 (keep going, one retry)
        print(f"The check FAILED: it could not read the files: {type(e).__name__}: {e}")
        return 1
    if bad:
        print("The check FAILED:\n" + "\n".join(f"- {x}" for x in bad))
        return 1
    print("check passed: the analysis is complete" if not stop else "analysis complete: check passed")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
