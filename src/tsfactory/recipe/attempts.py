"""Every attempt of one family's branch, over all its runs (each `tsf train` starts a new AutoHelix run): run, iteration,
the idea (the agent's one-line summary), the score, the decision and the verdict (the first line starting with
"Verdict" in the notes of the next iteration of the same run). AutoHelix shows the agent only its last 5 iterations;
this table is the whole history, for the agent (an observe entry, listed first) and for the person.
`--knowledge`: the accepted steps of every family of the task, newest last (output/knowledge.md), so that one
branch's agent sees what held in the others.
Usage (from the task folder): python kit/attempts.py FAMILY   (also writes output/attempts.md)
                              python kit/attempts.py --knowledge"""
import json
import os
import sys
from pathlib import Path


def verdict(run: Path, it: int) -> str:
    """The agent's verdict on iteration `it`: written at the top of its notes of the next iteration."""
    f = run / "notes" / f"iter-{it + 1}.md"
    for line in (f.read_text(errors="replace").splitlines() if f.exists() else []):
        line = line.strip().lstrip("#*->_ ").strip()
        if line.startswith("Verdict"):
            return " ".join(line.replace("*", "").split())[:200]
    return ""


def rows(project: Path, family: str | None) -> list:
    """Every attempt of `family` (None: of every family), oldest run first."""
    runs = []
    for rj in (project / ".autohelix/runs").glob("*/run.json"):
        r = json.loads(rj.read_text())
        if family is None or r.get("name") == family:
            runs.append((r.get("created_at", 0), rj.parent, r.get("name")))
    out = []
    for created, d, name in sorted(runs, key=lambda x: (x[0], str(x[1]))):
        h = d / "history.jsonl"
        recs = [json.loads(x) for x in h.read_text().splitlines() if x.strip()] if h.exists() else []
        last = {}
        for r in recs:  # a retried iteration keeps its last record
            last[r["iteration"]] = r
        prev = None  # the last accepted score of this run
        for it, r in sorted(last.items()):
            score = (r.get("metrics") or {}).get("valid_score")
            num = isinstance(score, (int, float))
            gain = (prev - score) / abs(prev) * 100 if num and prev and r.get("accepted") and it else None
            if num and r.get("accepted"):
                prev = score
            if it == 0:
                what = "start (the last accepted recipe)"
            elif r.get("accepted"):
                what = "accepted"
            else:
                what = "rejected: " + " ".join((r.get("reason") or "no reason recorded").split())[:140]
            out.append({"run": d.name, "family": name, "iter": it, "score": score, "decision": what,
                        "gain": gain, "t": r.get("ended_at") or created, "verdict": verdict(d, it),
                        "idea": " ".join((r.get("summary") or "").split())[:200]})
    return out


def table(rs: list) -> str:
    lines = ["| run | iter | score | decision | idea | verdict |", "|---|---|---|---|---|---|"]
    for r in rs:
        s = f"{r['score']:.6g}" if isinstance(r["score"], (int, float)) else "-"
        run = f"{r['run'][4:8]}-{r['run'][9:13]} {r['run'][-4:]}"  # 20261210-1444-trees-e6w1 -> 1210-1444 e6w1
        lines.append(f"| {run} | {r['iter']} | {s} | {r['decision']} | {r['idea'].replace('|', '/')} "
                     f"| {r['verdict'].replace('|', '/')} |")
    return "\n".join(lines)


def knowledge(rs: list) -> str:
    """Accepted steps that lowered the score (start rows and the prep run have no gain), newest last."""
    ok = sorted((r for r in rs if r["gain"] is not None and r["gain"] > 0), key=lambda r: r["t"])
    lines = ["# What held so far, all branches of this task (newest last)", "",
             ("Every accepted step of every family's branch: it beat its branch's last accepted score by the gain "
              "shown, on the validation windows of its own branch. A finding from another family may or may not carry "
              "over to yours: treat it as a lead to test, not a result."), ""]
    for r in ok:
        v = f"; verdict: {r['verdict']}" if r["verdict"] else ""
        lines.append(f"- {r['family']}, score -{r['gain']:.1f}%: {r['idea']}{v}")
    return "\n".join(lines + ([] if ok else ["(none yet)"])) + "\n"


if __name__ == "__main__":
    fam = sys.argv[1]
    project = Path(os.environ.get("AUTOHELIX_PROJECT") or ".")
    Path("output").mkdir(exist_ok=True)
    if fam == "--knowledge":
        md = knowledge(rows(project, None))
        Path("output/knowledge.md").write_text(md)
        print(md)
        sys.exit(0)
    rs = rows(project, fam)
    md = (f"# Every attempt of the {fam} branch ({len(rs)} rows, all runs, oldest first)\n\n"
          "The current iteration is not in it yet. Do not repeat an idea that is here unless you say what is "
          "different this time.\n\n" + table(rs) + "\n")
    Path("output/attempts.md").write_text(md)
    print(md)
