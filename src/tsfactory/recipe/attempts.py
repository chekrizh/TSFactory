"""Every attempt of one family's branch, over all its runs (each `tsf train` starts a new AutoHelix run): run, iteration,
the idea (the agent's one-line summary), the score and the decision. AutoHelix shows the agent only its last 5
iterations; this table is the whole history, for the agent (an observe entry, listed first) and for the person.
Usage (from the task folder): python kit/attempts.py FAMILY   (also writes output/attempts.md)"""
import json
import os
import sys
from pathlib import Path


def rows(project: Path, family: str) -> list:
    runs = []
    for rj in (project / ".autohelix/runs").glob("*/run.json"):
        r = json.loads(rj.read_text())
        if r.get("name") == family:
            runs.append((r.get("created_at", 0), rj.parent))
    out = []
    for _, d in sorted(runs):
        h = d / "history.jsonl"
        recs = [json.loads(x) for x in h.read_text().splitlines() if x.strip()] if h.exists() else []
        last = {}
        for r in recs:  # a retried iteration keeps its last record
            last[r["iteration"]] = r
        for it, r in sorted(last.items()):
            score = (r.get("metrics") or {}).get("valid_score")
            if it == 0:
                what = "start (the last accepted recipe)"
            elif r.get("accepted"):
                what = "accepted"
            else:
                what = "rejected: " + " ".join((r.get("reason") or "no reason recorded").split())[:140]
            out.append({"run": d.name, "iter": it, "score": score, "decision": what,
                        "idea": " ".join((r.get("summary") or "").split())[:200]})
    return out


def table(rs: list) -> str:
    lines = ["| run | iter | score | decision | idea |", "|---|---|---|---|---|"]
    for r in rs:
        s = f"{r['score']:.6g}" if isinstance(r["score"], (int, float)) else "-"
        run = f"{r['run'][4:8]}-{r['run'][9:13]} {r['run'][-4:]}"  # 20261210-1444-trees-e6w1 -> 1210-1444 e6w1
        lines.append(f"| {run} | {r['iter']} | {s} | {r['decision']} | {r['idea'].replace('|', '/')} |")
    return "\n".join(lines)


if __name__ == "__main__":
    fam = sys.argv[1]
    project = Path(os.environ.get("AUTOHELIX_PROJECT") or ".")
    rs = rows(project, fam)
    md = (f"# Every attempt of the {fam} branch ({len(rs)} rows, all runs, oldest first)\n\n"
          "The current iteration is not in it yet. Do not repeat an idea that is here unless you say what is "
          "different this time.\n\n" + table(rs) + "\n")
    Path("output").mkdir(exist_ok=True)
    Path("output/attempts.md").write_text(md)
    print(md)
