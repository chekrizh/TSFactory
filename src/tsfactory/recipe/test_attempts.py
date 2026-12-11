"""attempts.py: every attempt of one family over all its runs, oldest run first (dev test, not copied to tasks)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from attempts import knowledge, rows, table


def run(d, rid, name, created, recs):
    r = d / ".autohelix/runs" / rid
    r.mkdir(parents=True)
    (r / "run.json").write_text(json.dumps({"id": rid, "name": name, "created_at": created}))
    (r / "history.jsonl").write_text("".join(json.dumps(x) + "\n" for x in recs))


def test_all_runs_of_the_family_in_order(tmp_path):
    rec = lambda i, ok, s, why=None, idea=None: {"iteration": i, "accepted": ok, "metrics": {"valid_score": s},
                                                  "reason": why, "summary": idea}
    run(tmp_path, "20261210-1718-trees-bbbb", "trees", 2, [rec(0, True, 0.9), rec(1, False, 1.0, "worse", "log1p")])
    run(tmp_path, "20261210-1444-trees-aaaa", "trees", 1, [rec(0, True, 1.2), rec(1, False, 1.3, "first", "diff"),
                                                         rec(1, True, 0.9, None, "diff again")])  # retried: last kept
    run(tmp_path, "20261210-1444-neural-cccc", "neural", 1, [rec(0, True, 5.0)])
    rs = rows(tmp_path, "trees")
    assert [(r["run"][-4:], r["iter"]) for r in rs] == [("aaaa", 0), ("aaaa", 1), ("bbbb", 0), ("bbbb", 1)]
    assert rs[1]["decision"] == "accepted" and rs[1]["idea"] == "diff again"
    assert rs[3]["decision"] == "rejected: worse" and "| 1210-1718 bbbb | 1 | 1 | rejected: worse | log1p |" in table(rs)


def test_verdicts_and_knowledge_across_families(tmp_path):
    rec = lambda i, ok, s, idea, t: {"iteration": i, "accepted": ok, "metrics": {"valid_score": s},
                                     "summary": idea, "ended_at": t}
    run(tmp_path, "20261210-1444-trees-aaaa", "trees", 1, [rec(0, True, 1.0, "", 1), rec(1, True, 0.9, "log1p", 5),
                                                         rec(2, False, 0.95, "fourier", 6)])
    run(tmp_path, "20261210-1444-stats-bbbb", "stats", 1, [rec(0, True, 2.0, "", 1), rec(1, True, 1.5, "ensemble", 3),
                                                         rec(2, True, 1.5, "same score", 4)])
    run(tmp_path, "20261210-1320-prep-cccc", "prep", 0, [{"iteration": 1, "accepted": True, "metrics": {}}])
    notes = tmp_path / ".autohelix/runs/20261210-1444-trees-aaaa/notes"
    notes.mkdir()
    (notes / "iter-2.md").write_text("**Verdict on iteration 1: expected -5%, got -10% (accepted), because x.**\nmore\n")
    (notes / "iter-3.md").write_text("iter3: no verdict here\n")
    rs = rows(tmp_path, "trees")
    assert [r["verdict"] for r in rs] == ["", "Verdict on iteration 1: expected -5%, got -10% (accepted), because x.", ""]
    assert "| log1p | Verdict on iteration 1:" in table(rs)
    k = knowledge(rows(tmp_path, None)).splitlines()
    assert "may or may not carry" in " ".join(k)
    assert k[-2:] == ["- stats, score -25.0%: ensemble",  # newest last; start, equal-score, rejected and prep rows out
                      ("- trees, score -10.0%: log1p; verdict: Verdict on iteration 1: expected -5%, got -10% "
                       "(accepted), because x.")]
