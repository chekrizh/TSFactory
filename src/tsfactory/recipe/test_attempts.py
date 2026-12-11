"""attempts.py: every attempt of one family over all its runs, oldest run first (dev test, not copied to tasks)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from attempts import rows, table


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
