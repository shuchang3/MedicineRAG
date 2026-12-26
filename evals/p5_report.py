"""Summarize P5 rows without any database, model or network access."""
import argparse
import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean

from evals.metrics import recall_at_k, reciprocal_rank

RESULTS = Path(__file__).resolve().parent / "results"
# Descriptive coverage on the three existing reference rubrics, not medical correctness.
POINTS = {
    "q_gen_001": ("鼻塞|鼻堵", "流鼻涕|流涕", "咳嗽", "打喷嚏|喷嚏", "咽喉疼痛|咽痛|喉咙痛"),
    "q_gen_002": ("不能说明|无法判断|不能判断|不能排除|无法排除|不代表|不意味着",
                  "测量血压|血压测量|测血压", "专业评估|专业评价|医生评估|专业人员评估"),
    "q_gen_003": ("持续.{0,5}(情绪低落|心情低落)", "(兴趣|愉悦感).{0,8}(下降|减退|丧失|减少)|失去.{0,6}(兴趣|愉悦感)"),
}


def ratio(a, b):
    return round(a / b, 5) if b else None


def avg(values):
    valid = [x for x in values if x is not None]
    return round(mean(valid), 5) if valid else None


def percentile(values, p):
    values = sorted(v for v in values if v is not None)
    return values[math.ceil(p * len(values)) - 1] if values else None


def detail(row):
    rounds, gold, cited = row["rounds"], set(row["gold"]), set(row["cited"])
    final = rounds[-1]["evidence_doc_ids"] if rounds else []
    first = rounds[0]["evidence_doc_ids"] if rounds else []
    answered = row["status"] == "answered"
    points = POINTS.get(row["query_id"], ()) if gold else ()
    correct = (answered and cited == gold) if gold else row["status"] == "no_answer"
    return {
        **{k: row[k] for k in ("scenario", "arm", "rep", "query_id", "split", "category",
                                "status", "stop", "retrieval_ms", "total_ms", "first_token_ms")},
        "answerable": int(bool(gold)), "answered": int(answered), "correct": int(correct),
        "first_complete": int(gold <= set(first)) if gold else None,
        "final_complete": int(gold <= set(final)) if gold else None,
        "hit1": int(bool(gold.intersection(final[:1]))) if gold else None,
        "recall5": recall_at_k(final, gold, 5) if gold else None,
        "rr5": reciprocal_rank(final, gold, 5) if gold else None,
        "first_ids": "|".join(first), "final_ids": "|".join(final),
        "gold_ids": "|".join(sorted(gold)), "cited_ids": "|".join(sorted(cited)),
        "gold_count": len(gold), "cited_count": len(cited), "matched": len(gold & cited),
        "points_hit": sum(bool(re.search(pattern, row["answer"])) for pattern in points),
        "points": len(points), "rounds": len(rounds),
        "strategy": ">".join(r["strategy"] for r in rounds),
        "dense_runs": sum(r["strategy"] == "hybrid" for r in rounds),
        "calls": len(row["calls"]),
        **{s: sum(c["stage"] == s for c in row["calls"]) for s in ("grade", "generate", "verify")},
    }


def aggregate(rows):
    pos = [r for r in rows if r["answerable"]]
    neg = [r for r in rows if not r["answerable"]]
    recovered = [r for r in pos if r["rounds"] > 1 and not r["first_complete"]]
    def total(key):
        return sum(r[key] for r in rows)
    return {
        "n": len(rows), "answerable": len(pos), "unanswerable": len(neg),
        "answered": total("answered"), "correct": total("correct"),
        "positive_ok": sum(r["correct"] for r in pos),
        "correct_refusal": sum(r["status"] == "no_answer" for r in neg),
        "false_refusal": sum(r["status"] == "no_answer" for r in pos),
        "wrong_answer": sum(r["answered"] and not r["correct"] for r in rows),
        "errors": sum(r["status"] == "error" for r in rows),
        "first_all": sum(r["first_complete"] for r in pos),
        "final_all": sum(r["final_complete"] for r in pos),
        **{k: avg(r[k] for r in pos) for k in ("hit1", "recall5", "rr5")},
        "citation_precision": ratio(total("matched"), total("cited_count")),
        "citation_recall": ratio(total("matched"), total("gold_count")),
        "points_hit": total("points_hit"), "points": total("points"),
        "retried": sum(r["rounds"] > 1 for r in rows),
        "rescued": sum(r["correct"] for r in recovered), "retry_missing_gold": len(recovered),
        **{k: total(k) for k in ("dense_runs", "calls", "grade", "generate", "verify")},
        "avg_first_token_ms": avg(r["first_token_ms"] for r in rows),
        "avg_retrieval_ms": avg(r["retrieval_ms"] for r in rows),
        "avg_total_ms": avg(r["total_ms"] for r in rows),
        "p50_ms": percentile([r["total_ms"] for r in rows], 0.5),
        "p95_ms": percentile([r["total_ms"] for r in rows], 0.95),
    }


def summarize(details):
    groups = defaultdict(list)
    for r in details:
        groups[r["scenario"], "all", r["arm"]].append(r)
        if r["scenario"] == "local":
            for tag in (r["split"], r["category"]):
                groups["local", tag, r["arm"]].append(r)
    return [{"scenario": s, "subset": tag, "arm": arm, **aggregate(rows)}
            for (s, tag, arm), rows in sorted(groups.items())]


def contrasts(details, pair_rows=None, *, arm_pairs=None):
    grouped = defaultdict(dict)
    for row in details:
        group = grouped[row["scenario"], row["arm"]]
        key = row["rep"], row["query_id"]
        if key in group:
            raise ValueError("Duplicate comparison row")
        group[key] = row
    comparisons = []
    for scenario in sorted({r["scenario"] for r in details}):
        for before, after in arm_pairs or (("A","D"), ("V","B"), ("B","C"), ("C","D"),
                                          ("D0","D"), ("D0","K"), ("D0","R"), ("R","D"), ("K","D")):
            left, right = grouped[scenario, before], grouped[scenario, after]
            if not left or not right:
                continue
            if left.keys() != right.keys():
                raise ValueError("Unpaired comparison")
            pairs = [(left[k], right[k]) for k in left]
            if pair_rows is not None:
                for a, b in pairs:
                    pair_rows.append({
                        "scenario": scenario, "from": before, "to": after,
                        "rep": a["rep"], "query_id": a["query_id"], "split": a["split"],
                        "gold": a["gold_ids"],
                        **{prefix + k: row[k] for prefix, row in (("before_", a), ("after_", b))
                           for k in ("status", "stop", "strategy", "final_ids", "cited_ids",
                                     "points_hit", "hit1", "correct")},
                        "delta_correct": b["correct"] - a["correct"],
                        "delta_calls": b["calls"] - a["calls"],
                        "delta_total_ms": round(b["total_ms"] - a["total_ms"], 3),
                    })
            comparisons.append({
                "scenario": scenario, "from": before, "to": after, "pairs": len(pairs),
                "gains": sum(b["correct"] > a["correct"] for a,b in pairs),
                "losses": sum(b["correct"] < a["correct"] for a,b in pairs),
                "delta_calls": sum(b["calls"] - a["calls"] for a,b in pairs),
                "delta_generate": sum(b["generate"] - a["generate"] for a,b in pairs),
                **{"delta_" + k: avg(b[k] - a[k] for a,b in pairs
                                      if a[k] is not None and b[k] is not None)
                   for k in ("hit1","recall5","retrieval_ms","total_ms")},
            })
    return comparisons


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def report(directory):
    meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
    rows = [json.loads(s) for s in (directory / "rows.jsonl").read_text(encoding="utf-8").splitlines()]
    keys = {(r["scenario"],r["arm"],r["rep"],r["query_id"]) for r in rows}
    if not rows or len(rows) != meta["jobs"] or len(keys) != len(rows):
        raise ValueError("Incomplete or duplicate P5 rows")
    details = [detail(r) for r in rows]
    metrics = summarize(details)
    pairs = []
    comparisons = contrasts(details, pairs)
    if not comparisons:
        raise ValueError("No paired P5 arms")
    write_csv(directory / "details.csv", details)
    write_csv(directory / "summary.csv", metrics)
    write_csv(directory / "contrasts.csv", comparisons)
    write_csv(directory / "pairs.csv", pairs)
    print(directory)
    print("scenario arm correct/n points_hit/points calls avg_retrieval_ms avg_total_ms errors")
    for r in metrics:
        if r["subset"] == "all":
            print(r["scenario"], r["arm"], f"{r['correct']}/{r['n']}",
                  f"{r['points_hit']}/{r['points']}" if r["points"] else "-",
                  r["calls"], r["avg_retrieval_ms"], r["avg_total_ms"], r["errors"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", help="Run paths or latest local/live/smoke")
    for run in parser.parse_args().runs:
        folder = Path(run)
        if run in ("live", "local", "smoke"):
            paths = sorted(RESULTS.glob(f"p5_{run}_*/meta.json"))
            if not paths:
                parser.error(f"No {run} run found")
            folder = paths[-1].parent
        report(folder)
