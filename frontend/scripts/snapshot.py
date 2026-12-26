"""Build the small public demo from the reviewed knowledge and evaluation files only."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEST = ROOT / "frontend/src/snapshot.json"


def rows(name):
    with (ROOT / name).open(encoding="utf-8-sig") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def snapshot():
    questions = {q["query_id"]: q["question"] for q in rows("evals/datasets/generation_questions.jsonl")
                 if q["query_id"] in {"q_gen_001", "q_gen_002", "q_gen_003"} and q["external_api_allowed"]}
    docs = []
    for d in rows("evals/datasets/p6_corpus.jsonl"):
        if d["source_type"] != "knowledge" or not d["source_ref"].startswith(
                ("https://www.who.int/", "https://www.cdc.gov/")):
            raise ValueError("Unexpected source")
        docs.append(dict(id=d["doc_id"], title=d["disease"], text=d["text"], url=d["source_ref"]))
    runs = []
    for r in rows("docs/p5/live/rows.jsonl"):
        if r["arm"] != "D" or r["query_id"] not in questions or r["rep"] != 0:
            continue
        runs.append(dict(
            question=questions[r["query_id"]], scenario=r["scenario"], answer=r["answer"],
            cited=r["cited"], status=r["status"], ms=round(r["total_ms"]),
            rounds=[dict(strategy=x["strategy"], docs=x["evidence_doc_ids"],
                         missing=x["missing_count"], ms=round(x["seconds"] * 1000)) for x in r["rounds"]],
            calls=[dict(stage=x["stage"], ms=round(x["seconds"] * 1000)) for x in r["calls"]]))
    scores = []
    with (ROOT / "docs/p6/local/summary.csv").open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if row["subset"] in ("all", "challenge"):
                metrics = {k: float(row[k]) for k in ("n", "correct", "hit1", "rr5", "avg_total_ms", "recall5")}
                scores.append(dict(subset=row["subset"], arm=row["arm"], **metrics))
    if len(docs) != 21 or len(runs) != 7 or len(scores) != 6:
        raise ValueError("Demo data changed, review the public selection first")
    return dict(docs=docs, runs=runs, scores=scores)


if __name__ == "__main__":
    DEST.parent.mkdir(exist_ok=True)
    DEST.write_text(json.dumps(snapshot(), indent=2, ensure_ascii=False) + "\n", encoding="utf8")
