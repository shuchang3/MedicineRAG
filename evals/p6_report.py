"""Offline P6 report. Pass local/live or a saved run directory."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

from evals.p5_report import RESULTS, summarize, detail, contrasts, write_csv, avg
from evals.metrics import ndcg_at_k

PAIRS = (("P5", "P6"), ("P6", "P6R"), ("P5", "G"), ("G", "P6"))
DATA = Path(__file__).parent / "datasets"


def checked_rows(folder):
    meta = json.loads((folder / "meta.json").read_text())
    rows = [json.loads(s) for s in (folder / "rows.jsonl").read_text(encoding="utf8").splitlines()]
    local = meta["collection"] == "knowledge_p6_local"
    if not local and meta["collection"] != "knowledge_v1":
        raise ValueError("Unexpected collection")
    qfile = DATA / ("p6_questions.jsonl" if local else "generation_questions.jsonl")
    corpus = DATA / ("p6_corpus.jsonl" if local else "knowledge_corpus.jsonl")
    for path, key in [(qfile, "questions_sha256"), (corpus, "corpus_sha256")]:
        if sha256(path.read_bytes()).hexdigest() != meta[key]:
            raise ValueError("Dataset changed since measurement")
    items = [json.loads(s) for s in qfile.read_text(encoding="utf-8-sig").splitlines() if s.strip()]
    if local and "challenge_sha256" in meta:
        path = DATA / "p6_challenge.jsonl"
        if sha256(path.read_bytes()).hexdigest() != meta["challenge_sha256"]:
            raise ValueError("Challenge set changed")
        items += [json.loads(s) for s in path.read_text(encoding="utf8").splitlines() if s.strip()]
    plans = {"local": ("P5", "P6", "P6R")} if local else {
        "normal": ("P5", "G", "P6"), "withheld": ("P5", "P6")}
    expected = {(s, a, rep, item["query_id"]): [] if s == "withheld" else item["relevant_doc_ids"]
                for rep in range(meta["repeat"]) for item in items for s, arms in plans.items()
                for a in arms}
    actual = {(r["scenario"], r["arm"], r["rep"], r["query_id"]): r["gold"] for r in rows}
    if not rows or len(rows) != meta["jobs"] or len(rows) != len(actual) or actual != expected:
        raise ValueError("Unexpected, missing, mislabeled or duplicated P6 rows")
    return rows


def report(folder):
    details, groups = [], defaultdict(list)
    for raw in checked_rows(folder):
        row = detail(raw)
        final = raw["rounds"][-1]["evidence_doc_ids"] if raw["rounds"] else []
        row["ndcg5"] = ndcg_at_k(final, raw["gold"], 5) if raw["gold"] else None
        traces = [item["trace"] for item in raw["rounds"]]
        row.update(rerank_ms=round(sum(t.get("rerank_seconds", 0) for t in traces)*1000, 3),
                   reranked=sum("rerank_seconds" in t for t in traces),
                   candidates_scored=sum(t.get("rerank_candidates", 0) for t in traces))
        details.append(row)
        for tag in (["all", row["split"], row["category"]] if row["scenario"] == "local" else ["all"]):
            groups[row["scenario"], tag, row["arm"]].append(row)
    pairs = []
    comparison = contrasts(details, pairs, arm_pairs=PAIRS)
    metrics = summarize(details)
    for row in metrics:
        group = groups[row["scenario"], row["subset"], row["arm"]]
        row.update(ndcg5=avg(d["ndcg5"] for d in group),
                   avg_rerank_ms=avg(d["rerank_ms"] for d in group),
                   reranked=sum(d["reranked"] for d in group),
                   candidates_scored=sum(d["candidates_scored"] for d in group))
        if row["subset"] in ("all", "regression", "extension", "challenge"):
            print(row["scenario"], row["subset"], row["arm"],
                  f"{row['correct']}/{row['n']}", "hit1", row["hit1"], "recall5", row["recall5"],
                  "points", row["points_hit"], "/", row["points"], "calls", row["calls"],
                  "ms", row["avg_total_ms"], "errors", row["errors"])
    for name, data in [("details", details), ("summary", metrics), ("pairs", pairs),
                       ("contrasts", comparison)]:
        write_csv(folder / f"{name}.csv", data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+")
    for run in parser.parse_args().runs:
        path = Path(run)
        if run in ("local", "live"):
            options = sorted(RESULTS.glob(f"p6_{run}_*/meta.json"))
            if not options:
                parser.error(f"No {run} run found")
            path = options[-1].parent
        print(path)
        report(path)
