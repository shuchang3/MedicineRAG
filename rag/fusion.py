
def reciprocal_rank_fusion(
    rankings, k=60, top_k=30
):
    if k <= 0 or top_k <= 0:
        raise ValueError("Invalid RRF parameters")

    scores = {}
    documents = {}

    for ranking in rankings:

        seen = set()

        for rank, doc in enumerate(ranking, 1):

            doc_id = doc["doc_id"]

            if doc_id in seen:
                continue

            seen.add(doc_id)

            scores[doc_id] = (
                scores.get(doc_id, 0.0)
                + 1.0 / (k + rank)
            )

            documents.setdefault(doc_id, dict(doc))

    ordered = sorted(
        scores,
        key=lambda d: (-scores[d], d)
    )

    return [
        {
            **documents[doc_id],
            "rrf_score": scores[doc_id],
        }
        for doc_id in ordered[:top_k]
    ]


if __name__ == "__main__":
    dense = [{"doc_id": x} for x in "ABCD"]
    sparse = [{"doc_id": x} for x in "CBEA"]

    for item in reciprocal_rank_fusion(
        [dense, sparse]
    ):
        print(item)
