
import math


def recall_at_k(retrieved, relevant, k):
    """计算 Recall@K。"""
    relevant = set(relevant)

    if not relevant:
        raise ValueError("Relevant documents cannot be empty")

    top_k = set(retrieved[:k])

    return len(top_k & relevant) / len(relevant)


def reciprocal_rank(retrieved, relevant, k=10):
    """计算单个问题的 RR@K。"""
    relevant = set(relevant)

    for rank, doc_id in enumerate(retrieved[:k], start=1):
        if doc_id in relevant:
            return 1.0 / rank

    return 0.0


def ndcg_at_k(retrieved, relevant, k):
    """计算二元相关性下的 nDCG@K。"""
    relevant = set(relevant)

    if not relevant:
        raise ValueError("Relevant documents cannot be empty")

    dcg = 0.0
    seen = set()

    for rank, doc_id in enumerate(retrieved[:k], start=1):
        if doc_id in relevant and doc_id not in seen:
            dcg += 1.0 / math.log2(rank + 1)
            seen.add(doc_id)

    ideal_count = min(k, len(relevant))

    idcg = sum(
        1.0 / math.log2(rank + 1)
        for rank in range(1, ideal_count + 1)
    )

    return dcg / idcg if idcg else 0.0


if __name__ == "__main__":

    retrieved = ["D3", "D1", "D4", "D2", "D5"]
    relevant = ["D1", "D2"]

    assert recall_at_k(retrieved, relevant, 3) == 0.5
    assert recall_at_k(retrieved, relevant, 5) == 1.0
    assert reciprocal_rank(retrieved, relevant) == 0.5

    assert ndcg_at_k(
        ["D1", "D2"], relevant, 2
    ) == 1.0

    assert reciprocal_rank(
        ["D3", "D4"], relevant
    ) == 0.0

    assert ndcg_at_k(
        ["D3", "D4"], relevant, 2
    ) == 0.0

    print("Recall@3:", recall_at_k(retrieved, relevant, 3))
    print("Recall@5:", recall_at_k(retrieved, relevant, 5))
    print("RR@10:", reciprocal_rank(retrieved, relevant))
    print("nDCG@3:", ndcg_at_k(retrieved, relevant, 3))

    print("\nAll metric tests passed!")
