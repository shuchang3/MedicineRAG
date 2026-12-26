
import argparse
import time
import logging

from rag.hybrid_store import HybridVectorStore
from rag.fusion import reciprocal_rank_fusion


logger = logging.getLogger(__name__)


class AdvancedRetriever:

    def __init__(
        self,
        collection="knowledge_v1",
        method="rerank",
        dense_top_k=30,
        keyword_top_k=30,
        rerank_top_n=10,
        rrf_k=60,
        use_ann=False,
        force_index=False,
        allow_fallback=False,
    ):
        if method not in {
            "exact", "ann", "keyword",
            "hybrid", "rerank"
        }:
            raise ValueError("Unknown retrieval method")

        if min(
            dense_top_k, keyword_top_k,
            rerank_top_n, rrf_k
        ) <= 0:
            raise ValueError("Invalid retrieval config")

        self.collection = collection
        self.method = method

        self.dense_top_k = dense_top_k
        self.keyword_top_k = keyword_top_k
        self.rerank_top_n = rerank_top_n
        self.rrf_k = rrf_k

        self.use_ann = use_ann
        self.force_index = force_index
        self.allow_fallback = allow_fallback

        self.store = HybridVectorStore()

        self.embedder = None
        self.reranker = None

        self.last_trace = {}

    def get_embedder(self):
        if self.embedder is None:
            # 仅在向量检索时导入 PyTorch 和 FlagEmbedding。
            from rag.embedding import EmbeddingService

            self.embedder = EmbeddingService()
        return self.embedder

    def get_reranker(self):
        if self.reranker is None:
            from rag.reranker import RerankerService

            self.reranker = RerankerService()

        return self.reranker

    def search(self, query, top_k=5):

        query = query.strip()

        if not query or top_k <= 0:
            raise ValueError("Invalid search input")

        self.last_trace = {}
        total_start = time.perf_counter()

        dense = []
        sparse = []

        # 1. 稠密向量召回
        if self.method != "keyword":

            embedder = self.get_embedder()

            start = time.perf_counter()
            vector = embedder.encode_query(query)

            self.last_trace["embedding_seconds"] = (
                time.perf_counter() - start
            )

            limit = (
                top_k
                if self.method in {"exact", "ann"}
                else max(top_k, self.dense_top_k)
            )

            start = time.perf_counter()

            if self.method == "ann" or (
                self.use_ann
                and self.method in {"hybrid", "rerank"}
            ):
                dense = self.store.ann_search(
                    self.collection,
                    vector,
                    limit,
                    force_index=self.force_index,
                )

                self.last_trace["ann_fallback"] = (
                    self.store.last_ann_fallback
                )

            else:
                dense = self.store.search(
                    self.collection, vector, limit
                )

            self.last_trace["dense_search_seconds"] = (
                time.perf_counter() - start
            )
            self.last_trace["dense_count"] = len(dense)

        # 2. 关键词召回
        if self.method in {
            "keyword", "hybrid", "rerank"
        }:
            start = time.perf_counter()

            limit = (
                top_k if self.method == "keyword"
                else max(top_k, self.keyword_top_k)
            )

            sparse = self.store.keyword_search(
                self.collection, query, limit
            )

            self.last_trace["keyword_search_seconds"] = (
                time.perf_counter() - start
            )
            self.last_trace["keyword_count"] = len(sparse)

        # 3. 根据模式选择检索结果
        if self.method in {"exact", "ann"}:
            results = dense

        elif self.method == "keyword":
            results = sparse

        else:
            start = time.perf_counter()

            results = reciprocal_rank_fusion(
                [dense, sparse],
                k=self.rrf_k,
                top_k=max(top_k, self.rerank_top_n),
            )

            self.last_trace["fusion_seconds"] = (
                time.perf_counter() - start
            )

        # 4. 精细重排序
        if self.method == "rerank" and results:

            original = results
            candidates = results[:self.rerank_top_n]

            start = time.perf_counter()

            try:
                reranker = self.get_reranker()

                ranked = reranker.rerank(
                    query, candidates
                )

                # 保留未参与精排的尾部文档
                results = (
                    ranked
                    + original[self.rerank_top_n:]
                )

                self.last_trace["rerank_fallback"] = False

            except Exception as exc:

                if not self.allow_fallback:
                    raise

                logger.warning(
                    "Reranking failed: %s",
                    type(exc).__name__,
                )

                results = original

                self.last_trace["rerank_fallback"] = True

            finally:
                self.last_trace["rerank_seconds"] = (
                    time.perf_counter() - start
                )

            self.last_trace["rerank_candidates"] = len(
                candidates
            )

        self.last_trace["total_seconds"] = (
            time.perf_counter() - total_start
        )

        return results[:top_k]


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--query", required=True)

    parser.add_argument(
        "--collection", default="knowledge_v1"
    )

    parser.add_argument(
        "--method",
        choices=[
            "exact", "ann", "keyword",
            "hybrid", "rerank"
        ],
        default="rerank",
    )

    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--rerank-n", type=int, default=10)
    parser.add_argument("--use-ann", action="store_true")
    parser.add_argument("--force-index", action="store_true")

    args = parser.parse_args()

    retriever = AdvancedRetriever(
        collection=args.collection,
        method=args.method,
        rerank_top_n=args.rerank_n,
        use_ann=args.use_ann,
        force_index=args.force_index,
        allow_fallback=True,
    )

    results = retriever.search(
        args.query, args.top_k
    )

    for rank, doc in enumerate(results, 1):

        print(f"\nRank {rank}")
        print("Document:", doc["doc_id"])
        print("Content:", doc["text"])

        for key in [
            "score", "rrf_score", "rerank_score"
        ]:
            if key in doc:
                print(key, doc[key])

    print("\n===== Retrieval Trace =====")

    for key, value in retriever.last_trace.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
