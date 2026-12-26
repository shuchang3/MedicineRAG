
import argparse
import time

from rag.embedding import EmbeddingService
from rag.vector_store import VectorStore


class PGVectorRetriever:

    def __init__(
        self, collection="knowledge_v1",
        embedder=None, store=None
    ):

        self.collection = collection
        self.embedder = (
            embedder if embedder is not None
            else EmbeddingService()
        )

        self.store = (
            store if store is not None
            else VectorStore()
        )

    def search(self, query, top_k=10):

        if not query.strip():
            raise ValueError("Empty query")

        query_vector = self.embedder.encode_query(query)

        return self.store.search(
            collection=self.collection,
            query_vector=query_vector,
            top_k=top_k,
        )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--query", required=True
    )

    parser.add_argument(
        "--collection", default="knowledge_v1"
    )

    parser.add_argument(
        "--top-k", type=int, default=5
    )

    args = parser.parse_args()

    retriever = PGVectorRetriever(
        collection=args.collection
    )

    start = time.perf_counter()

    results = retriever.search(
        args.query,
        top_k=args.top_k,
    )

    print("\n===== Search Results =====")

    for rank, doc in enumerate(results, 1):
        print(f"\nRank {rank}")
        print("Document:", doc["doc_id"])
        print("Chunk:", doc["chunk_id"])
        print(f"Similarity: {doc['score']:.6f}")
        print("Content:", doc["text"])
        print("Source:", doc["source_ref"])

    print(
        f"\nSearch latency: "
        f"{time.perf_counter() - start:.3f}s"
    )


if __name__ == "__main__":
    main()
