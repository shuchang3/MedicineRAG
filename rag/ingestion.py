
import argparse
import time

from rag.config import INDEX_VERSION
from rag.loader import JSONLLoader
from rag.embedding import EmbeddingService
from rag.chunking import TokenChunker
from rag.vector_store import VectorStore


class IngestionPipeline:

    def __init__(self):
        self.loader = JSONLLoader()
        self.store = VectorStore()

    def ingest(self, path, collection, sync=False):

        documents = self.loader.load(path)
        active_ids = {doc.doc_id for doc in documents}

        stats = {
            "total": len(documents),
            "inserted": 0,
            "updated": 0,
            "skipped": 0,
            "deleted": 0,
            "chunks_written": 0,
        }

        start = time.perf_counter()
        job_id = self.store.start_job(collection)

        try:

            with self.store.connect() as conn:

                # 同一个 collection 的摄取任务串行执行
                conn.execute(
                    """
                    SELECT pg_advisory_xact_lock(
                        hashtext(%s)::bigint
                    )
                    """,
                    (f"rag:{collection}",),
                )

                existing = self.store.get_state(
                    conn, collection
                )

                # 防止同一集合混入不同版本的向量
                if not sync:
                    stale_ids = [
                        doc_id
                        for doc_id, old in existing.items()
                        if old["index_version"] != INDEX_VERSION
                        and doc_id not in active_ids
                    ]

                    if stale_ids:
                        raise ValueError(
                            "Index version changed; "
                            "re-ingest the full collection"
                        )

                pending = []

                for doc in documents:

                    old = existing.get(doc.doc_id)

                    unchanged = (
                        old is not None
                        and old["content_hash"] == doc.content_hash
                        and old["index_version"] == INDEX_VERSION
                    )

                    if unchanged:
                        stats["skipped"] += 1
                    else:
                        pending.append((doc, old is not None))

                print("Documents:", len(documents))
                print("Need embedding:", len(pending))
                print("Skipped:", stats["skipped"])

                # 只有存在新增或修改文档时才加载模型
                if pending:

                    embedder = EmbeddingService()
                    chunker = TokenChunker(embedder.tokenizer)

                    # 每16篇文档为一个处理批次
                    for start_index in range(0, len(pending), 16):

                        batch = pending[
                            start_index:start_index + 16
                        ]

                        prepared = []
                        all_chunks = []

                        for doc, is_update in batch:
                            chunks = chunker.split(doc)

                            prepared.append(
                                (doc, is_update, chunks)
                            )

                            all_chunks.extend(chunks)

                        vectors = embedder.encode(
                            [chunk.text for chunk in all_chunks]
                        )

                        offset = 0

                        for doc, is_update, chunks in prepared:

                            count = len(chunks)

                            self.store.upsert_document(
                                conn,
                                collection,
                                doc,
                                chunks,
                                vectors[offset:offset + count],
                            )

                            offset += count

                            key = (
                                "updated" if is_update
                                else "inserted"
                            )

                            stats[key] += 1
                            stats["chunks_written"] += count

                        print(
                            f"Processed: "
                            f"{min(start_index + 16, len(pending))}"
                            f"/{len(pending)}"
                        )

                # 只有明确要求完整快照同步时才删除
                if sync:
                    stats["deleted"] = self.store.delete_missing(
                        conn, collection, active_ids
                    )

                stats["elapsed_seconds"] = round(
                    time.perf_counter() - start, 3
                )

                self.store.finish_job(
                    conn, job_id, "success", stats
                )

            # 退出连接上下文后，事务已经提交
            print("\n===== Ingestion Summary =====")

            for key, value in stats.items():
                print(f"{key}: {value}")

            return stats

        except (Exception, KeyboardInterrupt) as exc:

            # 主摄取事务已经回滚，独立记录失败状态
            with self.store.connect() as conn:
                self.store.finish_job(
                    conn,
                    job_id,
                    "failed",
                    error_type=type(exc).__name__,
                )

            raise


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input", required=True
    )

    parser.add_argument(
        "--collection", required=True
    )

    parser.add_argument(
        "--sync",
        action="store_true",
        help="Sync a complete snapshot, including deletions",
    )

    args = parser.parse_args()

    pipeline = IngestionPipeline()

    pipeline.ingest(
        args.input,
        args.collection,
        args.sync,
    )


if __name__ == "__main__":
    main()
