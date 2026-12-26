
import argparse

from rag.keyword import tokenize_document
from rag.vector_store import VectorStore


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--collection", choices=["knowledge_v1", "knowledge_p6_local"], required=True)
    args = parser.parse_args()
    store = VectorStore()

    with store.connect() as conn:

        rows = conn.execute("""
            SELECT collection, doc_id,
                   chunk_index, content
            FROM rag.chunks
            WHERE collection = %s
        """, (args.collection,)).fetchall()

        updates = [
            (
                tokenize_document(row["content"]),
                row["collection"],
                row["doc_id"],
                row["chunk_index"],
                row["content"],
            )
            for row in rows
        ]

        if updates:
            with conn.cursor() as cur:
                cur.executemany("""
                    UPDATE rag.chunks
                    SET keyword_tokens = %s
                    WHERE collection = %s
                      AND doc_id = %s
                      AND chunk_index = %s
                      AND content = %s
                """, updates)

    print("Keyword index backfill completed.")
    print("Processed chunks:", len(rows))


if __name__ == "__main__":
    main()
