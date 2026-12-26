
import numpy as np
import psycopg

from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from pgvector.psycopg import register_vector
from rag.keyword import tokenize_document

from rag.config import (
    POSTGRES_CONFIG,
    INDEX_VERSION,
)


class VectorStore:

    def connect(self):
        conn = psycopg.connect(
            **POSTGRES_CONFIG,
            row_factory=dict_row,
        )

        try:
            register_vector(conn)
            return conn
        except Exception:
            conn.close()
            raise

    def get_state(self, conn, collection):
        rows = conn.execute(
            """
            SELECT doc_id, content_hash, index_version
            FROM rag.documents
            WHERE collection = %s
            """,
            (collection,),
        ).fetchall()

        return {
            row["doc_id"]: row for row in rows
        }

    def upsert_document(
        self, conn, collection, document, chunks, vectors
    ):

        if len(chunks) != len(vectors):
            raise ValueError("Chunk/vector count mismatch")

        # 新增文档，或更新已存在的文档
        conn.execute(
            """
            INSERT INTO rag.documents (
                collection, doc_id,
                source_type, source_ref,
                content, content_hash,
                index_version, metadata
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (collection, doc_id)
            DO UPDATE SET
                source_type = EXCLUDED.source_type,
                source_ref = EXCLUDED.source_ref,
                content = EXCLUDED.content,
                content_hash = EXCLUDED.content_hash,
                index_version = EXCLUDED.index_version,
                metadata = EXCLUDED.metadata,
                updated_at = NOW()
            """,
            (
                collection,
                document.doc_id,
                document.source_type,
                document.source_ref,
                document.text,
                document.content_hash,
                INDEX_VERSION,
                Jsonb(document.metadata),
            ),
        )

        # 仅清理这个文档的旧切片
        conn.execute(
            """
            DELETE FROM rag.chunks
            WHERE collection = %s AND doc_id = %s
            """,
            (collection, document.doc_id),
        )



        rows = [
        (
            collection,
            chunk.doc_id,
            chunk.chunk_index,
            chunk.chunk_id,
            chunk.text,
            chunk.token_count,
            chunk.content_hash,
            np.asarray(vector, dtype=np.float32),
            tokenize_document(chunk.text),
        )
        for chunk, vector in zip(chunks, vectors)
        ]

        with conn.cursor() as cur:
            cur.executemany(
            """
                INSERT INTO rag.chunks (
                    collection, doc_id, chunk_index,
                    chunk_id, content, token_count,
                    content_hash, embedding,
                    keyword_tokens
                )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
        """,
        rows,
    )

    def delete_missing(self, conn, collection, active_ids):

        if not active_ids:
            raise ValueError("Refusing empty snapshot deletion")

        result = conn.execute(
            """
            DELETE FROM rag.documents
            WHERE collection = %s
              AND NOT (doc_id = ANY(%s::text[]))
            """,
            (collection, list(active_ids)),
        )

        return result.rowcount

    def search(self, collection, query_vector, top_k=10):

        if top_k <= 0:
            raise ValueError("Invalid top_k")

        query_vector = np.asarray(
            query_vector, dtype=np.float32
        )

        with self.connect() as conn:

            rows = conn.execute(
                """
                WITH scored AS (
                    SELECT
                        c.doc_id,
                        c.chunk_id,
                        c.chunk_index,
                        c.content AS text,
                        d.source_type,
                        d.source_ref,
                        d.metadata,
                        c.embedding <=> %s AS distance
                    FROM rag.chunks c
                    JOIN rag.documents d
                        USING (collection, doc_id)
                    WHERE c.collection = %s
                      AND d.index_version = %s
                ),
                best_chunks AS (
                    SELECT DISTINCT ON (doc_id) *
                    FROM scored
                    ORDER BY
                        doc_id, distance, chunk_index
                )
                SELECT
                    doc_id, chunk_id, text,
                    source_type, source_ref, metadata,
                    1 - distance AS score
                FROM best_chunks
                ORDER BY distance, doc_id
                LIMIT %s
                """,
                (
                    query_vector,
                    collection,
                    INDEX_VERSION,
                    top_k,
                ),
            ).fetchall()

        return rows

    def start_job(self, collection):

        with self.connect() as conn:
            row = conn.execute(
                """
                INSERT INTO rag.ingest_log (
                    collection, status
                )
                VALUES (%s, 'running')
                RETURNING job_id
                """,
                (collection,),
            ).fetchone()

            return row["job_id"]

    def finish_job(
        self, conn, job_id, status,
        stats=None, error_type=None
    ):

        conn.execute(
            """
            UPDATE rag.ingest_log
            SET status = %s,
                stats = %s,
                error_type = %s,
                finished_at = NOW()
            WHERE job_id = %s
            """,
            (
                status,
                Jsonb(stats or {}),
                error_type,
                job_id,
            ),
        )
