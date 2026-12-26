
import numpy as np

from rag.config import INDEX_VERSION
from rag.keyword import tokenize_query
from rag.vector_store import VectorStore


ANN_SQL = """
WITH candidates AS MATERIALIZED (
    SELECT
        doc_id,
        chunk_id,
        chunk_index,
        content AS text,
        embedding <=> %s AS distance
    FROM rag.chunks
    WHERE collection = %s
    ORDER BY distance
    LIMIT %s
),
best AS (
    SELECT DISTINCT ON (c.doc_id)
        c.*,
        d.source_type,
        d.source_ref,
        d.metadata
    FROM candidates c
    JOIN rag.documents d
      ON d.collection = %s
     AND d.doc_id = c.doc_id
    WHERE d.index_version = %s
    ORDER BY c.doc_id, c.distance, c.chunk_index
)
SELECT
    doc_id, chunk_id, text,
    source_type, source_ref, metadata,
    1 - distance AS score
FROM best
ORDER BY distance, doc_id
LIMIT %s
"""


KEYWORD_SQL = """
WITH query AS (
    SELECT to_tsquery(
        'simple'::regconfig, %s
    ) AS terms
),
scored AS (
    SELECT
        c.doc_id,
        c.chunk_id,
        c.chunk_index,
        c.content AS text,
        d.source_type,
        d.source_ref,
        d.metadata,
        ts_rank_cd(
            c.search_vector, q.terms
        ) AS score
    FROM rag.chunks c
    JOIN rag.documents d
        USING (collection, doc_id)
    CROSS JOIN query q
    WHERE c.collection = %s
      AND d.index_version = %s
      AND c.search_vector @@ q.terms
),
best AS (
    SELECT DISTINCT ON (doc_id) *
    FROM scored
    ORDER BY doc_id, score DESC, chunk_index
)
SELECT *
FROM best
ORDER BY score DESC, doc_id
LIMIT %s
"""


class HybridVectorStore(VectorStore):

    def ann_search(
        self, collection, query_vector,
        top_k=30, force_index=False,
        explain=False,
    ):
        self.last_ann_fallback = False

        if not 1 <= top_k <= 250:
            raise ValueError("Invalid top_k")

        vector = np.asarray(
            query_vector, dtype=np.float32
        )

        # 多召回一些切片，减少去重后的数量损失
        candidate_limit = top_k * 4

        with self.connect() as conn:

            conn.execute(
                "SET LOCAL hnsw.ef_search = "
                + str(max(200, candidate_limit))
            )

            # 仅用于索引实验，生产环境默认关闭
            if force_index:
                conn.execute(
                    "SET LOCAL enable_seqscan = off"
                )

            params = (
                vector,
                collection,
                candidate_limit,
                collection,
                INDEX_VERSION,
                top_k,
            )

            if explain:
                return conn.execute(
                    "EXPLAIN (FORMAT JSON) " + ANN_SQL,
                    params,
                ).fetchone()

            rows = conn.execute(
                ANN_SQL, params
            ).fetchall()

        # 过滤、去重造成候选不足时回退到精确检索
        if len(rows) < top_k:
            self.last_ann_fallback = True
            return self.search(
                collection, vector, top_k
            )

        return rows

    def keyword_search(
        self, collection, query, top_k=30
    ):
        if top_k <= 0:
            raise ValueError("Invalid top_k")

        words = tokenize_query(query)

        if not words:
            return []

        # OR 查询，任意关键词匹配即可召回
        expression = " | ".join(words)

        with self.connect() as conn:
            return conn.execute(
                KEYWORD_SQL,
                (
                    expression,
                    collection,
                    INDEX_VERSION,
                    top_k,
                ),
            ).fetchall()
