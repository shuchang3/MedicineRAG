-- Bootstrap a new database only. Existing collections are not replaced.
CREATE EXTENSION IF NOT EXISTS vector;
CREATE SCHEMA IF NOT EXISTS rag;

CREATE TABLE IF NOT EXISTS rag.documents (
    collection text NOT NULL,
    doc_id text NOT NULL,
    source_type text NOT NULL,
    source_ref text NOT NULL,
    content text NOT NULL,
    content_hash text NOT NULL,
    index_version text NOT NULL,
    metadata jsonb NOT NULL DEFAULT '{}',
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (collection, doc_id)
);

CREATE TABLE IF NOT EXISTS rag.chunks (
    collection text NOT NULL,
    doc_id text NOT NULL,
    chunk_index integer NOT NULL CHECK (chunk_index >= 0),
    chunk_id text NOT NULL,
    content text NOT NULL,
    token_count integer NOT NULL CHECK (token_count > 0),
    content_hash text NOT NULL,
    embedding vector(1024) NOT NULL,
    keyword_tokens text NOT NULL DEFAULT '',
    search_vector tsvector GENERATED ALWAYS AS (to_tsvector('simple', keyword_tokens)) STORED,
    PRIMARY KEY (collection, doc_id, chunk_index),
    UNIQUE (collection, chunk_id),
    FOREIGN KEY (collection, doc_id) REFERENCES rag.documents ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_rag_doc_source ON rag.documents(collection, source_type);
CREATE INDEX IF NOT EXISTS idx_rag_chunks_fts ON rag.chunks USING gin(search_vector);
CREATE INDEX IF NOT EXISTS idx_rag_chunks_hnsw ON rag.chunks
    USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 128);

CREATE TABLE IF NOT EXISTS rag.ingest_log (
    job_id bigserial PRIMARY KEY,
    collection text NOT NULL,
    status text NOT NULL CHECK (status IN ('running', 'success', 'failed')),
    started_at timestamptz NOT NULL DEFAULT now(),
    finished_at timestamptz,
    stats jsonb NOT NULL DEFAULT '{}',
    error_type text
);
