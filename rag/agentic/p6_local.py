"""Offline-only P6 collection. Never inject these documents into a cloud workflow."""
from threading import RLock
from time import perf_counter

from rag.advanced_retriever import AdvancedRetriever
from rag.config import INDEX_VERSION, RAG_ENABLED, RAG_TOP_K, POSTGRES_CONFIG
from rag.loader import JSONLLoader
from rag.service import ROOT, load_jsonl
from rag.query_rewrite import rewrite_for_gap
from . import policy, expanded
from .graph import build_knowledge_graph
from .state import KnowledgeDeps, SearchResult

CORPUS = ROOT / "evals/datasets/p6_corpus.jsonl"
QUESTIONS = ROOT / "evals/datasets/p6_questions.jsonl"
CHALLENGE = ROOT / "evals/datasets/p6_challenge.jsonl"
COLLECTION = "knowledge_p6_local"


def dataset(*, challenge=False):
    docs, questions = load_jsonl(CORPUS), load_jsonl(QUESTIONS)
    if challenge:
        questions += load_jsonl(CHALLENGE)
    by_id = {d["doc_id"]: d for d in docs}
    if (not docs or not questions or len(by_id) != len(docs)
            or any(d["source_type"] != "knowledge" for d in docs)
            or any(x.get("external_api_allowed") is not False for x in docs + questions)
            or len({q["query_id"] for q in questions}) != len(questions)
            or len({q["question"] for q in questions}) != len(questions)
            or any(not set(q["relevant_doc_ids"]) <= by_id.keys() for q in questions)):
        raise ValueError("Invalid local-only data")
    return by_id, questions


class LocalKnowledge:
    def __init__(self, *, challenge=False):
        if POSTGRES_CONFIG["host"] not in ("127.0.0.1", "localhost", "::1"):
            raise ValueError("P6 requires local pgvector")
        self.docs, questions = dataset(challenge=challenge)
        public = load_jsonl(ROOT / "evals/datasets/generation_questions.jsonl")
        self.questions = frozenset(q["question"] for q in questions + public)
        self.lock = RLock()
        self.searchers = {s: AdvancedRetriever(collection=COLLECTION, method=s, use_ann=False,
                                               allow_fallback=False)
                          for s in ("hybrid", "keyword")}
        store = self.searchers["hybrid"].store
        with store.connect() as conn:
            state = store.get_state(conn, COLLECTION)
        if set(state) != set(self.docs) or any(
            state[d.doc_id]["content_hash"] != d.content_hash
            or state[d.doc_id]["index_version"] != INDEX_VERSION for d in JSONLLoader().load(CORPUS)
        ):
            raise RuntimeError("Index mismatch: ingest p6_corpus.jsonl into knowledge_p6_local")

    def search(self, query, method, rerank=False):
        with self.lock:
            searcher = self.searchers[method]
            docs = searcher.search(query, top_k=RAG_TOP_K)
            trace = dict(searcher.last_trace)
            if rerank and len(docs) > 1:
                start = perf_counter()
                docs = self.searchers["hybrid"].get_reranker().rerank(query, docs)
                trace.update(rerank_seconds=perf_counter() - start, rerank_candidates=len(docs))
            return SearchResult(docs, trace)

    def graph(self, arm, progress=None):
        if arm not in ("P5", "P6", "P6R"):
            raise ValueError("Unknown local arm")
        base = KnowledgeDeps(
            enabled=RAG_ENABLED, approved_questions=self.questions, approved_documents=self.docs,
            analyze=policy.analyze, assess=policy.assess, generate=policy.extract_answer,
            rewrite=rewrite_for_gap, progress=progress,
            search=lambda q, s: self.search(q, s, rerank=arm == "P6R"),
        )
        return build_knowledge_graph(base if arm == "P5" else expanded.upgrade(base))

    def run(self, question, arm="P6", *, public_only=False, progress=None):
        return self.graph(arm, progress).invoke({"question": question, "public_only": public_only},
                                               config={"recursion_limit": 24})
