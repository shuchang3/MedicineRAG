"""Local knowledge_v1 retrieval for the standalone LangGraph workflow."""
from rag.config import RAG_ENABLED, RAG_TOP_K
from rag.query_rewrite import rewrite_for_gap
from rag.service import RAGService, knowledge_retriever

from .policy import analyze, assess, extract_answer
from .state import KnowledgeDeps, SearchResult, Strategy


class KnowledgeRetriever:
    """One immutable strategy per retriever. Share the legacy service's lock and model."""

    def __init__(self, service: RAGService):
        self.service = service
        base = service.retriever
        if base.collection != "knowledge_v1":
            raise ValueError("Expected the public knowledge collection")
        self.retrievers = {
            method: base if base.method == method and not base.use_ann
            else knowledge_retriever(method)
            for method in ("keyword", "hybrid")
        }

    def search(self, query: str, strategy: Strategy) -> SearchResult:
        with self.service.retrieval_lock:
            retriever = self.retrievers[strategy]
            if retriever.collection != "knowledge_v1" or retriever.method != strategy:
                raise ValueError("Unexpected knowledge retriever configuration")
            if (strategy == "hybrid" and retriever is not self.service.retriever
                    and retriever.embedder is None):
                retriever.embedder = self.service.retriever.get_embedder()
            hits = retriever.search(query, top_k=RAG_TOP_K)
            return SearchResult(hits, dict(retriever.last_trace))


def local_dependencies(service: RAGService) -> KnowledgeDeps:
    """Real retrieval and local extractive output. Never call the legacy generator."""
    return KnowledgeDeps(
        enabled=RAG_ENABLED,
        approved_questions=frozenset(service.approved_questions),
        approved_documents=service.approved_documents,
        analyze=analyze, search=KnowledgeRetriever(service).search,
        assess=assess, rewrite=rewrite_for_gap, generate=extract_answer,
    )
