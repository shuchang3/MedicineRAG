
import json
import time

from pathlib import Path
from threading import Lock

from rag.config import (
    RAG_ENABLED,
    RAG_METHOD,
    RAG_TOP_K,
    RAG_RERANK_N,
    RAG_ALLOW_FREE_TEXT,
)

from rag.advanced_retriever import AdvancedRetriever
from rag.context import ContextBuilder
from rag.generation import RAGGenerator
from rag.validation import finalize_answer
from rag.safety import (
    SafetyGuard,
    DISCLAIMER,
    INSUFFICIENT,
)


ROOT = Path(__file__).resolve().parents[1]


def load_jsonl(path):
    with path.open("r", encoding="utf-8-sig") as f:
        return [
            json.loads(line)
            for line in f
            if line.strip()
        ]


def knowledge_retriever(method):
    return AdvancedRetriever(
        collection="knowledge_v1", method=method,
        dense_top_k=30, keyword_top_k=30, rerank_top_n=RAG_RERANK_N,
        rrf_k=60, use_ann=False, allow_fallback=True,
    )


class RAGService:

    def __init__(self):

        self.guard = SafetyGuard()
        self.context_builder = ContextBuilder()
        self.generator = RAGGenerator()

        self.retriever = knowledge_retriever(RAG_METHOD)

        # 避免多个请求同时操作同一个本地模型
        self.retrieval_lock = Lock()

        docs = load_jsonl(
            ROOT / "evals/datasets/knowledge_corpus.jsonl"
        )

        self.approved_documents = {
            d["doc_id"]: d
            for d in docs
            if d["source_type"] == "knowledge"
        }

        questions = load_jsonl(
            ROOT / "evals/datasets/generation_questions.jsonl"
        )

        self.approved_questions = {
            q["question"].strip()
            for q in questions
            if q.get("external_api_allowed") is True
            and q["category"] == "knowledge"
        }

    def finalize(self, answer, evidence):
        return finalize_answer(answer, evidence, self.guard)

    def stream(self, question, public_only=False):

        start = time.perf_counter()

        retrieved_ids = []
        retrieval_seconds = 0.0

        def done(status, answer, citations=None):

            return {
                "type": "done",
                "status": status,
                "answer": answer,
                "citations": citations or [],
                "retrieved_doc_ids": retrieved_ids,
                "disclaimer": DISCLAIMER,
                "retrieval_seconds": retrieval_seconds,
                "total_seconds": (
                    time.perf_counter() - start
                ),
            }

        if not isinstance(question, str):
            yield {"type": "error", "message": "问题格式错误"}
            return

        question = question.strip()

        if not question or len(question) > 1000:
            yield {"type": "error", "message": "问题长度不合法"}
            return

        blocked = self.guard.check_knowledge_request(
            question, enabled=RAG_ENABLED, public_only=public_only,
            approved_questions=self.approved_questions, allow_free_text=RAG_ALLOW_FREE_TEXT,
        )
        if blocked:
            if blocked["status"] == "error":
                yield {"type": "error", "message": blocked["answer"]}
            else:
                yield done(blocked["status"], blocked["answer"])
            return

        try:

            # 3. 混合检索
            yield {
                "type": "status",
                "message": "正在检索医学知识库……",
            }

            retrieval_start = time.perf_counter()

            with self.retrieval_lock:
                documents = self.retriever.search(
                    question,
                    top_k=RAG_TOP_K,
                )

            retrieval_seconds = (
                time.perf_counter() - retrieval_start
            )

            retrieved_ids = [
                d["doc_id"] for d in documents
            ]

            # 4. 组装允许外发的上下文
            evidence = self.context_builder.build(
                documents,
                self.approved_documents,
            )

            if not evidence:
                yield done(
                    "no_answer", INSUFFICIENT
                )
                return

            # 5. 流式生成
            yield {
                "type": "status",
                "message": "已获得证据，正在生成回答……",
            }

            parts = []

            for text in self.generator.stream(
                question, evidence
            ):
                parts.append(text)

                yield {
                    "type": "delta",
                    "text": text,
                    "provisional": True,
                }

            # 6. 输出与引用校验
            status, answer, citations = self.finalize(
                "".join(parts),
                evidence,
            )

            # 7. 返回正式结果
            yield done(
                status, answer, citations
            )

        except Exception as exc:

            yield {
                "type": "error",
                "message": "知识问答执行失败，请检查服务配置。",
                "error_type": type(exc).__name__,
            }
