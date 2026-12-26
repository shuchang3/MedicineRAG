
import json

from rag.config import RAG_CONTEXT_MAX_CHARS


class ContextBuilder:

    def __init__(self, max_chars=RAG_CONTEXT_MAX_CHARS):
        self.max_chars = max_chars

    def build(self, documents, approved_documents):

        evidence = []
        seen = set()

        for doc in documents:

            doc_id = doc["doc_id"]
            chunk_id = doc["chunk_id"]
            text = doc["text"].strip()

            if not text or (doc_id, chunk_id) in seen:
                continue

            # 只允许经过审核的公开知识进入云端 Prompt
            approved = approved_documents.get(doc_id)

            if (
                not approved
                or doc.get("source_type") != "knowledge"
                or doc.get("source_ref") != approved["source_ref"]
                or text not in approved["text"]
            ):
                continue

            item = {
                "citation_id": f"S{len(evidence) + 1}",
                "doc_id": doc_id,
                "chunk_id": chunk_id,
                "source_ref": doc["source_ref"],
                "text": text,
            }

            candidate = evidence + [item]

            serialized = json.dumps(
                candidate, ensure_ascii=False
            )

            if len(serialized) > self.max_chars:
                continue

            evidence.append(item)
            seen.add((doc_id, chunk_id))

        return evidence
