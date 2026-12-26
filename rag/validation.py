"""Shared output safety and citation-format checks for both RAG paths."""
import re

from rag.safety import INSUFFICIENT, SafetyGuard


def finalize_answer(answer: str, evidence: list[dict], guard: SafetyGuard):
    answer = answer.strip()

    if answer == INSUFFICIENT:
        return "no_answer", answer, []

    if not guard.check_output(answer):
        return "output_blocked", (
            "生成内容未通过安全检查，"
            "请咨询专业医生。"
        ), []

    # 构建本次允许使用的引用编号
    citation_map = {
        item["citation_id"]: item
        for item in evidence
    }

    # 提取回答中的引用标记
    references = re.findall(
        r"\[(S[^\]]*)\]", answer
    )

    references = list(dict.fromkeys(references))

    if not references or any(
        ref not in citation_map
        for ref in references
    ):
        return "invalid_citation", INSUFFICIENT, []

    # 每个实质性段落至少应有一个引用
    paragraphs = [
        p.strip()
        for p in re.split(r"\n\s*\n", answer)
        if p.strip()
    ]

    if any(
        not re.search(r"\[S\d+\]", p)
        for p in paragraphs
    ):
        return "invalid_citation", INSUFFICIENT, []

    citations = [
        citation_map[ref]
        for ref in references
    ]

    return "answered", answer, citations
