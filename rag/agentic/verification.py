"""Deterministic checks surrounding the two model decisions."""
import re

from .schemas import CitationAssessment, EvidenceAssessment
from .state import Assessment


def resolve_assessment(result: EvidenceAssessment, aspects: dict, evidence: list[dict]):
    by_id = {e["citation_id"]: e["text"] for e in evidence}
    if len(result.items) != len(aspects) or {i.aspect_id for i in result.items} != set(aspects):
        raise ValueError("Incomplete or duplicate aspect IDs")
    supports = {}
    for item in result.items:
        if item.verdict == "supported":
            if item.citation_id not in by_id or item.quote not in by_id[item.citation_id]:
                raise ValueError("Evidence quote is not grounded in its citation")
            supports[aspects[item.aspect_id]] = item.citation_id
    return Assessment(supports, conflict=any(i.verdict == "conflict" for i in result.items))


# P3 emits one sentence with exactly one trailing source per line.
# Allow the full stop on either side of its marker, never a second uncited sentence.
CLAIM = re.compile(r"([^\[\]。！？!?；;\r\n]+?)\s*[。！？!?]?\s*\[(S[1-9]\d*)\][。！？!?]?")


def pair_claims(answer: str, citations: list[dict]) -> list[dict]:
    by_id = {item["citation_id"]: item["text"] for item in citations}
    pairs = []
    for line in answer.splitlines():
        if not line.strip():
            continue
        match = CLAIM.fullmatch(line.strip())
        if not match or match[2] not in by_id or not match[1].strip():
            return []
        pairs.append({"claim_id": f"c{len(pairs) + 1}", "claim": match[1].strip(),
                      "citation_id": match[2], "evidence": by_id[match[2]]})
    return pairs if 1 <= len(pairs) <= 12 else []


def all_supported(result: CitationAssessment, pairs: list[dict]) -> bool:
    expected = {pair["claim_id"]: pair for pair in pairs}
    if len(result.items) != len(pairs) or {i.claim_id for i in result.items} != set(expected):
        return False
    for item in result.items:
        pair = expected[item.claim_id]
        if (item.verdict != "supported" or item.citation_id != pair["citation_id"]
                or not item.quote or item.quote not in pair["evidence"]):
            return False
    return True
