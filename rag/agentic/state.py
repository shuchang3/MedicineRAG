"""Public input/output and request-local state of the knowledge graph."""
from dataclasses import dataclass
from typing import Callable, Literal, TypedDict

Strategy = Literal["keyword", "hybrid"]


@dataclass(frozen=True)
class Analysis:
    aspects: tuple[str, ...]
    initial_strategy: Strategy
    topic: str = ""


@dataclass(frozen=True)
class Assessment:
    # One supporting citation per covered aspect.
    supports: dict[str, str]
    conflict: bool = False


@dataclass(frozen=True)
class SearchResult:
    documents: list[dict]
    trace: dict[str, int | float]


@dataclass(frozen=True)
class KnowledgeDeps:
    enabled: bool
    approved_questions: frozenset[str]
    approved_documents: dict[str, dict]
    analyze: Callable[[str], Analysis]
    search: Callable[[str, Strategy], list[dict] | SearchResult]
    assess: Callable[[str, Analysis, list[dict]], Assessment]
    rewrite: Callable[[str, Analysis, tuple[str, ...]], str]
    generate: Callable[[str, list[dict]], str]
    check_support: Callable[[str, list[dict]], bool] | None = None
    progress: Callable[[dict], None] | None = None
    retry_demo: bool = False


class KnowledgeInput(TypedDict):
    question: str
    public_only: bool


class Round(TypedDict):
    attempt: int
    strategy: Strategy
    candidates: int
    evidence_count: int
    missing_count: int
    seconds: float
    trace: dict[str, int | float]
    evidence_doc_ids: list[str]


class KnowledgeOutput(TypedDict):
    status: str
    answer: str
    citations: list[dict]
    stop_reason: str
    attempts: int
    rounds: list[Round]
    retrieval_seconds: float
    retrieved_doc_ids: list[str]


class KnowledgeState(KnowledgeInput, KnowledgeOutput, total=False):
    original_question: str
    query: str
    seen_queries: list[str]
    strategy: Strategy
    analysis: Analysis
    assessment: Assessment
    missing_aspects: tuple[str, ...]
    evidence: list[dict]
    draft: str
