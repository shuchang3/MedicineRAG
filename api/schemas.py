"""HTTP and streaming contracts. Private graph state never belongs in a response."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictStr


class Question(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    question: StrictStr = Field(min_length=1, max_length=1000, description="审核过的公开问题",
                                examples=["普通感冒一般会有哪些症状？"])
    public_only: StrictBool = Field(False, description="显式确认只使用公开资料，未确认时不调用模型")


class RetrievalRequest(Question):
    strategy: Literal["keyword", "hybrid"] = Field("hybrid", description="关键词检索或向量与关键词融合")
    top_k: int = Field(3, strict=True, ge=1, le=5)


class Citation(BaseModel):
    citation_id: str
    doc_id: str
    chunk_id: str
    text: str
    source_ref: str


class Document(BaseModel):
    doc_id: str
    disease: str
    text: str
    source_ref: str


class Catalog(BaseModel):
    collection: str
    total: int
    items: list[Document]


class Evaluation(BaseModel):
    subset: Literal["all", "challenge"]
    arm: Literal["P5", "P6", "P6R"]
    n: int
    correct: int
    hit1: float
    recall5: float
    rr5: float
    avg_total_ms: float


class Health(BaseModel):
    status: Literal["ok"] = "ok"
    service: Literal["MedicineRAG"] = "MedicineRAG"


class Readiness(BaseModel):
    status: Literal["ready"]
    collection: str
    active: int
    capacity: int
    embedding_loaded: bool
    reranker_loaded: bool


class Identified(BaseModel):
    request_id: str = Field(description="本次请求的唯一标识，与日志关联")


class Status(Identified):
    type: Literal["status"]
    message: str
    stage: str | None = None
    attempt: int | None = None


class Answer(Identified):
    type: Literal["done"]
    status: str = Field(description="业务结果，如 answered、no_answer、invalid_citation 或 external_api_blocked")
    answer: str
    citations: list[Citation]
    disclaimer: str
    retrieval_seconds: float = Field(ge=0, allow_inf_nan=False)
    total_seconds: float = Field(ge=0, allow_inf_nan=False)


class Failure(Identified):
    type: Literal["error"] = "error"
    code: str
    message: str


class Retrieved(Identified):
    strategy: Literal["keyword", "hybrid"]
    evidence: list[Citation]


class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str):
        super().__init__(code)
        self.status = status
        self.code = code
        self.message = message

    def event(self, request_id: str) -> Failure:
        return Failure(code=self.code, message=self.message, request_id=request_id)


def invalid_input():
    return ApiError(422, "invalid_request", "请求格式有误，请检查问题及参数。")


def service_error():
    return ApiError(502, "inference_failed", "知识检索或模型调用失败，请检查服务配置。")
