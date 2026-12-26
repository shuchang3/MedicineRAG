"""Structured model output. Graph routing is deliberately not part of the schema."""
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)


Citation = Annotated[str, Field(pattern=r"^S[1-9]\d{0,2}$")]
Quote = Annotated[str, Field(min_length=1, max_length=3000)]


class AspectVerdict(StrictModel):
    aspect_id: str = Field(pattern=r"^a[1-9]\d?$")
    verdict: Literal["supported", "missing", "conflict"]
    citation_id: Citation | None
    quote: Quote | None

    @model_validator(mode="after")
    def check_support_fields(self):
        if self.verdict == "supported":
            if not self.citation_id or not self.quote:
                raise ValueError("A supported aspect needs a citation and a quote")
        elif self.citation_id is not None or self.quote is not None:
            raise ValueError("Unresolved aspects cannot provide support")
        return self


class EvidenceAssessment(StrictModel):
    items: list[AspectVerdict] = Field(min_length=1, max_length=12)


class ClaimVerdict(StrictModel):
    claim_id: str = Field(pattern=r"^c[1-9]\d?$")
    citation_id: Citation
    verdict: Literal["supported", "unsupported", "contradicted"]
    quote: Quote | None


class CitationAssessment(StrictModel):
    items: list[ClaimVerdict] = Field(min_length=1, max_length=12)
