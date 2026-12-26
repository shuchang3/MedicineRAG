
import hashlib
import json

from dataclasses import dataclass, field


def sha256_text(text: str) -> str:
    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


@dataclass
class Document:
    doc_id: str
    text: str
    source_type: str
    source_ref: str
    metadata: dict = field(default_factory=dict)

    @property
    def content_hash(self) -> str:
        payload = json.dumps(
            {
                "text": self.text,
                "source_type": self.source_type,
                "source_ref": self.source_ref,
                "metadata": self.metadata,
            },
            ensure_ascii=False,
            sort_keys=True,
        )

        return sha256_text(payload)


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    chunk_index: int
    text: str
    token_count: int

    @property
    def content_hash(self) -> str:
        return sha256_text(self.text)
