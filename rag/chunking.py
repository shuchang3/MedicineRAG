
from rag.config import (
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    MODEL_MAX_LENGTH,
)

from rag.document import Chunk


class TokenChunker:

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.chunk_size = CHUNK_SIZE
        self.overlap = CHUNK_OVERLAP

        if not 0 <= self.overlap < self.chunk_size:
            raise ValueError("Invalid overlap")

        if not tokenizer.is_fast:
            raise ValueError(
                "Chunking requires a fast tokenizer"
            )

    def split(self, document):

        # 使用原文字符偏移量，避免 decode 改写原始文本
        encoded = self.tokenizer(
            document.text,
            add_special_tokens=False,
            return_offsets_mapping=True,
            truncation=False,
        )

        offsets = encoded["offset_mapping"]
        total_tokens = len(encoded["input_ids"])

        if total_tokens == 0:
            raise ValueError("Document has no tokens")

        chunks = []
        start = 0

        while start < total_tokens:

            end = min(
                start + self.chunk_size,
                total_tokens,
            )

            # 短文档完整保留，与 M1 检索基线一致
            if start == 0 and end == total_tokens:
                text = document.text
            else:
                char_start = offsets[start][0]
                char_end = offsets[end - 1][1]

                text = document.text[char_start:char_end]

            token_count = len(
                self.tokenizer(
                    text,
                    add_special_tokens=False,
                )["input_ids"]
            )

            model_token_count = len(
                self.tokenizer(
                    text,
                    add_special_tokens=True,
                )["input_ids"]
            )

            if not text.strip() or token_count == 0:
                raise ValueError("Empty chunk")

            if model_token_count > MODEL_MAX_LENGTH:
                raise ValueError(
                    "Chunk exceeds embedding input limit"
                )

            index = len(chunks)

            chunks.append(
                Chunk(
                    chunk_id=f"{document.doc_id}:{index:04d}",
                    doc_id=document.doc_id,
                    chunk_index=index,
                    text=text,
                    token_count=token_count,
                )
            )

            if end == total_tokens:
                break

            start = end - self.overlap

        return chunks
