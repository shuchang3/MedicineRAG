
import json
from pathlib import Path

from rag.document import Document


class JSONLLoader:

    def load(self, path):
        path = Path(path)

        documents = []
        seen_ids = set()

        with path.open(
            "r", encoding="utf-8-sig"
        ) as f:

            for line_number, line in enumerate(f, 1):

                if not line.strip():
                    continue

                row = json.loads(line)

                doc_id = row["doc_id"]
                text = row["text"]

                if not isinstance(doc_id, str) or not doc_id.strip():
                    raise ValueError(
                        f"Invalid document ID at line {line_number}"
                    )

                if not isinstance(text, str) or not text.strip():
                    raise ValueError(
                        f"Empty text at line {line_number}"
                    )

                if doc_id in seen_ids:
                    raise ValueError(
                        f"Duplicate document ID: {doc_id}"
                    )

                seen_ids.add(doc_id)

                metadata = {
                    key: value
                    for key, value in row.items()
                    if key not in {
                        "doc_id",
                        "text",
                        "source_type",
                        "source_ref",
                    }
                }

                documents.append(
                    Document(
                        doc_id=doc_id,
                        text=text,
                        source_type=row["source_type"],
                        source_ref=row["source_ref"],
                        metadata=metadata,
                    )
                )

        if not documents:
            raise ValueError("Input corpus is empty")

        return documents
