
import os
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import numpy as np
import torch
from FlagEmbedding import FlagReranker

from rag.config import MODEL_CPU_THREADS


class RerankerService:

    def __init__(self):

        default_path = (
            Path.home()
            / "projects/medical-ai/models"
            / "bge-reranker-v2-m3"
        )

        path = Path(
            os.getenv("RERANKER_MODEL_PATH")
            or default_path
        ).expanduser()

        if not path.is_dir():
            raise FileNotFoundError(path)

        torch.set_num_threads(
            min(MODEL_CPU_THREADS, os.cpu_count() or 1)
        )

        print("Loading local reranker...")

        self.model = FlagReranker(
            str(path),
            use_fp16=False,
            devices="cpu",
        )

    def rerank(self, query, documents):

        if not documents:
            return []

        pairs = [
            [query, doc["text"]]
            for doc in documents
        ]

        scores = self.model.compute_score(
            pairs,
            batch_size=4,
            max_length=384,
            normalize=True,
        )

        scores = np.atleast_1d(scores)

        if (
            len(scores) != len(documents)
            or not np.isfinite(scores).all()
        ):
            raise ValueError("Invalid reranker scores")

        ranked = [
            {
                **doc,
                "rerank_score": float(score),
            }
            for doc, score in zip(documents, scores)
        ]

        return sorted(
            ranked,
            key=lambda x: (
                -x["rerank_score"], x["doc_id"]
            ),
        )
