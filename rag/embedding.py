
import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import numpy as np
import torch

from FlagEmbedding import BGEM3FlagModel
from transformers import AutoTokenizer

from rag.config import (
    EMBEDDING_MODEL_PATH,
    EMBEDDING_DIM,
    MODEL_CPU_THREADS,
    MODEL_BATCH_SIZE,
    MODEL_MAX_LENGTH,
)


class EmbeddingService:

    def __init__(self):

        if not EMBEDDING_MODEL_PATH.is_dir():
            raise FileNotFoundError(EMBEDDING_MODEL_PATH)

        torch.set_num_threads(
            min(MODEL_CPU_THREADS, os.cpu_count() or 1)
        )

        print("Loading local embedding model...")

        self.model = BGEM3FlagModel(
            str(EMBEDDING_MODEL_PATH),
            use_fp16=False,
            devices="cpu",
        )

        self.tokenizer = AutoTokenizer.from_pretrained(
            str(EMBEDDING_MODEL_PATH),
            local_files_only=True,
            use_fast=True,
        )

    def encode(self, texts):

        if not texts or any(not t.strip() for t in texts):
            raise ValueError("Invalid input texts")

        vectors = self.model.encode(
            texts,
            batch_size=MODEL_BATCH_SIZE,
            max_length=MODEL_MAX_LENGTH,
            return_dense=True,
            return_sparse=False,
            return_colbert_vecs=False,
        )["dense_vecs"]

        vectors = np.asarray(
            vectors, dtype=np.float32
        )

        if vectors.shape != (len(texts), EMBEDDING_DIM):
            raise ValueError("Unexpected embedding shape")

        norms = np.linalg.norm(
            vectors, axis=1, keepdims=True
        )

        if not np.isfinite(vectors).all() or np.any(norms == 0):
            raise ValueError("Invalid embedding vectors")

        return vectors / norms

    def encode_query(self, query):
        return self.encode([query])[0]
