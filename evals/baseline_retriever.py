
import os
from pathlib import Path
from rag.config import EMBEDDING_MODEL_PATH

# 强制本地离线加载
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import numpy as np
import torch

from FlagEmbedding import BGEM3FlagModel


class BaselineRetriever:

    def __init__(self, model_path=None):

        self.model_path = Path(model_path or EMBEDDING_MODEL_PATH).expanduser().resolve()

        if not self.model_path.is_dir():
            raise FileNotFoundError(self.model_path)

        self.cpu_threads = min(4, os.cpu_count() or 1)
        self.max_length = 512
        self.batch_size = 4

        torch.set_num_threads(self.cpu_threads)

        print("Loading embedding model:", self.model_path)

        self.model = BGEM3FlagModel(
            str(self.model_path),
            use_fp16=False,
            devices="cpu",
        )

        self.documents = []
        self.doc_vectors = None

    def encode(self, texts):
        """批量生成归一化稠密向量。"""

        if not texts:
            raise ValueError("Empty texts")

        vectors = self.model.encode(
            texts,
            batch_size=self.batch_size,
            max_length=self.max_length,
            return_dense=True,
            return_sparse=False,
            return_colbert_vecs=False,
        )["dense_vecs"]

        vectors = np.asarray(
            vectors, dtype=np.float32
        )

        norms = np.linalg.norm(
            vectors, axis=1, keepdims=True
        )

        if not np.isfinite(vectors).all() or np.any(norms == 0):
            raise ValueError("Invalid embedding vectors")

        return vectors / norms

    def build_index(self, documents):
        """构建内存向量索引。"""

        if not documents:
            raise ValueError("Empty corpus")

        self.documents = list(documents)

        texts = [
            doc["text"]
            for doc in self.documents
        ]

        self.doc_vectors = self.encode(texts)

        print("Index built successfully.")
        print("Vector matrix:", self.doc_vectors.shape)

    def search(self, query, top_k=10):
        """使用余弦相似度检索 Top-K 文档。"""

        if self.doc_vectors is None:
            raise RuntimeError("Index not initialized")

        if not query.strip() or top_k <= 0:
            raise ValueError("Invalid query or top_k")

        query_vector = self.encode([query])[0]

        # 归一化向量的点积等于余弦相似度
        scores = self.doc_vectors @ query_vector

        indices = np.argsort(
            -scores, kind="stable"
        )[:top_k]

        return [
            {
                "doc_id": self.documents[idx]["doc_id"],
                "text": self.documents[idx]["text"],
                "score": float(scores[idx]),
            }
            for idx in indices
        ]
