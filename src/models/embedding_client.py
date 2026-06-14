"""
嵌入模型客户端（bge-m3）
用于 E-CER 的任务-能力向量相似度计算
"""
import logging
import numpy as np
from typing import Optional
import requests
from src.models.ollama_client import _ollama_embed, OLLAMA_BASE

logger = logging.getLogger(__name__)


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-9 or nb < 1e-9:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


class EmbeddingClient:
    """bge-m3 嵌入客户端，带本地缓存。"""

    def __init__(self, model: str = "bge-m3:latest"):
        self.model  = model
        self._cache: dict[str, np.ndarray] = {}

    def embed(self, text: str) -> np.ndarray:
        """返回 L2 归一化嵌入向量。缓存已计算结果。"""
        key = text[:256]   # 缓存键（截断以节省内存）
        if key in self._cache:
            return self._cache[key]
        try:
            raw = _ollama_embed(self.model, text[:1024])
            vec = np.array(raw, dtype=np.float32)
        except Exception as e:
            logger.warning(f"Embedding failed for text[:50]={text[:50]!r}: {e}")
            vec = np.zeros(1024, dtype=np.float32)

        norm = np.linalg.norm(vec)
        if norm > 1e-9:
            vec = vec / norm
        self._cache[key] = vec
        return vec

    def similarity(self, text_a: str, text_b: str) -> float:
        return cosine_sim(self.embed(text_a), self.embed(text_b))

    def batch_similarity(self, query: str, candidates: list[str]) -> list[float]:
        q_vec = self.embed(query)
        return [cosine_sim(q_vec, self.embed(c)) for c in candidates]

    def available(self) -> bool:
        """检查嵌入模型是否可用。"""
        try:
            v = self.embed("test")
            return len(v) > 0
        except Exception:
            return False
