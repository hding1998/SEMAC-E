"""
E-CER：嵌入增强的能力专家路由（Embedding-augmented Capability Expert Routing）

创新点（vs 原始规则路由）：
1. 使用 bge-m3 将每个智能体的"能力画像"嵌入向量空间
2. 对输入任务同样嵌入，计算任务-能力余弦相似度
3. 将 top-K 相似度最高的智能体路由到该任务
4. 支持按领域（power/general）动态调整能力画像
"""
import logging
from typing import Optional

import numpy as np

from src.models.embedding_client import EmbeddingClient, cosine_sim

logger = logging.getLogger(__name__)

# 每个本地模型的能力画像描述
# 依据模型架构、训练数据和在各领域的已知优势设计
AGENT_PROFILES = {
    "qwen3.5:0.8b": (
        "Fast response, simple factual questions, binary classification, "
        "quick pattern matching, short text analysis"
    ),
    "qwen3.5:2b": (
        "Balanced language understanding, sentiment analysis, factual QA, "
        "grammar checking, logical reasoning, general NLP tasks"
    ),
    "qwen3.5:9b": (
        "Advanced reasoning, complex classification, multi-step analysis, "
        "scientific knowledge, technical understanding"
    ),
    "qwen2.5:14b": (
        "Deep domain expertise, complex reasoning, power systems analysis, "
        "cybersecurity, advanced technical classification, high accuracy"
    ),
    "qwen2.5:3b": (
        "Chinese language tasks, technical terminology, structured analysis, "
        "domain-specific reasoning, moderate complexity"
    ),
    "qwen2.5:1.5b": (
        "Fast inference, simple classification, keyword matching, basic QA"
    ),
    "gemma2:2b": (
        "Scientific reasoning, structured data analysis, multi-step problem solving, "
        "diverse knowledge domains, robust to noise"
    ),
    "phi4-mini:3.8b": (
        "Technical analysis, engineering domain, power systems, mathematical reasoning, "
        "safety-critical decisions, precision-oriented tasks"
    ),
    "llama3.1:8b": (
        "General purpose reasoning, English language tasks, instruction following, "
        "diverse topic coverage, balanced performance"
    ),
    "llama3.2:3b": (
        "Efficient reasoning, English language, factual retrieval, short context tasks"
    ),
    "deepseek-r1:7b": (
        "Chain-of-thought reasoning, mathematical problems, logical deduction, "
        "step-by-step analysis, hard classification problems"
    ),
    "deepseek-r1:14b": (
        "Advanced chain-of-thought, complex power system analysis, "
        "cybersecurity incident classification, expert-level reasoning"
    ),
    "smollm:1.7b": (
        "Ultra-fast inference, simple binary decisions, lightweight classification"
    ),
    "qwen2.5-coder:1.5b": (
        "Code analysis, structured data, technical specifications, "
        "pattern recognition in logs and telemetry"
    ),
    "deepseek-r1:1.5b": (
        "Simple reasoning, basic factual questions, lightweight chain-of-thought"
    ),
}

# 任务类型到能力关键词的映射（用于规则回退）
TASK_KEYWORDS = {
    "power_cls":   ["power", "electrical", "grid", "sensor", "attack", "voltage", "energy"],
    "general_cls": ["sentiment", "grammar", "classification", "language"],
    "mcq":         ["question", "answer", "knowledge", "reasoning"],
    "boolqa":      ["reading", "passage", "boolean", "yes", "no"],
    "nli":         ["entailment", "inference", "logical", "relationship"],
}


class ECER:
    """
    嵌入增强能力路由器。

    路由策略：
    1. 如果嵌入模型可用：基于向量相似度路由（主路径）
    2. 如果嵌入模型不可用：基于规则的关键词路由（回退）
    """

    def __init__(self, agent_names: list[str],
                 embed_model: str = "bge-m3:latest",
                 top_k: int = None):
        self.agent_names  = agent_names
        self.top_k        = top_k or len(agent_names)   # 默认全部参与
        self._embedder    = EmbeddingClient(embed_model)
        self._use_embed   = self._embedder.available()
        self._profile_vecs: dict[str, np.ndarray] = {}

        if self._use_embed:
            logger.info("E-CER: embedding mode enabled")
            self._precompute_profiles()
        else:
            logger.warning("E-CER: embedding unavailable, using rule-based fallback")

    def _precompute_profiles(self):
        """预计算所有智能体的能力画像向量。"""
        for name in self.agent_names:
            profile = AGENT_PROFILES.get(name, name)
            self._profile_vecs[name] = self._embedder.embed(profile)
        logger.info(f"E-CER: precomputed profiles for {list(self._profile_vecs.keys())}")

    def route(self, task_text: str, task_type: str,
              domain: str = "general") -> list[str]:
        """
        根据任务文本返回排序后的智能体列表（最合适的排前）。
        返回 top_k 个智能体。
        """
        if self._use_embed and self._profile_vecs:
            return self._embed_route(task_text)
        return self._rule_route(task_type, domain)

    def _embed_route(self, task_text: str) -> list[str]:
        """基于余弦相似度的向量路由。"""
        task_vec  = self._embedder.embed(task_text[:512])
        sims      = {
            name: cosine_sim(task_vec, vec)
            for name, vec in self._profile_vecs.items()
        }
        ranked = sorted(sims.keys(), key=lambda k: sims[k], reverse=True)
        return ranked[: self.top_k]

    def _rule_route(self, task_type: str, domain: str) -> list[str]:
        """基于规则的关键词路由（回退方案）。"""
        # power 任务优先选择技术型模型
        if domain == "power":
            preferred = ["phi4-mini:3.8b", "qwen2.5:14b", "deepseek-r1:7b",
                         "gemma2:2b", "qwen3.5:2b", "qwen3.5:0.8b"]
        else:
            preferred = ["qwen3.5:2b", "gemma2:2b", "llama3.1:8b",
                         "phi4-mini:3.8b", "qwen3.5:0.8b"]

        # 只保留当前注册的智能体
        ordered = [a for a in preferred if a in self.agent_names]
        # 补充未在偏好列表中的
        ordered += [a for a in self.agent_names if a not in ordered]
        return ordered[: self.top_k]

    def get_routing_scores(self, task_text: str) -> dict[str, float]:
        """返回每个智能体的路由得分（用于可解释性分析）。"""
        if not self._use_embed or not self._profile_vecs:
            return {a: 1.0 / len(self.agent_names) for a in self.agent_names}
        task_vec = self._embedder.embed(task_text[:512])
        return {
            name: float(cosine_sim(task_vec, vec))
            for name, vec in self._profile_vecs.items()
        }
