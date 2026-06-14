"""
Ensemble-Vote 基线：多模型独立推理 + 多数投票（无通信、无权重）。
"""
import time
from collections import Counter
from src.models.ollama_client import OllamaClient


class EnsembleVoteBaseline:
    def __init__(self, agent_models: list[str], timeout: int = 90, temperature: float = 0.0):
        self.agents = {m: OllamaClient(m, timeout=timeout, temperature=temperature)
                       for m in agent_models}

    def predict(self, task: dict) -> dict:
        t0      = time.perf_counter()
        outputs = {m: client.predict(task) for m, client in self.agents.items()}

        votes   = Counter(o["label"] for o in outputs.values())
        label   = votes.most_common(1)[0][0]
        # 置信度 = 多数派的平均置信度
        conf    = float(sum(o["confidence"] for o in outputs.values()
                            if o["label"] == label) /
                        max(1, votes[label]))
        return {
            "label":         label,
            "confidence":    conf,
            "cascade_depth": 1,
            "agents_used":   list(outputs.keys()),
            "all_outputs":   outputs,
            "latency_ms":    (time.perf_counter() - t0) * 1000,
            "success":       label != "unknown",
        }
