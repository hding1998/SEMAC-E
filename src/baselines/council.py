"""
Council Mode 基线：异构共识机制。
- 所有智能体独立推理
- 若达到强共识（≥75% 一致）直接返回
- 否则置信度加权投票（无 STN 权重）
"""
import time
from collections import Counter
from src.models.ollama_client import OllamaClient


class CouncilBaseline:
    def __init__(self, agent_models: list[str], consensus_threshold: float = 0.75,
                 timeout: int = 90, temperature: float = 0.0):
        self.agents    = {m: OllamaClient(m, timeout=timeout, temperature=temperature)
                          for m in agent_models}
        self.threshold = consensus_threshold

    def predict(self, task: dict) -> dict:
        t0 = time.perf_counter()

        outputs = {m: client.predict(task) for m, client in self.agents.items()}
        votes   = Counter(o["label"] for o in outputs.values())
        label, top_cnt = votes.most_common(1)[0]

        consensus = top_cnt / len(outputs)
        if consensus >= self.threshold:
            # 强共识
            conf = float(sum(o["confidence"] for o in outputs.values()
                             if o["label"] == label) / max(1, top_cnt))
        else:
            # 置信度加权投票
            scores: dict[str, float] = {}
            for o in outputs.values():
                scores[o["label"]] = scores.get(o["label"], 0.0) + o["confidence"]
            total = sum(scores.values())
            label = max(scores, key=scores.get)
            conf  = scores[label] / total if total > 0 else 0.5

        return {
            "label":           label,
            "confidence":      conf,
            "cascade_depth":   1,
            "agents_used":     list(outputs.keys()),
            "all_outputs":     outputs,
            "consensus_rate":  consensus,
            "latency_ms":      (time.perf_counter() - t0) * 1000,
            "success":         label != "unknown",
        }
