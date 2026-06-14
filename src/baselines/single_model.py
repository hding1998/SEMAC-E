"""单模型基线：单个 Ollama 模型直接推理。"""
import time
from src.models.ollama_client import OllamaClient


class SingleModelBaseline:
    def __init__(self, model: str, timeout: int = 90, temperature: float = 0.0):
        self.model  = model
        self.client = OllamaClient(model, timeout=timeout, temperature=temperature)

    def predict(self, task: dict) -> dict:
        t0  = time.perf_counter()
        out = self.client.predict(task)
        return {
            "label":         out["label"],
            "confidence":    out["confidence"],
            "cascade_depth": 1,
            "agents_used":   [self.model],
            "all_outputs":   {self.model: out},
            "latency_ms":    (time.perf_counter() - t0) * 1000,
            "success":       out["success"],
        }
