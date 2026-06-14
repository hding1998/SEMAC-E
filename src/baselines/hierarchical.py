"""
Hierarchical 基线：经典主从架构。
- Worker（小模型）独立推理，提交候选答案
- Coordinator（最大模型）汇总并做最终决策
"""
import time
from src.models.ollama_client import OllamaClient, PROMPT_TEMPLATES


class HierarchicalBaseline:
    def __init__(self, worker_models: list[str], coordinator_model: str,
                 timeout: int = 90, temperature: float = 0.0):
        self.workers = {m: OllamaClient(m, timeout=timeout, temperature=temperature)
                        for m in worker_models}
        self.coordinator = OllamaClient(coordinator_model, timeout=timeout,
                                        temperature=temperature)

    def predict(self, task: dict) -> dict:
        t0 = time.perf_counter()

        # Step 1: Worker 推理
        worker_outputs = {m: client.predict(task) for m, client in self.workers.items()}

        # Step 2: 构造 Coordinator prompt（包含所有 worker 答案）
        answers_summary = "\n".join(
            f"  - Agent {m}: label={o['label']}, confidence={o['confidence']:.2f}"
            for m, o in worker_outputs.items()
        )
        coord_task = {
            "prompt_type": "power_cls" if task.get("domain") == "power" else "general_cls",
            "prompt_kwargs": {
                "text": (
                    f"Original task: {task.get('text', '')[:300]}\n\n"
                    f"Worker agents have provided these answers:\n{answers_summary}\n\n"
                    f"As the coordinator, synthesize these answers and provide the final classification."
                ),
                "task_desc": "Synthesize worker answers and make final decision",
                "categories": task["prompt_kwargs"].get(
                    "categories",
                    ", ".join(set(o["label"] for o in worker_outputs.values()))
                ),
            },
        }
        coord_out = self.coordinator.predict(coord_task)

        all_outputs = dict(worker_outputs)
        all_outputs[self.coordinator.model] = coord_out

        return {
            "label":         coord_out["label"],
            "confidence":    coord_out["confidence"],
            "cascade_depth": 2,
            "agents_used":   list(worker_outputs.keys()) + [self.coordinator.model],
            "all_outputs":   all_outputs,
            "latency_ms":    (time.perf_counter() - t0) * 1000,
            "success":       coord_out["success"],
        }
