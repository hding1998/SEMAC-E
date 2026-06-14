"""
MoA（Mixture of Agents）基线：
- 3 个 Proposer 独立生成候选答案
- 1 个 Aggregator 综合所有候选并输出最终答案
参考：Wang et al., "Mixture-of-Agents Enhances Large Language Model Capabilities", 2024
"""
import time
from src.models.ollama_client import OllamaClient


class MoABaseline:
    def __init__(self, agent_models: list[str], timeout: int = 90, temperature: float = 0.0):
        if len(agent_models) < 2:
            raise ValueError("MoA needs at least 2 models")
        # 最后一个作为 Aggregator，其余作为 Proposer
        self.proposers   = {m: OllamaClient(m, timeout=timeout, temperature=temperature)
                            for m in agent_models[:-1]}
        self.aggregator  = OllamaClient(agent_models[-1], timeout=timeout, temperature=temperature)

    def predict(self, task: dict) -> dict:
        t0 = time.perf_counter()

        # Step 1: Proposers 推理
        prop_outputs = {m: client.predict(task) for m, client in self.proposers.items()}

        # Step 2: Aggregator 综合
        proposals = "\n".join(
            f"  Proposer {m}: label={o['label']}, confidence={o['confidence']:.2f}, "
            f"reasoning={o.get('reasoning','')[:80]}"
            for m, o in prop_outputs.items()
        )
        agg_task = dict(task)
        agg_task["prompt_kwargs"] = dict(task["prompt_kwargs"])
        orig_text = task.get("text", "")[:200]
        agg_task["prompt_kwargs"]["text"] = (
            f"Task: {orig_text}\n\n"
            f"Multiple expert proposals:\n{proposals}\n\n"
            f"As the aggregator, synthesize these proposals and provide the best answer."
        )
        agg_out = self.aggregator.predict(agg_task)

        all_outputs = dict(prop_outputs)
        all_outputs[f"agg_{self.aggregator.model}"] = agg_out

        return {
            "label":         agg_out["label"],
            "confidence":    agg_out["confidence"],
            "cascade_depth": 2,
            "agents_used":   list(self.proposers.keys()) + [self.aggregator.model],
            "all_outputs":   all_outputs,
            "latency_ms":    (time.perf_counter() - t0) * 1000,
            "success":       agg_out["success"],
        }
