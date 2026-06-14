"""
Debate 基线：多智能体辩论机制。
Round-1：各智能体独立推理
Round-2：各智能体看到他人答案后重新推理（辩论）
最终：多数投票
（仅 2 轮辩论以控制 API 调用数）
"""
import time
from collections import Counter
from src.models.ollama_client import OllamaClient


class DebateBaseline:
    def __init__(self, agent_models: list[str], timeout: int = 90, temperature: float = 0.1):
        self.agents = {m: OllamaClient(m, timeout=timeout, temperature=temperature)
                       for m in agent_models}

    def predict(self, task: dict) -> dict:
        t0 = time.perf_counter()

        # Round-1：独立推理
        round1 = {m: client.predict(task) for m, client in self.agents.items()}

        # Round-2：附带他人答案重新推理（辩论）
        others_summary = lambda me: "\n".join(
            f"  Agent {m}: {o['label']} ({o['confidence']:.2f})"
            for m, o in round1.items() if m != me
        )

        round2 = {}
        for m, client in self.agents.items():
            debate_task = dict(task)
            orig_text   = task.get("text", "")[:300]
            debate_task["prompt_kwargs"] = dict(task["prompt_kwargs"])
            debate_task["prompt_kwargs"]["text"] = (
                f"{orig_text}\n\n"
                f"[Other agents' opinions:]\n{others_summary(m)}\n\n"
                f"Considering others' views, provide your final classification."
            )
            round2[m] = client.predict(debate_task)

        # 最终：Round-2 多数投票
        votes = Counter(o["label"] for o in round2.values())
        label = votes.most_common(1)[0][0]
        conf  = float(sum(o["confidence"] for o in round2.values()
                          if o["label"] == label) / max(1, votes[label]))

        all_outputs = {f"{m}_r1": round1[m] for m in self.agents}
        all_outputs.update({f"{m}_r2": round2[m] for m in self.agents})

        return {
            "label":         label,
            "confidence":    conf,
            "cascade_depth": 2,
            "agents_used":   list(self.agents.keys()),
            "all_outputs":   all_outputs,
            "latency_ms":    (time.perf_counter() - t0) * 1000,
            "success":       label != "unknown",
        }
