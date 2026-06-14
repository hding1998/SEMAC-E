"""
Few-Shot 单模型基线
在 zero-shot prompt 前注入 k 个示例（从数据集头部取，不污染测试集）

用法：
    examples = loader.load("pqd", 10)[:3]  # 取前3个作为示例
    model = FewShotSingleModel("qwen2.5:3b", few_shot_examples=examples, k=3)
    result = model.predict(task)
"""
import time
from src.models.ollama_client import OllamaClient


class FewShotSingleModel:
    """k-shot 单模型基线：在每个样本前注入 k 个标注示例。"""

    def __init__(self, model: str, few_shot_examples: list[dict], k: int = 3,
                 timeout: int = 90, temperature: float = 0.0):
        """
        Args:
            model:              Ollama 模型名
            few_shot_examples:  带 true_label 的 task 字典列表（从数据集取，不能与测试集重叠）
            k:                  实际使用的示例数（截取前k个）
        """
        self.model    = model
        self.client   = OllamaClient(model, timeout=timeout, temperature=temperature)
        self.examples = few_shot_examples[:k]
        self.k        = k

    def _build_few_shot_prefix(self, prompt_type: str) -> str:
        """构建 k 个示例的前缀文本，注入到 task text 之前。"""
        if not self.examples:
            return ""

        lines = [f"Here are {self.k} labeled examples to guide your classification:\n"]
        for i, ex in enumerate(self.examples, 1):
            text      = ex.get("text", ex.get("prompt_kwargs", {}).get("text", ""))[:200]
            true_lbl  = ex.get("true_label", ex.get("label", "unknown"))
            lines.append(f"Example {i}: {text}\n  → Correct label: {true_lbl}\n")

        lines.append("Now classify the following (same label set as examples):\n")
        return "\n".join(lines)

    def predict(self, task: dict) -> dict:
        t0 = time.perf_counter()

        # 构建注入了示例的任务副本（不修改原始 task）
        prefix   = self._build_few_shot_prefix(task.get("prompt_type", "power_cls"))
        modified = dict(task)
        modified["prompt_kwargs"] = dict(task.get("prompt_kwargs", {}))

        original_text = modified["prompt_kwargs"].get("text", "")
        modified["prompt_kwargs"]["text"] = prefix + original_text

        out = self.client.predict(modified)
        return {
            "label":         out["label"],
            "confidence":    out["confidence"],
            "cascade_depth": 1,
            "agents_used":   [self.model],
            "all_outputs":   {self.model: out},
            "few_shot_k":    self.k,
            "latency_ms":    (time.perf_counter() - t0) * 1000,
            "success":       out["success"],
        }
