"""
A-CCR：自适应置信度级联路由（Adaptive Confidence Cascade Routing）

创新点（vs 原始固定阈值单层级联）：
1. 三层级联：Tier-1（快速）→ Tier-2（中速）→ Tier-3（精确）
2. 多数同意快速退出：Tier-2 全体一致时无需调用 Tier-3
3. 基于校准数据的自适应阈值（按数据集调整）
4. 可选云端升级：最终置信度仍低时调用云端 oracle
5. 完整元数据记录（级联深度、节省的调用数、置信度轨迹）
"""
import logging
import time
from collections import Counter
from typing import Optional, Callable

logger = logging.getLogger(__name__)


class ACCR:
    """
    自适应置信度级联路由器。

    级联逻辑：
    ┌──────────┐  conf > accept   ┌──────────┐
    │  Tier-1  │ ─────────────→  │  return  │
    │ (fastest)│                  └──────────┘
    └──────────┘  conf ≤ accept
          ↓
    ┌──────────┐  conf > accept   ┌──────────┐
    │  Tier-2  │ ─────────────→  │  return  │
    │ (medium) │  OR majority ✓  └──────────┘
    └──────────┘  conf ≤ accept
          ↓
    ┌──────────┐  conf > escalate ┌──────────┐
    │  Tier-3  │ ─────────────→  │  return  │
    │(accurate)│  conf ≤ escalate └──────────┘
    └──────────┘
          ↓ (可选)
    ┌──────────┐
    │  Oracle  │ 云端 / 大模型
    └──────────┘
    """

    def __init__(self,
                 tiers: list[list],          # 每层的 OllamaClient 列表
                 thresholds: Optional[dict] = None,
                 oracle_client=None):        # CloudClient 实例（可选）
        self.tiers       = tiers
        self.oracle      = oracle_client
        self.thresholds  = thresholds or {
            "accept":   0.85,
            "consult":  0.62,
            "escalate": 0.45,
        }
        # 按数据集校准的阈值（覆盖默认值）
        self._calibrated: dict[str, dict] = {}
        # 统计量（用于 Exp-5）
        self.stats = {
            "total_calls":   0,
            "early_exit_t1": 0,
            "early_exit_t2": 0,
            "full_cascade":  0,
            "oracle_called": 0,
            "avg_depth":     [],
        }

    def calibrate(self, dataset_name: str, val_samples: list[dict],
                  run_fn: Callable) -> dict:
        """
        在少量验证样本上搜索最优阈值（Exp-5 调用）。

        Args:
            dataset_name: 数据集名称
            val_samples:  验证集（前 10%）
            run_fn:       执行 Tier-1 推理的函数 fn(task) -> result

        Returns:
            校准后的阈值字典
        """
        if len(val_samples) < 5:
            return self.thresholds.copy()

        # 在验证集上收集 Tier-1 置信度分布
        conf_correct  = []
        conf_wrong    = []
        for task in val_samples[:30]:
            res = run_fn(task)
            correct = (str(res.get("label", "")).lower() ==
                       str(task.get("true_label", "")).lower())
            conf = res.get("confidence", 0.5)
            if correct:
                conf_correct.append(conf)
            else:
                conf_wrong.append(conf)

        # 设置 accept 阈值 = 正确预测的 70th 百分位
        if conf_correct:
            import numpy as np
            accept = float(np.percentile(conf_correct, 70))
            accept = max(0.65, min(0.92, accept))
        else:
            accept = self.thresholds["accept"]

        calibrated = {
            "accept":   accept,
            "consult":  accept * 0.75,
            "escalate": accept * 0.53,
        }
        self._calibrated[dataset_name] = calibrated
        logger.info(f"[{dataset_name}] Calibrated thresholds: {calibrated}")
        return calibrated

    def _get_thresholds(self, dataset_name: Optional[str]) -> dict:
        if dataset_name and dataset_name in self._calibrated:
            return self._calibrated[dataset_name]
        return self.thresholds

    def predict(self, task: dict,
                stn_weights: Optional[dict] = None,
                dataset_name: Optional[str] = None,
                allow_oracle: bool = False) -> dict:
        """
        执行级联推理。

        Args:
            task:         标准 task 字典
            stn_weights:  D-STN 提供的加权系数
            dataset_name: 用于查找校准阈值
            allow_oracle: 是否允许调用云端升级

        Returns:
            {"label": str, "confidence": float,
             "cascade_depth": int, "agents_used": list,
             "all_outputs": dict, "latency_ms": float}
        """
        thresh    = self._get_thresholds(dataset_name)
        accept    = thresh["accept"]
        escalate  = thresh["escalate"]

        all_outputs  = {}
        agents_used  = []
        t_start      = time.perf_counter()
        self.stats["total_calls"] += 1

        # ── Tier-1 ──────────────────────────────────────────────────────────
        for agent in self.tiers[0]:
            out = agent.predict(task)
            all_outputs[agent.model] = out
            agents_used.append(agent.model)

        final, conf = self._aggregate(all_outputs, stn_weights)
        if conf >= accept:
            self.stats["early_exit_t1"] += 1
            return self._result(final, conf, 1, agents_used, all_outputs, t_start)

        # ── Tier-2 ──────────────────────────────────────────────────────────
        if len(self.tiers) > 1:
            for agent in self.tiers[1]:
                out = agent.predict(task)
                all_outputs[agent.model] = out
                agents_used.append(agent.model)

            final, conf = self._aggregate(all_outputs, stn_weights)

            # 多数同意快速退出
            votes    = Counter(o["label"] for o in all_outputs.values())
            top_cnt  = votes.most_common(1)[0][1]
            majority = top_cnt / len(all_outputs)

            if conf >= accept or majority >= 0.75:
                self.stats["early_exit_t2"] += 1
                return self._result(final, conf, 2, agents_used, all_outputs, t_start)

        # ── Tier-3 ──────────────────────────────────────────────────────────
        if len(self.tiers) > 2:
            for agent in self.tiers[2]:
                out = agent.predict(task)
                all_outputs[agent.model] = out
                agents_used.append(agent.model)

            final, conf = self._aggregate(all_outputs, stn_weights)
            self.stats["full_cascade"] += 1

        # ── Oracle（可选）───────────────────────────────────────────────────
        if allow_oracle and conf < escalate and self.oracle:
            oracle_out = self.oracle.predict(task)
            all_outputs[oracle_out["model"]] = oracle_out
            agents_used.append(oracle_out["model"])
            final  = oracle_out["label"]
            conf   = oracle_out.get("confidence", 0.9)
            self.stats["oracle_called"] += 1

        depth = len(self.tiers)
        self.stats["avg_depth"].append(depth)
        return self._result(final, conf, depth, agents_used, all_outputs, t_start)

    def _aggregate(self, outputs: dict, weights: Optional[dict]) -> tuple[str, float]:
        """
        加权投票聚合。
        weight[i] = stn_weight[i] × confidence[i]
        """
        if not outputs:
            return "unknown", 0.0

        vote_scores: dict[str, float] = {}
        for model, out in outputs.items():
            conf = out.get("confidence", 0.5)
            w    = weights.get(model, 1.0) if weights else 1.0
            lbl  = out.get("label", "unknown")
            vote_scores[lbl] = vote_scores.get(lbl, 0.0) + w * conf

        total = sum(vote_scores.values())
        if total < 1e-9:
            label = "unknown"
            conf  = 0.0
        else:
            label = max(vote_scores, key=vote_scores.get)
            conf  = vote_scores[label] / total
            # 将 conf 限制在 [0, 1]
            conf  = min(1.0, max(0.0, conf))

        return label, conf

    @staticmethod
    def _result(label, conf, depth, agents, outputs, t_start) -> dict:
        return {
            "label":         label,
            "confidence":    conf,
            "cascade_depth": depth,
            "agents_used":   agents,
            "all_outputs":   outputs,
            "latency_ms":    (time.perf_counter() - t_start) * 1000,
        }

    def efficiency_stats(self) -> dict:
        """返回效率统计（用于 Exp-5 论文图表）。"""
        total = self.stats["total_calls"]
        if total == 0:
            return {}
        avg_d = (sum(self.stats["avg_depth"]) / len(self.stats["avg_depth"])
                 if self.stats["avg_depth"] else 0)
        max_d = len(self.tiers)
        return {
            "total_samples":       total,
            "early_exit_tier1_%":  round(self.stats["early_exit_t1"] / total * 100, 1),
            "early_exit_tier2_%":  round(self.stats["early_exit_t2"] / total * 100, 1),
            "full_cascade_%":      round(self.stats["full_cascade"]   / total * 100, 1),
            "oracle_called_%":     round(self.stats["oracle_called"]  / total * 100, 1),
            "avg_cascade_depth":   round(avg_d, 2),
            "max_cascade_depth":   max_d,
            "calls_saved_%":       round((1 - avg_d / (max_d if max_d else 1)) * 100, 1),
        }
