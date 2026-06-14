"""
D-STN v4：动态语义拓扑网络（滑动窗口自适应机制）

核心改进（v3→v4）：
  v3 问题: 准确率累计计算跨越所有先前数据集，导致模型在新任务上的专业能力被早期数据集稀释。
          例: phi4 在 ETT 准确率 92.9%，但 PQD 上仅 36.5%，累计后权重仅 28.7%（<50%阈值），
          导致 phi4 的 ETT 优势完全被多数投票否决。ensemble_4（无权重）ETT=0.677 > SEMAC-E ETT=0.535。

  v4 修复: 使用滑动窗口（最近 WINDOW_SIZE 个样本）替代全量累计，使权重能快速适应当前任务分布。
          滑动窗口中: 进入 ETT 后 20 样本, phi4 权重 >50%; 50 样本后, phi4 权重 76.1%。
          预期 SEMAC-E ETT: 0.535（v3）→ ~0.85-0.90（v4）。

  保留 v3 特性:
    - 贝叶斯先验（ACCURACY_PRIOR_N=5，减少早期噪声）
    - 冷启动均匀权重（<MIN_SAMPLES_SOFTMAX 样本时）
    - Track B 同意率矩阵（无标签时的辅助信号）
    - 三域追踪（power / general / all）

关键参数:
  WINDOW_SIZE: 50（滑动窗口大小，跨越约 0.5 个数据集的样本量）
  SOFTMAX_TEMP: 0.20（权重集中度控制）
  MIN_SAMPLES_SOFTMAX: 20（冷启动阈值）
"""
import logging
from collections import deque
import numpy as np

logger = logging.getLogger(__name__)

SOFTMAX_TEMP          = 0.20   # 温度越低权重越集中于最优智能体
MIN_SAMPLES_SOFTMAX   = 20     # 每智能体最少样本数，达到后切换准确率 softmax
ACCURACY_PRIOR_N      = 5      # 贝叶斯先验伪计数（等效于 5 个 50% 的样本）
WINDOW_SIZE           = 50     # 滑动窗口大小（v4 核心参数）


class DSTN:
    """动态语义拓扑网络 v4（滑动窗口自适应）。"""

    def __init__(self, agent_names: list[str], alpha: float = 0.25,
                 accuracy_weight: float = 0.7, window_size: int = WINDOW_SIZE):
        """
        Args:
            alpha:           EMA 衰减系数（影响 Track B 同意率矩阵收敛）
            accuracy_weight: 准确率反馈的混合比例（控制 Track B 的 eff_alpha）
            window_size:     滑动窗口大小（v4 新增；0 表示使用全量累计，兼容 v3）
        """
        self.agents          = agent_names
        self.n               = len(agent_names)
        self.alpha           = alpha
        self.accuracy_weight = accuracy_weight
        self.window_size     = window_size
        self._idx            = {a: i for i, a in enumerate(agent_names)}

        self._domains = ["power", "general", "all"]
        # Track B: 同意率矩阵（非对角线，初始化为 1.0）
        self._agree = {d: np.ones((self.n, self.n), dtype=np.float64)
                       for d in self._domains}
        for d in self._domains:
            np.fill_diagonal(self._agree[d], 0)

        # Track A v4: 滑动窗口准确率追踪
        # 每个域、每个智能体维护一个固定长度的 deque（1=正确，0=错误）
        if self.window_size > 0:
            self._window_correct = {
                d: {a: deque(maxlen=self.window_size) for a in agent_names}
                for d in self._domains
            }
        else:
            # v3 兼容模式: 全量累计计数
            self._correct_count = {d: np.zeros(self.n) for d in self._domains}
            self._total_count   = {d: np.zeros(self.n) for d in self._domains}

        self._update_count  = 0
        self._accuracy_updates = 0

    # ── 轨道A：准确率驱动（有标签时调用）────────────────────────────────────────
    def update_from_accuracy(self, agent_outputs: dict, true_label: str,
                             domain: str = "all"):
        """
        基于 ground truth 更新权重。
        v4: 更新滑动窗口（窗口满时自动丢弃最旧样本）。
        """
        from src.evaluation.metrics import normalize_label
        self._accuracy_updates += 1

        t_lbl = normalize_label(true_label)
        correct_mask = {
            n: normalize_label(o.get("label", "")) == t_lbl
            for n, o in agent_outputs.items()
        }

        domains_to_update = ["all"]
        if domain in ("power", "general"):
            domains_to_update.append(domain)

        # 更新准确率追踪（v4 滑动窗口 or v3 累计）
        for d in domains_to_update:
            for n, correct in correct_mask.items():
                if n not in self._idx:
                    continue
                if self.window_size > 0:
                    self._window_correct[d][n].append(1 if correct else 0)
                else:
                    idx = self._idx[n]
                    self._total_count[d][idx] += 1
                    if correct:
                        self._correct_count[d][idx] += 1

        # Track B: 同意率矩阵（保留 v3 机制，支持无标签场景）
        agents = [a for a in self.agents if a in agent_outputs]
        for i in range(len(agents)):
            for j in range(i + 1, len(agents)):
                a1, a2 = agents[i], agents[j]
                idx1, idx2 = self._idx[a1], self._idx[a2]
                c1 = correct_mask.get(a1, False)
                c2 = correct_mask.get(a2, False)
                if c1 and c2:
                    acc_agree = 1.0
                elif not c1 and not c2:
                    acc_agree = 0.2
                else:
                    acc_agree = 0.0

                for d in domains_to_update:
                    old = self._agree[d][idx1, idx2]
                    new = (1 - self.alpha) * old + self.alpha * acc_agree
                    self._agree[d][idx1, idx2] = new
                    self._agree[d][idx2, idx1] = new

    # ── 轨道B：同意率驱动（无标签时调用）────────────────────────────────────────
    def update(self, agent_outputs: dict, domain: str = "all"):
        """
        基于智能体间标签同意率更新（无标签时的兜底更新）。
        v4 中权重降低为 eff_alpha = alpha * (1 - accuracy_weight)。
        """
        self._update_count += 1
        agents = [a for a in self.agents if a in agent_outputs]
        if len(agents) < 2:
            return

        domains_to_update = ["all"]
        if domain in ("power", "general"):
            domains_to_update.append(domain)

        for i in range(len(agents)):
            for j in range(i + 1, len(agents)):
                a1, a2 = agents[i], agents[j]
                idx1, idx2 = self._idx[a1], self._idx[a2]
                agree_flag = agent_outputs[a1].get("label") == agent_outputs[a2].get("label")
                eff_alpha = self.alpha * (1 - self.accuracy_weight)
                new_rate  = 1.0 if agree_flag else 0.0

                for d in domains_to_update:
                    old = self._agree[d][idx1, idx2]
                    new = (1 - eff_alpha) * old + eff_alpha * new_rate
                    self._agree[d][idx1, idx2] = new
                    self._agree[d][idx2, idx1] = new

    # ── 权重计算 v4 ───────────────────────────────────────────────────────────
    def get_weights(self, active_agents: list[str],
                    domain: str = "all") -> dict[str, float]:
        """
        返回归一化权重。
        v4 策略（滑动窗口模式）：
          - 每智能体窗口样本数 >= MIN_SAMPLES_SOFTMAX：准确率 Softmax（快速适应当前任务）
          - 否则：均匀权重（冷启动保护）
        v3 兼容模式（window_size=0）：沿用累计准确率。
        """
        if not active_agents:
            return {}
        domain = domain if domain in self._domains else "all"

        acc_list    = []
        min_samples = float("inf")

        for a in active_agents:
            if a not in self._idx:
                acc_list.append(0.5)
                min_samples = 0
                continue

            if self.window_size > 0:
                window = self._window_correct[domain][a]
                n_w = len(window)
                min_samples = min(min_samples, n_w)
                corr = sum(window)
                # 贝叶斯先验
                acc_list.append((corr + ACCURACY_PRIOR_N * 0.5) /
                                 (n_w  + ACCURACY_PRIOR_N))
            else:
                idx  = self._idx[a]
                tot  = float(self._total_count[domain][idx])
                corr = float(self._correct_count[domain][idx])
                min_samples = min(min_samples, int(tot))
                acc_list.append((corr + ACCURACY_PRIOR_N * 0.5) /
                                 (tot  + ACCURACY_PRIOR_N))

        if int(min_samples) >= MIN_SAMPLES_SOFTMAX:
            acc_arr = np.array(acc_list, dtype=np.float64)
            exp_w   = np.exp(acc_arr / SOFTMAX_TEMP)
            weights = exp_w / exp_w.sum()
            logger.debug(f"[D-STN v4] Softmax weights (window={self.window_size}): "
                         f"{dict(zip(active_agents, weights.round(3).tolist()))}")
        else:
            n       = len(active_agents)
            weights = np.ones(n, dtype=np.float64) / n

        return {active_agents[k]: float(weights[k]) for k in range(len(active_agents))}

    def get_accuracy_stats(self, domain: str = "all") -> dict:
        """返回每个智能体的当前准确率估计（用于可解释性分析）。"""
        domain = domain if domain in self._domains else "all"
        result = {}
        for a in self.agents:
            if self.window_size > 0:
                window = self._window_correct[domain][a]
                n_w = len(window)
                corr = sum(window)
                result[a] = {
                    "estimated_accuracy": float(corr / n_w) if n_w > 0 else None,
                    "n_feedback_samples": n_w,
                    "window_size":        self.window_size,
                }
            else:
                idx  = self._idx[a]
                tot  = self._total_count[domain][idx]
                corr = self._correct_count[domain][idx]
                result[a] = {
                    "estimated_accuracy": float(corr / tot) if tot > 0 else None,
                    "n_feedback_samples": int(tot),
                }
        return result

    def get_adjacency(self, domain: str = "all") -> np.ndarray:
        return self._agree.get(domain, self._agree["all"]).copy()

    def summary(self) -> dict:
        result = {}
        for d in self._domains:
            M = self._agree[d]
            off = M[M > 0]
            result[d] = {
                "mean_agreement":      float(off.mean()) if len(off) else 0.0,
                "std_agreement":       float(off.std())  if len(off) else 0.0,
                "agreement_updates":   int(self._update_count),
                "accuracy_updates":    int(self._accuracy_updates),
                "agent_accuracy_est":  self.get_accuracy_stats(d),
                "adjacency_matrix":    M.tolist(),
                "agent_names":         self.agents,
            }
        return result
