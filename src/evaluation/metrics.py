"""
评估指标计算模块
支持：Accuracy, Macro-F1, ECE, 延迟统计, 效率指标
"""
import json
import logging
from collections import Counter
from pathlib import Path
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


def normalize_label(label: str) -> str:
    """标签标准化：小写、去空格、替换特殊字符。"""
    return str(label).strip().lower().replace(" ", "_").replace("-", "_")


def _accuracy(y_true: list, y_pred: list) -> float:
    if not y_true:
        return 0.0
    return float(sum(a == b for a, b in zip(y_true, y_pred)) / len(y_true))


def _macro_f1(y_true: list, y_pred: list) -> float:
    """纯 numpy 实现 macro-F1。"""
    classes = sorted(set(y_true) | set(y_pred))
    f1s = []
    for c in classes:
        tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == c and yp == c)
        fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt != c and yp == c)
        fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == c and yp != c)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec  = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1   = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        f1s.append(f1)
    return float(sum(f1s) / len(f1s)) if f1s else 0.0


def compute_metrics(results: list[dict]) -> dict:
    """
    计算完整评估指标。

    Args:
        results: 每条记录包含 true_label, pred_label, confidence, latency_ms 等

    Returns:
        包含 accuracy, macro_f1, ece, latency_mean, latency_p95, n_samples 的字典
    """
    if not results:
        return {}

    y_true = [normalize_label(r.get("true_label", "")) for r in results]
    y_pred = [normalize_label(r.get("pred_label", "unknown")) for r in results]
    confs  = [float(r.get("confidence", 0.5)) for r in results]
    lats   = [float(r.get("latency_ms", 0.0)) for r in results]

    accuracy = _accuracy(y_true, y_pred)
    macro_f1 = _macro_f1(y_true, y_pred)

    ece = _compute_ece(y_true, y_pred, confs)

    lats_arr = np.array(lats)
    return {
        "accuracy":     round(float(accuracy), 4),
        "macro_f1":     round(float(macro_f1), 4),
        "ece":          round(float(ece), 4),
        "n_samples":    len(results),
        "n_correct":    int(sum(yt == yp for yt, yp in zip(y_true, y_pred))),
        "latency_mean": round(float(lats_arr.mean()), 1),
        "latency_p50":  round(float(np.percentile(lats_arr, 50)), 1),
        "latency_p95":  round(float(np.percentile(lats_arr, 95)), 1),
        "latency_max":  round(float(lats_arr.max()), 1),
        "class_dist":   dict(Counter(y_true)),
        "pred_dist":    dict(Counter(y_pred)),
    }


def _compute_ece(y_true: list, y_pred: list, confs: list,
                 n_bins: int = 10) -> float:
    """
    Expected Calibration Error（置信度校准误差）。
    ECE = Σ |acc_bin - conf_bin| × |bin| / N
    """
    bins   = np.linspace(0.0, 1.0, n_bins + 1)
    ece    = 0.0
    n_tot  = len(y_true)
    if n_tot == 0:
        return 0.0

    correct = np.array([yt == yp for yt, yp in zip(y_true, y_pred)], dtype=float)
    confs_a = np.array(confs, dtype=float)

    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (confs_a > lo) & (confs_a <= hi)
        if mask.sum() == 0:
            continue
        acc_bin  = correct[mask].mean()
        conf_bin = confs_a[mask].mean()
        ece += (mask.sum() / n_tot) * abs(acc_bin - conf_bin)
    return float(ece)


def compute_cascade_stats(results: list[dict]) -> dict:
    """计算 A-CCR 级联深度统计（Exp-5 专用）。"""
    depths = [r.get("cascade_depth", 1) for r in results]
    if not depths:
        return {}
    d_arr = np.array(depths, dtype=float)
    return {
        "mean_depth": round(float(d_arr.mean()), 2),
        "depth_dist": dict(Counter(depths)),
        "early_exit_rate": round(float((d_arr == 1).mean()), 4),
    }


def compute_confidence_bins(results: list[dict], n_bins: int = 10) -> list[dict]:
    """
    返回每个置信度区间的精度（用于校准曲线图表）。
    """
    bins   = np.linspace(0.0, 1.0, n_bins + 1)
    y_true = [normalize_label(r.get("true_label", "")) for r in results]
    y_pred = [normalize_label(r.get("pred_label", "unknown")) for r in results]
    confs  = np.array([float(r.get("confidence", 0.5)) for r in results])

    correct = np.array([yt == yp for yt, yp in zip(y_true, y_pred)], dtype=float)
    output  = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (confs > lo) & (confs <= hi)
        n    = int(mask.sum())
        acc  = float(correct[mask].mean()) if n > 0 else 0.0
        avg_c= float(confs[mask].mean())   if n > 0 else (lo + hi) / 2
        output.append({"conf_low": round(lo, 2), "conf_high": round(hi, 2),
                        "n": n, "accuracy": round(acc, 4), "avg_conf": round(avg_c, 4)})
    return output


def save_metrics(metrics: dict, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    logger.info(f"Metrics saved: {path}")


def print_metrics_table(metrics_dict: dict, title: str = "Results"):
    """在终端打印格式化的结果表格。"""
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")
    print(f"{'Dataset':<25} {'Acc':>7} {'F1':>7} {'ECE':>7} {'Lat(ms)':>10}")
    print(f"{'-'*60}")
    for ds, m in sorted(metrics_dict.items()):
        if isinstance(m, dict) and "accuracy" in m:
            print(f"{ds:<25} {m['accuracy']:>7.3f} {m['macro_f1']:>7.3f} "
                  f"{m['ece']:>7.4f} {m['latency_mean']:>10.0f}")
    print(f"{'='*60}")
