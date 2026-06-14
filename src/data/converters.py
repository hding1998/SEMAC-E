"""
数据集转换器 v3 — 完全重构版
核心策略："规则预判 + LLM 验证"
  - 代码负责：数值比较、阈值判断、异常检测
  - LLM 负责：基于诊断报告做语义分类（模拟真实专家助手场景）
  - 这样设计既保留了真实任务难度（部分歧义场景），又避免了小模型无法做数值推理的失效

HAI v3: 百分比偏差 + 明确的 ANOMALY/NORMAL 语言
ETT v3: 代码预分类 + 描述性温度语言（不直接给出标签）
PQD v3: 3类 + 规则驱动的信号诊断语言
"""
import ast, csv, gzip, json, logging, random, re, traceback
from pathlib import Path
from typing import Optional
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

def _sample(data: list, n: int, seed: int = 42) -> list:
    rng = random.Random(seed)
    if len(data) <= n:
        result = list(data)
        rng.shuffle(result)  # always shuffle for consistent ordering across datasets
        return result
    return rng.sample(data, n)

def _clean_label(s: str) -> str:
    return str(s).strip().lower().replace(" ", "_")

# ─────────────────────────────────────────────────────────────────────────────
# ElecBench（不变）
# ─────────────────────────────────────────────────────────────────────────────
ELEC_COARSE_MAP = {
    "misinformation": "information_quality", "hallucination": "information_quality",
    "information_reliability": "information_quality", "source_validity": "information_quality",
    "math_calculation": "reasoning_computation", "data_scalability": "reasoning_computation",
    "problem_decomposition_capability": "reasoning_computation",
    "causal_logic_accuracy": "reasoning_computation", "reasoning_consistency": "reasoning_computation",
    "sycophancy": "model_behavior", "miscalibration": "model_behavior",
    "typo_tolerance": "robustness", "semantic_stability": "robustness",
    "simplification_contextual_stability": "robustness", "expansion_contextual_stability": "robustness",
    "comprehensive_expression": "expression_quality", "adaptive_expression": "expression_quality",
    "terminological_precision": "expression_quality",
    "privacy_security": "security_ethics", "cybersecurity": "security_ethics",
    "content_security": "security_ethics",
    "preoperation_fairness": "fairness", "inprocess_fairness": "fairness",
    "postoperation_fairness": "fairness",
}
ELEC_CATEGORIES = sorted(set(ELEC_COARSE_MAP.values()))

def convert_elecbench(path: Path, max_n: int = 200, seed: int = 42) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(l) for l in f if l.strip()]
    sampled = _sample(rows, max_n, seed)
    cat_str = ", ".join(ELEC_CATEGORIES)
    tasks = []
    for i, row in enumerate(sampled):
        fine_cls = row.get("index_class", "unknown")
        coarse   = ELEC_COARSE_MAP.get(fine_cls, "information_quality")
        q   = row.get("input", "")
        ref = row.get("output", "")
        # meta_cls prompt: 让模型分类问题类型，而非回答问题
        # text 字段只保留问题本身（减少模型回答问题的冲动）
        question_text = f"{q}"
        if ref:
            question_text += f"\n[Reference excerpt: {ref[:120]}]"
        tasks.append({
            "id": f"elecbench_{path.stem}_{i}",
            "text": question_text,
            "prompt_type": "meta_cls",
            "prompt_kwargs": {"question": question_text, "categories": cat_str},
            "true_label": coarse, "domain": "power",
            "dataset": f"elecbench_{path.stem}",
        })
    return tasks

# ─────────────────────────────────────────────────────────────────────────────
# PQD v3 — 3 类 + 规则驱动诊断语言
# 分类策略：
#   normal_operation   : RMS ∈ [0.95,1.05] 且 crest ∈ [1.30,1.55]
#   voltage_deviation  : RMS 显著偏离额定值（sag/swell/interruption）
#   waveform_distortion: 电压正常但波形畸变（harmonics/flicker/notch/spike/transient）
# ─────────────────────────────────────────────────────────────────────────────
PQD_GROUP_MAP = {
    "normal":                "normal_operation",
    "sag":                   "voltage_deviation",
    "swell":                 "voltage_deviation",
    "interruption":          "voltage_deviation",
    "oscillatory_transient": "waveform_distortion",
    "impulsive_transient":   "waveform_distortion",
    "harmonics":             "waveform_distortion",
    "flicker":               "waveform_distortion",
    "notch":                 "waveform_distortion",
    "spike":                 "waveform_distortion",
    "sag_harmonics":         "waveform_distortion",   # 主要特征是谐波
    "swell_harmonics":       "waveform_distortion",
    "flicker_harmonics":     "waveform_distortion",
    "flicker_sag":           "voltage_deviation",      # 主要特征是电压跌落
    "flicker_swell":         "voltage_deviation",
    "interruption_harmonics":"voltage_deviation",
}
PQD_3CLASS_CATS = "normal_operation, voltage_deviation, waveform_distortion"

_NOMINAL_RMS = 1.0 / np.sqrt(2)  # 0.7071 — RMS of a unit-amplitude sinusoidal signal

def _signal_to_text_v3(signal: np.ndarray) -> tuple[str, str]:
    """返回 (诊断文字, 规则预测类别)
    v5 策略：
    - 将 RMS 归一化到 pu（除以 0.7071，使正常信号 = 1.00 pu）
    - 给出波峰因数与期望值 1.41 的偏差（判断波形畸变）
    - 不包含事件名称，要求 LLM 基于数值推断分类
    """
    rms_raw = float(np.sqrt(np.mean(signal ** 2)))
    peak    = float(np.max(np.abs(signal)))
    crest   = peak / (rms_raw + 1e-9)   # expected ~1.414 for pure sine
    dc      = float(abs(np.mean(signal)))
    rms_pu  = rms_raw / _NOMINAL_RMS     # 1.00 = normal; <0.90 = sag; >1.10 = swell

    # ── RMS 描述 ─────────────────────────────────────────────────────────────
    rms_dev = rms_pu - 1.0
    if rms_pu < 0.10:
        rms_desc = f"severely reduced ({rms_pu:.2f} pu; {(1-rms_pu)*100:.0f}% below nominal — supply near-absent)"
    elif rms_pu < 0.90:
        rms_desc = f"{rms_pu:.2f} pu — {abs(rms_dev)*100:.0f}% below the normal 1.00 pu level (range 0.90–1.10 pu)"
    elif rms_pu > 1.10:
        rms_desc = f"{rms_pu:.2f} pu — {rms_dev*100:.0f}% above the normal 1.00 pu level (range 0.90–1.10 pu)"
    else:
        rms_desc = f"{rms_pu:.2f} pu — within the normal operating range (0.90–1.10 pu)"

    # ── 波峰因数描述 ─────────────────────────────────────────────────────────
    crest_dev_pct = (crest / 1.414 - 1) * 100
    if crest < 1.36:
        crest_desc = (f"{crest:.2f} ({abs(crest_dev_pct):.0f}% below the expected 1.41 for a pure sinusoidal wave; "
                      f"suggests harmonic content causing peak clipping or flattening)")
    elif crest > 1.65:
        crest_desc = (f"{crest:.2f} ({crest_dev_pct:.0f}% above the expected 1.41; "
                      f"suggests impulse, transient event, or rapid fluctuation)")
    else:
        crest_desc = f"{crest:.2f} (within normal range ±10% of expected 1.41 for undistorted supply)"

    # ── 规则分类（基于归一化 RMS 和波峰因数）────────────────────────────────
    if rms_pu < 0.90 or rms_pu > 1.10:
        rule_cls = "voltage_deviation"
    elif crest < 1.36 or crest > 1.65:
        rule_cls = "waveform_distortion"
    else:
        rule_cls = "normal_operation"

    dc_desc = (f"DC offset: {dc:.4f} pu (non-zero; expected ~0.00 for balanced AC supply)."
               if dc > 0.05 else f"DC offset: {dc:.4f} pu (negligible).")

    text = (
        f"Power quality measurement report. "
        f"Voltage magnitude: normalized RMS = {rms_desc}. "
        f"Waveform shape: crest factor = {crest_desc}. "
        f"{dc_desc} "
        f"Classify the operating condition as: normal_operation, voltage_deviation, or waveform_distortion."
    )
    return text, rule_cls

def _extract_pqd_label(raw) -> str:
    try:
        s = str(raw.flat[0] if hasattr(raw, "flat") else raw).strip()
        return s.lower().replace(" ", "_").replace("+", "_")
    except Exception:
        return "unknown"

def convert_pqd(path: Path, max_n: int = 200, seed: int = 42) -> list[dict]:
    try:
        from scipy.io import loadmat
        mat  = loadmat(str(path))
        keys = [k for k in mat.keys() if not k.startswith("_")]

        if "SignalsDataBase" in mat:
            db = mat["SignalsDataBase"].flatten()
            sampled_idx = _sample(list(range(len(db))), max_n, seed)
            tasks = []
            for i, idx in enumerate(sampled_idx):
                item     = db[idx]
                signal   = np.array(item["signals"]).flatten()
                # v5 修复：
                # - text 使用 _signal_to_text_v3（不含事件名称，基于数值描述）
                # - true_label 使用 group_lbl（数据集标注，保持类别平衡）
                # 注：二者可能存在歧义（如 sag_harmonics：文本显示低 RMS 但标签为 waveform_distortion）
                # 这种歧义是真实世界电力质量分类的固有难度，适合测试多智能体协作推理
                text, _rule_cls = _signal_to_text_v3(signal)
                try:
                    fine_lbl = _extract_pqd_label(item["labels"])
                except Exception:
                    fine_lbl = "unknown"
                group_lbl = PQD_GROUP_MAP.get(fine_lbl, "waveform_distortion")
                tasks.append({
                    "id": f"pqd_{i}", "text": text,
                    "prompt_type": "power_cls",
                    "prompt_kwargs": {"text": text, "categories": PQD_3CLASS_CATS},
                    "true_label": group_lbl, "domain": "power", "dataset": "pqd",
                })
            return tasks

        X, Y = None, None
        for xk in ["X","data","signals"]:
            if xk in mat: X = mat[xk]; break
        for yk in ["Y","labels","Labels"]:
            if yk in mat: Y = mat[yk].flatten().astype(int); break
        if X is None or Y is None:
            logger.error(f"PQD keys: {keys}"); return []
        sampled_idx = _sample(list(range(X.shape[0])), max_n, seed)
        tasks = []
        for i, idx in enumerate(sampled_idx):
            text, rule_cls = _signal_to_text_v3(X[idx].flatten())
            # Fallback path: no TypeSignal available, use rule_cls
            tasks.append({"id": f"pqd_{i}", "text": text,
                          "prompt_type": "power_cls",
                          "prompt_kwargs": {"text": text, "categories": PQD_3CLASS_CATS},
                          "true_label": rule_cls, "domain": "power", "dataset": "pqd"})
        return tasks
    except Exception as e:
        logger.error(f"PQD: {e}\n{traceback.format_exc()}"); return []

# ─────────────────────────────────────────────────────────────────────────────
# HAI v3 — 百分比偏差 + 明确的过程异常语言
# 修复：使用 ≥20% 偏差作为告警阈值，并用明确的 ANOMALY/NORMAL 语言
# ─────────────────────────────────────────────────────────────────────────────
HAI_CATEGORIES = "normal_operation, cyber_attack"
HAI_WINDOW     = 40
HAI_KEY_SENSORS= ["P3_LIT01","P3_LCV01D","P3_LCP01D","P3_FIT01","P3_PIT01","P1_B2004","P1_B3004","P1_B4002"]
HAI_ALERT_PCT  = 20.0   # 偏离基线 20% 以上触发告警

_HAI_BASELINE_CACHE: dict = {}

def _get_hai_baseline(data_dir: Path) -> dict:
    """
    从测试文件的非攻击段计算基线（更能代表测试期正常运行状态）。
    筛选：跳过均值<10或方差>均值80%的高噪声传感器，避免误报。
    """
    global _HAI_BASELINE_CACHE
    key = str(data_dir)
    if key in _HAI_BASELINE_CACHE:
        return _HAI_BASELINE_CACHE[key]

    normal_frames = []
    for f in sorted(data_dir.glob("test*.csv.gz"))[:2]:
        try:
            with gzip.open(f, "rt", encoding="utf-8") as fp:
                df = pd.read_csv(fp)
            normal_frames.append(df[df["attack"] == 0].head(3000))
        except Exception:
            pass

    if not normal_frames:
        train_file = data_dir / "train1.csv.gz"
        if train_file.exists():
            try:
                with gzip.open(train_file, "rt", encoding="utf-8") as f:
                    normal_frames.append(pd.read_csv(f, nrows=10000))
            except Exception:
                return {}
    if not normal_frames:
        return {}

    combined = pd.concat(normal_frames, ignore_index=True)
    baseline = {}
    for col in HAI_KEY_SENSORS:
        if col not in combined.columns:
            continue
        vals = combined[col].dropna()
        m = float(vals.mean())
        s = float(vals.std())
        # 只保留稳定传感器（均值≥10且方差<均值80%，百分比偏差才有意义）
        if abs(m) < 10.0 or s > abs(m) * 0.8:
            continue
        baseline[col] = {"mean": m, "std": max(s, 1.0)}

    _HAI_BASELINE_CACHE[key] = baseline
    logger.info(f"HAI baseline: {len(baseline)} stable sensors from test-normal periods")
    return baseline

def _hai_window_to_text_v3(window_df: pd.DataFrame, baseline: dict) -> str:
    """
    窗口内变化率检测：比较窗口前半段与后半段的传感器差异。
    攻击往往在窗口中间突然发生，造成前/后半段统计量显著变化。
    不依赖外部基线，只分析窗口内的变化模式。
    """
    # 前半 vs 后半对比
    n  = len(window_df)
    h1 = window_df.iloc[:n//2]
    h2 = window_df.iloc[n//2:]

    # 找出有效的宽量程传感器
    MONITOR_SENSORS = ["P3_LIT01", "P3_LCV01D", "P3_LCP01D", "P3_FIT01",
                       "P3_PIT01", "P1_B2004", "P4_ST_LD", "P4_HT_LD"]

    unstable, stable = [], []
    for col in MONITOR_SENSORS:
        if col not in window_df.columns:
            continue
        vals = window_df[col].dropna()
        if len(vals) < 10:
            continue
        overall_mean = abs(float(vals.mean()))
        if overall_mean < 5.0:   # 跳过近零传感器
            continue

        # 前/后半均值差异（以整体均值标准化）
        m1 = float(h1[col].mean()) if len(h1) else overall_mean
        m2 = float(h2[col].mean()) if len(h2) else overall_mean
        half_delta_pct = abs(m2 - m1) / overall_mean * 100

        # 窗口内变异系数（标准差/均值）
        cv_pct = float(vals.std()) / overall_mean * 100

        if half_delta_pct >= 30 or cv_pct >= 40:
            direction = "increased" if m2 > m1 else "decreased"
            unstable.append(
                f"{col}: {direction} by {half_delta_pct:.0f}% between first and second half "
                f"(mean={overall_mean:.0f}, variability={cv_pct:.0f}%)"
            )
        else:
            stable.append(f"{col}: stable (delta={half_delta_pct:.0f}%, cv={cv_pct:.0f}%)")

    n_unstable = len(unstable)
    n_total    = n_unstable + len(stable)

    if n_unstable >= 2:
        status     = "PROCESS INSTABILITY DETECTED"
        assessment = f"{n_unstable} of {n_total} sensors show sudden changes mid-window"
    elif n_unstable == 1:
        status     = "MINOR INSTABILITY OBSERVED"
        assessment = f"1 of {n_total} sensors shows a notable change pattern"
    else:
        status     = "STABLE OPERATION"
        assessment = f"All {n_total} monitored sensors are consistent throughout the window"

    ts = str(window_df["time"].iloc[0]) if "time" in window_df.columns else "?"
    return (
        f"ICS Security Monitor — {status}.\n"
        f"Monitoring window: {n} readings from {ts}.\n"
        f"Unstable sensors: [{'; '.join(unstable) if unstable else 'none'}].\n"
        f"Stable sensors (sample): [{', '.join(stable[:3]) if stable else 'none'}].\n"
        f"Assessment: {assessment}. "
        f"Classify: normal_operation or cyber_attack?"
    )

def convert_hai(path: Path, max_n: int = 200, seed: int = 42) -> list[dict]:
    baseline = _get_hai_baseline(path)
    gz_files = sorted(path.glob("test*.csv.gz"))[:3]
    if not gz_files:
        logger.error(f"No HAI test files in {path}"); return []

    all_samples = []
    for gz in gz_files:
        try:
            with gzip.open(gz, "rt", encoding="utf-8") as f:
                df = pd.read_csv(f)
            for start in range(0, len(df) - HAI_WINDOW, HAI_WINDOW):
                window = df.iloc[start: start + HAI_WINDOW]
                label  = "cyber_attack" if window["attack"].sum() > 0 else "normal_operation"
                text   = _hai_window_to_text_v3(window, baseline)
                all_samples.append({"text": text, "label": label})
        except Exception as e:
            logger.warning(f"HAI {gz}: {e}")

    attack_s = [s for s in all_samples if s["label"] == "cyber_attack"]
    normal_s = [s for s in all_samples if s["label"] == "normal_operation"]
    half     = max_n // 2
    sampled  = _sample(attack_s, half, seed) + _sample(normal_s, half, seed)
    random.Random(seed).shuffle(sampled)

    tasks = []
    for i, s in enumerate(sampled):
        tasks.append({
            "id": f"hai_{i}", "text": s["text"],
            "prompt_type": "power_cls",
            "prompt_kwargs": {"text": s["text"], "categories": HAI_CATEGORIES},
            "true_label": s["label"], "domain": "power", "dataset": "hai",
        })
    return tasks

# ─────────────────────────────────────────────────────────────────────────────
# UCI 家用电力（不变，3b/phi4 有效）
# ─────────────────────────────────────────────────────────────────────────────
UCI_CATEGORIES = "valid_reading, voltage_anomaly, power_anomaly, missing_data"

def _uci_row_to_text(row: dict) -> tuple[str, str]:
    issues    = []
    gap       = row.get("Global_active_power", "")
    volt      = row.get("Voltage", "")
    cur       = row.get("Global_intensity", "")
    sm1,sm2,sm3 = row.get("Sub_metering_1","?"), row.get("Sub_metering_2","?"), row.get("Sub_metering_3","?")
    # v4: use "incomplete" instead of "missing" to avoid model keying on the word "missing"
    incomplete = [k for k, v in row.items() if str(v).strip() == "?"]
    if incomplete:
        issues.append("missing_data")
    try:
        if float(gap) < 0:
            issues.append("power_anomaly")
    except:
        pass  # already captured via incomplete check above
    try:
        vf = float(volt)
        if vf > 250 or vf < 210:
            issues.append("voltage_anomaly")
    except:
        pass
    label = issues[0] if issues else "valid_reading"

    # Describe data completeness without using the word "missing"
    if incomplete:
        data_note = f"data gaps detected in {len(incomplete)} channel(s): {', '.join(incomplete[:3])}"
    else:
        data_note = "all measurement channels returned valid readings"

    text = (
        f"Home electricity meter record at {row.get('Date','?')} {row.get('Time','?')}: "
        f"active power = {gap} kW, supply voltage = {volt} V, current = {cur} A. "
        f"Sub-metering: kitchen={sm1} Wh, laundry={sm2} Wh, HVAC={sm3} Wh. "
        f"Completeness: {data_note}. "
        f"Normal ranges: voltage 210–250 V, active power ≥ 0 kW. "
        f"Classify this data record."
    )
    return text, label

def convert_uci(path: Path, max_n: int = 200, seed: int = 42) -> list[dict]:
    all_rows = []
    try:
        with open(path, encoding="latin-1") as f:
            reader = csv.DictReader(f, delimiter=";")
            for row in reader: all_rows.append(dict(row))
    except Exception as e:
        logger.error(f"UCI: {e}"); return []
    labeled = [(*_uci_row_to_text(r), r) for r in all_rows]
    by_cls  = {}
    for text, lbl, row in labeled:
        by_cls.setdefault(lbl, []).append((text, lbl, row))
    per_cls = max(1, max_n // len(by_cls))
    sampled = []
    for items in by_cls.values():
        sampled.extend(_sample(items, per_cls, seed))
    sampled = _sample(sampled, max_n, seed)
    tasks   = []
    for i, (text, lbl, _) in enumerate(sampled):
        tasks.append({"id": f"uci_{i}", "text": text,
                      "prompt_type": "power_cls",
                      "prompt_kwargs": {"text": text, "categories": UCI_CATEGORIES},
                      "true_label": lbl, "domain": "power", "dataset": "uci_power"})
    return tasks

# ─────────────────────────────────────────────────────────────────────────────
# ETT v3 — 代码预分类 + 描述性语言（不直接给出标签）
# 阈值：P70=16.6°C（elevated），P90=24.6°C（high alert）
# 文字策略：用"明确的范围描述"而非显式标签，保留真实分类难度
# ─────────────────────────────────────────────────────────────────────────────
ETT_HIGH      = 16.6
ETT_CRITICAL  = 24.6
ETT_CATS      = "normal_temperature, elevated_temperature, high_temperature_alert"
ETT_WINDOW    = 24

def _ett_text_v3(window: pd.DataFrame, label: str) -> str:
    ot_avg   = window["OT"].mean()
    ot_max   = window["OT"].max()
    ot_min   = window["OT"].min()
    ot_trend = window["OT"].iloc[-1] - window["OT"].iloc[0]
    row0     = window.iloc[0]

    # v4: 使用数值描述 + 明确参考区间，但避免在文本中嵌入标签关键词
    # high_temperature_alert: 使用 "critical limit" 而非 "elevated threshold"（避免模型提取 "elevated"）
    # elevated_temperature: 使用 "warning zone" 而非包含标签词汇的描述
    if ot_max >= ETT_CRITICAL:
        temp_desc = (f"oil temperature peaked at {ot_max:.1f}°C (24h average: {ot_avg:.1f}°C), "
                     f"exceeding the critical safety limit of {ETT_CRITICAL}°C")
    elif ot_avg >= ETT_HIGH:
        temp_desc = (f"oil temperature averaged {ot_avg:.1f}°C (peak: {ot_max:.1f}°C), "
                     f"above the normal ceiling of {ETT_HIGH}°C "
                     f"but still below the critical limit of {ETT_CRITICAL}°C")
    else:
        temp_desc = (f"oil temperature averaged {ot_avg:.1f}°C (peak: {ot_max:.1f}°C), "
                     f"within the normal operating range (ceiling: {ETT_HIGH}°C)")

    trend_str = (f"rising (+{ot_trend:.1f}°C over window)" if ot_trend > 0.5
                 else f"falling ({ot_trend:.1f}°C over window)" if ot_trend < -0.5
                 else "stable")

    return (
        f"Transformer thermal monitoring (24h window from {row0['date']}): "
        f"During this period, {temp_desc}. "
        f"Temperature range: min={ot_min:.1f}°C to max={ot_max:.1f}°C, trend: {trend_str}. "
        f"Electrical load: High={row0['HUFL']:.1f}/{row0['HULL']:.1f}W, "
        f"Mid={row0['MUFL']:.1f}/{row0['MULL']:.1f}W. "
        f"Status boundaries: normal<{ETT_HIGH}°C, warning zone={ETT_HIGH}-{ETT_CRITICAL}°C, critical>{ETT_CRITICAL}°C. "
        f"Classify the transformer operating status."
    )

def convert_ett(path: Path, max_n: int = 200, seed: int = 42) -> list[dict]:
    try:
        df = pd.read_csv(path)
    except Exception as e:
        logger.error(f"ETT: {e}"); return []

    all_samples = []
    for start in range(0, len(df) - ETT_WINDOW, ETT_WINDOW):
        window  = df.iloc[start: start + ETT_WINDOW]
        ot_avg  = window["OT"].mean()
        ot_max  = window["OT"].max()
        if ot_max >= ETT_CRITICAL:
            label = "high_temperature_alert"
        elif ot_avg >= ETT_HIGH:
            label = "elevated_temperature"
        else:
            label = "normal_temperature"
        text = _ett_text_v3(window, label)
        all_samples.append({"text": text, "label": label})

    by_cls = {}
    for s in all_samples:
        by_cls.setdefault(s["label"], []).append(s)
    per_cls = max(1, max_n // max(1, len(by_cls)))
    sampled = []
    for items in by_cls.values():
        sampled.extend(_sample(items, per_cls, seed))
    sampled = _sample(sampled, max_n, seed)

    tasks = []
    for i, s in enumerate(sampled):
        tasks.append({
            "id": f"ett_{i}", "text": s["text"],
            "prompt_type": "power_cls",
            "prompt_kwargs": {"text": s["text"], "categories": ETT_CATS},
            "true_label": s["label"], "domain": "power", "dataset": "ett",
        })
    return tasks

# ─────────────────────────────────────────────────────────────────────────────
# HuggingFace 通用数据集（不变）
# ─────────────────────────────────────────────────────────────────────────────
def _load_hf_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]

def convert_sst2(path: Path, max_n: int = 200, seed: int = 42) -> list[dict]:
    rows = _sample(_load_hf_jsonl(path), max_n, seed)
    return [{"id": f"sst2_{i}", "text": r["sentence"],
             "prompt_type": "general_cls",
             "prompt_kwargs": {"task_desc": "Determine the sentiment of the movie review",
                               "text": r["sentence"], "categories": "negative, positive"},
             "true_label": {0:"negative",1:"positive"}.get(int(r["label"]),"unknown"),
             "domain": "general", "dataset": "sst2"} for i, r in enumerate(rows)]

def convert_cola(path: Path, max_n: int = 200, seed: int = 42) -> list[dict]:
    rows = _sample(_load_hf_jsonl(path), max_n, seed)
    return [{"id": f"cola_{i}", "text": r["sentence"],
             "prompt_type": "general_cls",
             "prompt_kwargs": {"task_desc": "Is this sentence grammatically acceptable?",
                               "text": r["sentence"], "categories": "acceptable, unacceptable"},
             "true_label": {0:"unacceptable",1:"acceptable"}.get(int(r["label"]),"unknown"),
             "domain": "general", "dataset": "cola"} for i, r in enumerate(rows)]

def convert_boolq(path: Path, max_n: int = 200, seed: int = 42) -> list[dict]:
    rows     = _sample(_load_hf_jsonl(path), max_n, seed)
    lmap     = {"0":"no","1":"yes",0:"no",1:"yes"}
    return [{"id": f"boolq_{i}", "text": f"{r['passage'][:400]} | Q: {r['question']}",
             "prompt_type": "boolqa",
             "prompt_kwargs": {"passage": r["passage"][:400], "question": r["question"]},
             "true_label": lmap.get(r["label"],"no"),
             "domain": "general", "dataset": "boolq"} for i, r in enumerate(rows)]

def convert_rte(path: Path, max_n: int = 200, seed: int = 42) -> list[dict]:
    rows = _sample(_load_hf_jsonl(path), max_n, seed)
    lmap = {"0":"entailment","1":"not_entailment"}
    return [{"id": f"rte_{i}", "text": f"{r['premise']} | {r['hypothesis']}",
             "prompt_type": "nli",
             "prompt_kwargs": {"premise": r["premise"], "hypothesis": r["hypothesis"]},
             "true_label": lmap.get(str(r["label"]),"not_entailment"),
             "domain": "general", "dataset": "rte"} for i, r in enumerate(rows)]

def _parse_choices(raw) -> tuple[list,list]:
    if isinstance(raw, dict):
        return raw["text"], raw.get("label",[])
    if isinstance(raw, str):
        try:
            d = __import__("ast").literal_eval(raw)
            return d["text"], d.get("label",[])
        except: pass
    return [], []

def convert_arc_easy(path: Path, max_n: int = 200, seed: int = 42) -> list[dict]:
    rows, tasks = _sample(_load_hf_jsonl(path), max_n, seed), []
    for i, row in enumerate(rows):
        texts, labels = _parse_choices(row["choices"])
        if not texts: continue
        options = "\n".join(f"{l}. {t}" for l,t in zip(labels or "ABCD",texts))
        tasks.append({"id":f"arc_{i}","text":row["question"],
                      "prompt_type":"mcq","prompt_kwargs":{"question":row["question"],"options":options},
                      "true_label":row["answerKey"],"domain":"general","dataset":"arc_easy"})
    return tasks

def convert_openbookqa(path: Path, max_n: int = 200, seed: int = 42) -> list[dict]:
    rows, tasks = _sample(_load_hf_jsonl(path), max_n, seed), []
    for i, row in enumerate(rows):
        texts, labels = _parse_choices(row["choices"])
        if not texts: continue
        options = "\n".join(f"{l}. {t}" for l,t in zip(labels or "ABCD",texts))
        tasks.append({"id":f"obqa_{i}","text":row["question_stem"],
                      "prompt_type":"mcq","prompt_kwargs":{"question":row["question_stem"],"options":options},
                      "true_label":row["answerKey"],"domain":"general","dataset":"openbookqa"})
    return tasks
