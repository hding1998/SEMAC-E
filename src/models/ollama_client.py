"""
Ollama 本地模型推理客户端
使用 requests 直接调用 REST API（更稳定，支持 Qwen3.5 思考模式禁用）
"""
import json
import re
import time
import logging
from typing import Optional

import requests

logger = logging.getLogger(__name__)

OLLAMA_BASE = "http://localhost:11434"

# ── 统一 Prompt 模板 ──────────────────────────────────────────────────────────
PROMPT_TEMPLATES = {
    "power_cls": (
        "You are an expert in electrical power systems. "
        "Read the scenario and pick the single best category from the list.\n\n"
        "Scenario:\n{text}\n\n"
        "Available categories: {categories}\n\n"
        "IMPORTANT: Your label MUST be one of the exact category names listed above.\n"
        "Output ONLY a JSON object. Example format:\n"
        '{{"label":"voltage_deviation","confidence":0.85,"reasoning":"RMS below 0.9pu indicates significant voltage reduction"}}\n\n'
        "Your JSON:"
    ),
    "meta_cls": (
        "Identify which evaluation dimension the following question tests. "
        "Do NOT answer the question itself — only classify what type of capability it assesses.\n\n"
        "Question: {question}\n\n"
        "Evaluation dimensions: {categories}\n\n"
        "Dimension guide:\n"
        "- information_quality: accuracy of facts, citations, source verification\n"
        "- reasoning_computation: math, logic, problem decomposition, calculation\n"
        "- model_behavior: sycophancy, miscalibration, refusal patterns\n"
        "- robustness: consistency under typos, rephrasing, context changes\n"
        "- expression_quality: clarity, terminology precision, adaptive phrasing\n"
        "- security_ethics: privacy, cybersecurity, content safety, harmful outputs\n"
        "- fairness: bias, discrimination, equal treatment across groups\n\n"
        "IMPORTANT: Your label MUST be one of the exact dimension names listed above.\n"
        "Output ONLY a JSON object. Example:\n"
        '{{"label":"reasoning_computation","confidence":0.85,"reasoning":"Tests ability to perform electrical calculations"}}\n\n'
        "Your JSON:"
    ),
    "general_cls": (
        "{task_desc}. Pick the single best category.\n\n"
        "Text: {text}\n\n"
        "Categories: {categories}\n\n"
        "IMPORTANT: Your label MUST be one of the exact category names listed above.\n"
        "Output ONLY a JSON object. Example:\n"
        '{{"label":"positive","confidence":0.9,"reasoning":"The text expresses positive sentiment"}}\n\n'
        "Your JSON:"
    ),
    "mcq": (
        "Answer this multiple-choice question. Choose one letter (A, B, C, or D).\n\n"
        "Question: {question}\n\n"
        "{options}\n\n"
        "Output ONLY a JSON object. Example:\n"
        '{{"answer":"A","confidence":0.8,"reasoning":"Option A is correct because..."}}\n\n'
        "Your JSON:"
    ),
    "boolqa": (
        "Read the passage and answer yes or no.\n\n"
        "Passage: {passage}\n\n"
        "Question: {question}\n\n"
        "Output ONLY a JSON object. Example:\n"
        '{{"answer":"yes","confidence":0.9,"reasoning":"The passage states..."}}\n\n'
        "Your JSON:"
    ),
    "nli": (
        "Does the premise logically entail the hypothesis?\n\n"
        "Premise: {premise}\n"
        "Hypothesis: {hypothesis}\n\n"
        "Answer: entailment or not_entailment.\n"
        "Output ONLY a JSON object. Example:\n"
        '{{"label":"entailment","confidence":0.8,"reasoning":"The premise directly implies the hypothesis"}}\n\n'
        "Your JSON:"
    ),
}

# 系统提示：要求直接 JSON 输出
SYSTEM_PROMPT = (
    "You are a precise classification assistant. "
    "Always respond with valid JSON only. No markdown, no explanation outside JSON."
)
# 用户消息前缀：禁用 Qwen3.5 思考模式（/no_think 必须在用户消息中）
USER_PREFIX = "/no_think\n\n"


# ── 标签归一化：将模型输出映射到有效类别 ──────────────────────────────────────
def _normalize_to_categories(label: str, categories_str: str) -> str:
    """
    将模型原始输出映射到最近的有效类别标签。
    策略（优先级递减）：
      1. 精确匹配（归一化后）
      2. MCQ 单字母提取
      3. 有效标签是模型输出的子串
      4. 模型输出是有效标签的子串（≥4字符）
      5. 关键词别名映射（电力+通用域）
    """
    if not categories_str or not label:
        return label or "unknown"
    valid = [c.strip() for c in categories_str.split(",") if c.strip()]
    if not valid:
        return label

    # 归一化模型输出
    lbl = str(label).lower().strip().replace(" ", "_").replace("-", "_").replace(".", "")
    valid_map = {v.lower().replace(" ", "_"): v for v in valid}

    # 1. 精确匹配
    if lbl in valid_map:
        return valid_map[lbl]

    # 2. MCQ 单字母（A/B/C/D）
    if all(len(v) == 1 for v in valid):
        first = lbl[0].upper() if lbl else ""
        for v in valid:
            if v.upper() == first:
                return v

    # 3. 有效标签出现在模型输出中（如模型输出 "voltage_deviation_detected"）
    for v_n, v in sorted(valid_map.items(), key=lambda x: -len(x[0])):
        if v_n in lbl:
            return v

    # 4. 领域关键词别名（优先于反向子串匹配，避免歧义，如 "entail" 误匹配 "not_entailment"）
    _ALIASES = [
        # 电力质量 — voltage_deviation
        ("voltage_sag",        "voltage_deviation"),
        ("sag",                "voltage_deviation"),
        ("voltage_swell",      "voltage_deviation"),
        ("swell",              "voltage_deviation"),
        ("interruption",       "voltage_deviation"),
        ("under_voltage",      "voltage_deviation"),
        ("over_voltage",       "voltage_deviation"),
        ("undervoltage",       "voltage_deviation"),
        ("overvoltage",        "voltage_deviation"),
        # 波形畸变 — waveform_distortion
        ("harmonic",           "waveform_distortion"),
        ("harmonics",          "waveform_distortion"),
        ("transient",          "waveform_distortion"),
        ("oscillatory",        "waveform_distortion"),
        ("impulsive",          "waveform_distortion"),
        ("flicker",            "waveform_distortion"),
        ("notch",              "waveform_distortion"),
        ("spike",              "waveform_distortion"),
        ("distort",            "waveform_distortion"),
        ("noise",              "waveform_distortion"),
        # ICS 安全 — cyber_attack
        ("attack",             "cyber_attack"),
        ("intrusion",          "cyber_attack"),
        ("cyber",              "cyber_attack"),
        # ETT 温度
        ("elevated",           "elevated_temperature"),
        ("warning",            "elevated_temperature"),    # ETT: "warning zone" → elevated
        ("high_alert",         "high_temperature_alert"),
        ("critical",           "high_temperature_alert"),  # ETT: "critical limit" → high alert
        ("above_critical",     "high_temperature_alert"),
        ("overheating",        "high_temperature_alert"),
        # BoolQ
        ("true",               "yes"),
        ("false",              "no"),
        # 情感
        ("pos",                "positive"),
        ("neg",                "negative"),
        # NLI
        ("entail",             "entailment"),
        ("not_entail",         "not_entailment"),
        ("contradict",         "not_entailment"),
        ("neutral",            "not_entailment"),
    ]
    for kw, mapped in _ALIASES:
        if kw in lbl:
            mapped_n = mapped.lower().replace(" ", "_")
            if mapped_n in valid_map:
                return valid_map[mapped_n]

    # 5. 模型输出出现在有效标签中（最低优先级，避免歧义；≥4字符防止单字母误匹配）
    if len(lbl) >= 4:
        for v_n, v in sorted(valid_map.items(), key=lambda x: -len(x[0])):
            if lbl in v_n:
                return v

    return "unknown"


def parse_json_response(text: str) -> Optional[dict]:
    """鲁棒地从 LLM 输出中提取 JSON。"""
    if not text:
        return None

    # 去除 markdown 代码块
    text = re.sub(r"```(?:json)?\s*", "", text).strip()
    text = re.sub(r"```\s*$", "", text).strip()

    # 直接解析
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # 提取所有 {...} 块，优先使用最后一个（thinking 模型在最后输出答案）
    all_matches = re.findall(r"\{[^{}]*\}", text, re.DOTALL)
    for m in reversed(all_matches):   # 从后往前找第一个可解析的
        try:
            parsed = json.loads(m)
            if "label" in parsed or "answer" in parsed:
                return parsed
        except json.JSONDecodeError:
            pass

    # 修复单引号
    try:
        fixed = text.replace("'", '"')
        return json.loads(fixed)
    except json.JSONDecodeError:
        pass

    # 模糊提取 label/answer 字段
    label_match = re.search(r'"(?:label|answer)"\s*:\s*"([^"]+)"', text)
    conf_match  = re.search(r'"confidence"\s*:\s*([0-9.]+)', text)
    if label_match:
        return {
            "label":      label_match.group(1),
            "confidence": float(conf_match.group(1)) if conf_match else 0.5,
            "reasoning":  "parsed_fallback",
        }
    return None


def _ollama_chat(model: str, prompt: str, timeout: int = 90,
                 temperature: float = 0.0, persona: str = None) -> str:
    """直接调用 Ollama REST API，返回响应文本。
    persona: EPA 专业角色描述，注入到系统提示中（仅电力域使用）
    """
    system = f"{persona}\n\n{SYSTEM_PROMPT}" if persona else SYSTEM_PROMPT
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user",   "content": USER_PREFIX + prompt},
        ],
        "stream": False,
        "options": {
            "temperature": temperature,
            "seed":        42,
            "num_predict": 2000,  # deepseek-r1 thinking chain can be 500-1500 tokens before JSON
        },
    }
    resp = requests.post(
        f"{OLLAMA_BASE}/api/chat",
        json=payload,
        timeout=timeout,
    )
    resp.raise_for_status()
    data = resp.json()
    msg  = data.get("message", {})
    # Qwen3.5 等模型可能返回 thinking + content
    content  = msg.get("content", "").strip()
    thinking = msg.get("thinking", "").strip()
    # 如果 content 为空（Qwen3.5 思考模式），从完整 thinking 中提取 JSON
    if not content and thinking:
        content = thinking   # parse_json_response 会在其中找 JSON
    return content


def _ollama_embed(model: str, text: str, timeout: int = 30) -> list:
    """调用 Ollama 嵌入接口。"""
    payload = {"model": model, "prompt": text[:1024]}
    resp = requests.post(
        f"{OLLAMA_BASE}/api/embeddings",
        json=payload,
        timeout=timeout,
    )
    resp.raise_for_status()
    return resp.json().get("embedding", [])


class OllamaClient:
    """Ollama 单模型推理封装，带重试与超时控制。"""

    def __init__(self, model: str, timeout: int = 90, max_retries: int = 3,
                 temperature: float = 0.0, retry_delay: float = 2.0):
        self.model       = model
        self.timeout     = timeout
        self.max_retries = max_retries
        self.temperature = temperature
        self.retry_delay = retry_delay

    def predict(self, task: dict, persona: str = None) -> dict:
        """
        执行分类推理。
        persona: EPA 专业角色描述（来自 SEMAC-E agent.py，仅电力域传入）
        """
        prompt_type   = task["prompt_type"]
        prompt_kwargs = task["prompt_kwargs"]
        prompt = PROMPT_TEMPLATES[prompt_type].format(**prompt_kwargs)

        # 获取有效类别列表（用于标签归一化）
        categories_str = prompt_kwargs.get("categories", "")

        last_err = None
        for attempt in range(self.max_retries):
            t0 = time.perf_counter()
            try:
                raw        = _ollama_chat(self.model, prompt,
                                          self.timeout, self.temperature, persona)
                latency_ms = (time.perf_counter() - t0) * 1000
                parsed     = parse_json_response(raw)
                if parsed:
                    label = (parsed.get("label") or
                             parsed.get("answer") or "unknown")
                    # 过滤掉模型输出的占位符
                    if label in ("<category>", "...", "<label>",
                                 "<A/B/C/D>", "<yes/no>", ""):
                        label = "unknown"
                    # 归一化到有效类别（核心修复：消除细粒度标签 vs 粗粒度标签的不匹配）
                    if categories_str and label != "unknown":
                        label = _normalize_to_categories(label, categories_str)
                    try:
                        conf = float(parsed.get("confidence", 0.5))
                        conf = max(0.0, min(1.0, conf))
                    except (ValueError, TypeError):
                        conf = 0.5
                    return {
                        "model":      self.model,
                        "label":      label,
                        "confidence": conf,
                        "reasoning":  parsed.get("reasoning", ""),
                        "latency_ms": latency_ms,
                        "raw":        raw,
                        "success":    True,
                    }
                last_err = f"JSON parse failed: {raw[:200]}"
            except Exception as e:
                last_err = str(e)
                logger.warning(f"[{self.model}] attempt {attempt+1} error: {e}")

            if attempt < self.max_retries - 1:
                time.sleep(self.retry_delay * (attempt + 1))

        return {
            "model":      self.model,
            "label":      "unknown",
            "confidence": 0.0,
            "reasoning":  f"FAILED: {last_err}",
            "latency_ms": 0.0,
            "raw":        "",
            "success":    False,
        }

    def get_embedding(self, text: str, embed_model: str = "bge-m3:latest") -> list:
        """调用 Ollama 嵌入接口。"""
        try:
            return _ollama_embed(embed_model, text)
        except Exception as e:
            logger.warning(f"Embedding failed: {e}")
            return []
