"""
云端 API 推理客户端
支持：DeepSeek（OpenAI 兼容）、Kimi（Moonshot）
带 token 用量统计和预算控制
"""
import json
import re
import time
import logging
from typing import Optional

from openai import OpenAI

from src.models.ollama_client import PROMPT_TEMPLATES, parse_json_response

logger = logging.getLogger(__name__)


class CloudClient:
    """
    统一云端 API 客户端。
    自动追踪 token 消耗与估算费用。
    """

    def __init__(self, provider: str, api_cfg: dict,
                 budget_cny: float = 80.0,
                 max_retries: int = 3, retry_delay: float = 3.0,
                 temperature: float = 0.0):
        self.provider    = provider
        self.model       = api_cfg["model"]
        self.cost_per_1k = api_cfg.get("cost_per_1k_tokens", 0.01)
        self.budget_cny  = budget_cny
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.temperature = temperature

        self._client = OpenAI(
            api_key=api_cfg["api_key"],
            base_url=api_cfg["base_url"],
            timeout=60.0,
        )

        # 累积用量
        self.total_tokens = 0
        self.total_cost   = 0.0
        self.call_count   = 0

    @property
    def budget_remaining(self) -> float:
        return self.budget_cny - self.total_cost

    def _call(self, prompt: str) -> tuple[str, int]:
        """返回 (文本, token数)。"""
        resp = self._client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=self.temperature,
            max_tokens=256,
        )
        text   = resp.choices[0].message.content or ""
        tokens = resp.usage.total_tokens if resp.usage else len(prompt.split()) * 2
        return text, tokens

    def predict(self, task: dict) -> dict:
        """与 OllamaClient.predict 接口兼容。"""
        if self.total_cost >= self.budget_cny:
            logger.warning(f"Cloud budget exhausted ({self.total_cost:.2f} ≥ {self.budget_cny:.2f} CNY)")
            return {"model": self.model, "label": "budget_exceeded",
                    "confidence": 0.0, "reasoning": "budget_exceeded",
                    "latency_ms": 0.0, "raw": "", "success": False}

        prompt_type   = task["prompt_type"]
        prompt_kwargs = task["prompt_kwargs"]
        prompt = PROMPT_TEMPLATES[prompt_type].format(**prompt_kwargs)

        last_err = None
        for attempt in range(self.max_retries):
            t0 = time.perf_counter()
            try:
                raw, tokens = self._call(prompt)
                latency_ms  = (time.perf_counter() - t0) * 1000

                cost = tokens / 1000 * self.cost_per_1k
                self.total_tokens += tokens
                self.total_cost   += cost
                self.call_count   += 1

                parsed = parse_json_response(raw)
                if parsed:
                    return {
                        "model":      f"{self.provider}/{self.model}",
                        "label":      parsed.get("label") or parsed.get("answer", "unknown"),
                        "confidence": float(parsed.get("confidence", 0.9)),
                        "reasoning":  parsed.get("reasoning", ""),
                        "latency_ms": latency_ms,
                        "raw":        raw,
                        "success":    True,
                        "tokens":     tokens,
                        "cost_cny":   cost,
                    }
                last_err = f"JSON parse failed: {raw[:200]}"
            except Exception as e:
                last_err = str(e)
                logger.warning(f"[{self.provider}] attempt {attempt+1}: {e}")
                if "rate_limit" in str(e).lower() or "429" in str(e):
                    time.sleep(self.retry_delay * 4)
                else:
                    time.sleep(self.retry_delay * (attempt + 1))

        return {
            "model":      f"{self.provider}/{self.model}",
            "label":      "unknown",
            "confidence": 0.0,
            "reasoning":  f"FAILED: {last_err}",
            "latency_ms": 0.0,
            "raw":        "",
            "success":    False,
        }

    def usage_summary(self) -> dict:
        return {
            "provider":     self.provider,
            "calls":        self.call_count,
            "total_tokens": self.total_tokens,
            "total_cost_cny": round(self.total_cost, 4),
            "budget_remaining_cny": round(self.budget_remaining, 4),
        }
