"""OpenAI 兼容 LLM 客户端封装（含显式指数退避重试与 SHA-256 离线磁盘缓存）。"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    OpenAI,
    RateLimitError,
)

from mingjing.config import LLMSettings, resolve_project_path


@dataclass
class LLMCompletionResult:
    content: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    latency_ms: float
    cache_hit: bool


class LLMClient:
    """封装 openai 3.x SDK，支持确定性请求缓存（绝不落盘 API Key）。"""

    def __init__(
        self,
        settings: LLMSettings,
        use_cache: bool = True,
        cache_dir: str | Path = "eval/cache",
        max_retries: int = 2,
    ) -> None:
        self.settings = settings
        self.use_cache = use_cache
        self.cache_dir = resolve_project_path(cache_dir)
        self.max_retries = max_retries
        self._client: OpenAI | None = None

    def _ensure_client(self) -> OpenAI:
        if self._client is not None:
            return self._client
        api_key = self.settings.llm_api_key.strip()
        if not api_key:
            raise RuntimeError(
                "缺少有效的 LLM_API_KEY。请在项目根目录 .env 中配置真实密钥；"
                "按设计文档 §6.6 原则，启动阶段禁止在无密钥状态下静默降级。"
            )
        self._client = OpenAI(
            api_key=api_key,
            base_url=self.settings.llm_base_url.strip(),
            timeout=self.settings.llm_timeout_sec,
            max_retries=0,
        )
        return self._client

    def _build_cache_key(
        self,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int,
        response_format: dict[str, Any] | None,
    ) -> tuple[str, dict[str, Any]]:
        payload = {
            "base_url": self.settings.llm_base_url.strip().rstrip("/"),
            "model": self.settings.llm_model.strip(),
            "temperature": temperature,
            "max_tokens": max_tokens,
            "response_format": response_format,
            "messages": messages,
        }
        canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        return digest, payload

    def _cache_path(self, cache_key: str) -> Path:
        return self.cache_dir / f"{cache_key[:16]}.json"

    def _read_cache(self, cache_key: str) -> LLMCompletionResult | None:
        path = self._cache_path(cache_key)
        if not path.exists():
            return None
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        return LLMCompletionResult(
            content=str(record.get("response_content", "")),
            model=str(record.get("model", self.settings.llm_model)),
            prompt_tokens=int(record.get("prompt_tokens", 0)),
            completion_tokens=int(record.get("completion_tokens", 0)),
            total_tokens=int(record.get("total_tokens", 0)),
            latency_ms=float(record.get("latency_ms", 0.0)),
            cache_hit=True,
        )

    def _write_cache(
        self,
        cache_key: str,
        request_meta: dict[str, Any],
        result: LLMCompletionResult,
    ) -> None:
        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            record = {
                "cache_key": cache_key,
                "request_meta": request_meta,
                "response_content": result.content,
                "model": result.model,
                "prompt_tokens": result.prompt_tokens,
                "completion_tokens": result.completion_tokens,
                "total_tokens": result.total_tokens,
                "latency_ms": result.latency_ms,
                "cached_at": datetime.now(timezone.utc).isoformat(),
            }
            self._cache_path(cache_key).write_text(
                json.dumps(record, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except OSError:
            # 缓存写入失败不影响主流程返回
            pass

    def complete(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.0,
        max_tokens: int = 1536,
        response_format: dict[str, Any] | None = None,
    ) -> LLMCompletionResult:
        cache_key, request_meta = self._build_cache_key(
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            response_format=response_format,
        )
        if self.use_cache:
            cached = self._read_cache(cache_key)
            if cached is not None:
                return cached

        client = self._ensure_client()
        backoff_schedule = (0.5, 1.5)
        last_error: Exception | None = None

        for attempt in range(self.max_retries + 1):
            t0 = time.monotonic()
            try:
                kwargs: dict[str, Any] = {
                    "model": self.settings.llm_model.strip(),
                    "messages": messages,
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                }
                if response_format is not None:
                    kwargs["response_format"] = response_format
                resp = client.chat.completions.create(**kwargs)
                latency_ms = round((time.monotonic() - t0) * 1000.0, 2)

                content = resp.choices[0].message.content or ""
                usage = resp.usage
                prompt_tokens = int(usage.prompt_tokens) if usage is not None else 0
                completion_tokens = (
                    int(usage.completion_tokens) if usage is not None else 0
                )
                total_tokens = int(usage.total_tokens) if usage is not None else 0
                model_id = str(getattr(resp, "model", None) or self.settings.llm_model)

                result = LLMCompletionResult(
                    content=content,
                    model=model_id,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    total_tokens=total_tokens,
                    latency_ms=latency_ms,
                    cache_hit=False,
                )
                if self.use_cache:
                    self._write_cache(cache_key, request_meta, result)
                return result
            except (APITimeoutError, APIConnectionError, RateLimitError) as exc:
                last_error = exc
            except APIStatusError as exc:
                if exc.status_code < 500 and exc.status_code != 429:
                    raise
                last_error = exc

            if attempt < self.max_retries:
                sleep_s = backoff_schedule[min(attempt, len(backoff_schedule) - 1)]
                time.sleep(sleep_s)

        raise RuntimeError(
            f"LLM API 在重试 {self.max_retries} 次后仍失败: {last_error}"
        ) from last_error
