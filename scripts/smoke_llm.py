#!/usr/bin/env python3
"""明镜 / Mingjing P0 LLM 端点连通性最小验证脚本（openai 3.x）。

硬约束（设计文档 §6.6）：
- 缺少 .env 或 LLM_API_KEY 为空时立即报错并以退出码 1 终止，绝不静默降级。
- 固定 temperature=0，打印 model 名、回复文本、token 用量与端到端延迟。
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parent.parent


class LLMSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    llm_api_key: str = Field(default="", alias="LLM_API_KEY")
    llm_base_url: str = Field(default="https://api.deepseek.com/v1", alias="LLM_BASE_URL")
    llm_model: str = Field(default="deepseek-chat", alias="LLM_MODEL")
    llm_timeout_sec: float = Field(default=30.0, alias="LLM_TIMEOUT_SEC")


def main() -> int:
    load_dotenv(ROOT / ".env", override=False)
    settings = LLMSettings()

    if not settings.llm_api_key.strip():
        print(
            "[ERROR] 缺少有效的 LLM_API_KEY。请先执行：\n"
            "  cp .env.example .env\n"
            "并在 .env 中填入真实的 API Key（.env 已被 .gitignore 排除）。\n"
            "按设计文档 §6.6 原则，启动阶段禁止在无密钥状态下静默降级。",
            file=sys.stderr,
        )
        return 1

    client = OpenAI(
        api_key=settings.llm_api_key.strip(),
        base_url=settings.llm_base_url.strip(),
        timeout=settings.llm_timeout_sec,
        max_retries=1,
    )

    t0 = time.monotonic()
    resp = client.chat.completions.create(
        model=settings.llm_model,
        messages=[{"role": "user", "content": "请仅回复：OK"}],
        temperature=0,
        max_tokens=16,
    )
    latency_ms = int((time.monotonic() - t0) * 1000)

    choice = resp.choices[0].message.content or ""
    usage = resp.usage
    print(f"status=OK")
    print(f"model={resp.model}")
    print(f"base_url={settings.llm_base_url}")
    print(f"reply={choice.strip()}")
    if usage is not None:
        print(f"prompt_tokens={usage.prompt_tokens}")
        print(f"completion_tokens={usage.completion_tokens}")
        print(f"total_tokens={usage.total_tokens}")
    print(f"latency_ms={latency_ms}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
