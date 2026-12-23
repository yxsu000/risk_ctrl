"""明镜 / Mingjing 分层配置管理：LLM 环境配置与引擎消融参数。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class LLMSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    llm_api_key: str = Field(default="", alias="LLM_API_KEY")
    llm_base_url: str = Field(default="https://api.deepseek.com/v1", alias="LLM_BASE_URL")
    llm_model: str = Field(default="deepseek-chat", alias="LLM_MODEL")
    llm_timeout_sec: float = Field(default=30.0, alias="LLM_TIMEOUT_SEC")


class EngineConfig(BaseModel):
    exp_name: str = "default"
    enable_rules: bool = True
    enable_bm25: bool = True
    enable_llm: bool = True
    enable_exemptions: bool = True
    enable_rewrite: bool = False
    short_text_limit: int = Field(default=0, ge=0)
    top_k_clauses: int = Field(default=8, ge=1)
    negation_window_chars: int = Field(default=16, ge=0)
    exemption_confidence_threshold: float = Field(default=0.75, ge=0.0, le=1.0)
    llm_confidence_threshold: float = Field(default=0.60, ge=0.0, le=1.0)
    enforce_clause_whitelist: bool = True
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_tokens: int = Field(default=1536, ge=64)
    use_cache: bool = True
    cache_dir: str = "eval/cache"
    data_dir: str = "data/regulations"
    # 以下单价用于按真实 token 用量估算 RMB 成本（与实际计费账单分开披露）
    input_price_per_1m_cny: float = Field(default=2.0, ge=0.0)
    output_price_per_1m_cny: float = Field(default=8.0, ge=0.0)


def resolve_project_path(raw_path: str | Path) -> Path:
    path = Path(raw_path)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def load_engine_config(path: str | Path | None = None, **overrides: Any) -> EngineConfig:
    data: dict[str, Any] = {}
    if path is not None:
        cfg_path = Path(path)
        if not cfg_path.exists():
            cfg_path = resolve_project_path(path)
        loaded = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        if loaded is not None:
            if not isinstance(loaded, dict):
                raise ValueError(f"配置文件必须为 YAML 映射对象: {cfg_path}")
            data.update(loaded)
    for key, value in overrides.items():
        if value is not None:
            data[key] = value
    return EngineConfig.model_validate(data)
