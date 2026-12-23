"""轨道 B：LLM 语义审核器（结构化 JSON 校验、偏移校准、条款/豁免白名单防幻觉）。"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from pydantic import ValidationError

from mingjing.config import EngineConfig
from mingjing.kb.regulation_kb import RegulationKB
from mingjing.llm.client import LLMClient
from mingjing.llm.prompts import PROMPT_VERSION_HASH, render_review_prompt
from mingjing.schemas import (
    Clause,
    ExemptionRule,
    LLMExemptionDecision,
    LLMFinding,
    LLMReviewResponse,
    RuleHit,
)

_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)
_SURROUNDING_QUOTES = "\"'“”‘’「」『』"


def _extract_json_object(raw: str) -> dict:
    cleaned = _CODE_FENCE_RE.sub("", raw.strip()).strip()
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        first = cleaned.find("{")
        last = cleaned.rfind("}")
        if first == -1 or last <= first:
            raise
        data = json.loads(cleaned[first : last + 1])
    if not isinstance(data, dict):
        raise ValueError("LLM 顶层 JSON 必须为对象")
    return data


def _realign_surface(
    text: str,
    surface: str,
    orig_start: int,
    orig_end: int,
) -> tuple[int, int, str] | None:
    """将 LLM 输出的 surface 对齐回原文精确字符区间；不在原文中则返回 None。"""
    if not surface:
        return None
    if 0 <= orig_start < orig_end <= len(text) and text[orig_start:orig_end] == surface:
        return orig_start, orig_end, surface

    candidates: list[str] = [surface]
    stripped = surface.strip(_SURROUNDING_QUOTES).strip()
    if stripped and stripped != surface:
        candidates.append(stripped)

    for cand in candidates:
        positions: list[int] = []
        cursor = 0
        while True:
            idx = text.find(cand, cursor)
            if idx == -1:
                break
            positions.append(idx)
            cursor = idx + 1
        if positions:
            best_start = min(positions, key=lambda pos: abs(pos - orig_start))
            return best_start, best_start + len(cand), cand
    return None


@dataclass
class ReviewOutcome:
    response: LLMReviewResponse
    model: str
    prompt_version_hash: str
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0
    cache_hit: bool = False
    warnings: list[str] = field(default_factory=list)


class LLMReviewer:
    """调用 LLM 执行语义复核，并在输出端硬性拦截条款与片段幻觉。"""

    def __init__(
        self,
        client: LLMClient,
        kb: RegulationKB,
        config: EngineConfig,
    ) -> None:
        self.client = client
        self.kb = kb
        self.config = config

    def _parse_with_retry(
        self,
        base_messages: list[dict[str, str]],
    ) -> tuple[LLMReviewResponse, str, int, int, float, bool, list[str]]:
        messages = list(base_messages)
        total_in = 0
        total_out = 0
        total_ms = 0.0
        cache_hit = True
        model_id = ""
        warnings: list[str] = []

        last_err: Exception | None = None
        for attempt in range(2):
            completion = self.client.complete(
                messages=messages,
                temperature=self.config.temperature,
                max_tokens=self.config.max_tokens,
                response_format={"type": "json_object"},
            )
            model_id = completion.model
            total_in += completion.prompt_tokens
            total_out += completion.completion_tokens
            total_ms += completion.latency_ms
            cache_hit = cache_hit and completion.cache_hit

            try:
                raw_dict = _extract_json_object(completion.content)
                parsed = LLMReviewResponse.model_validate(raw_dict)
                return (
                    parsed,
                    model_id,
                    total_in,
                    total_out,
                    round(total_ms, 2),
                    cache_hit,
                    warnings,
                )
            except (json.JSONDecodeError, ValidationError, ValueError) as exc:
                last_err = exc
                if attempt == 0:
                    warnings.append(f"LLM 输出结构校验失败，触发重试: {exc}")
                    messages = [
                        *base_messages,
                        {"role": "assistant", "content": completion.content},
                        {
                            "role": "user",
                            "content": (
                                f"上一次输出未通过 JSON/Schema 校验（错误：{exc}）。"
                                "请严格按照要求仅输出合法 JSON 对象。"
                            ),
                        },
                    ]

        warnings.append(f"LLM 输出在重试 1 次后仍未通过校验，已降级为人工复核: {last_err}")
        fallback = LLMReviewResponse(
            findings=[],
            exemptions=[],
            needs_human=True,
            notes=f"LLM输出解析失败，需人工复核: {last_err}",
        )
        return (
            fallback,
            model_id,
            total_in,
            total_out,
            round(total_ms, 2),
            cache_hit,
            warnings,
        )

    def _post_validate(
        self,
        text: str,
        raw_response: LLMReviewResponse,
    ) -> tuple[LLMReviewResponse, list[str]]:
        warnings: list[str] = []
        valid_findings: list[LLMFinding] = []

        for idx, item in enumerate(raw_response.findings):
            aligned = _realign_surface(text, item.surface, item.start, item.end)
            if aligned is None:
                warnings.append(
                    f"丢弃幻觉 finding[{idx}]：surface={item.surface!r} 未出现在待审文案中"
                )
                continue
            start, end, surface = aligned
            kept_clauses = list(item.violated_clauses)
            if self.config.enforce_clause_whitelist:
                filtered: list[str] = []
                for cid in kept_clauses:
                    if self.kb.get_clause(cid) is not None:
                        if cid not in filtered:
                            filtered.append(cid)
                    else:
                        warnings.append(
                            f"finding[{idx}] 引用了不存在的 clause_id={cid!r}，已剔除"
                        )
                if not filtered:
                    warnings.append(
                        f"丢弃 finding[{idx}]（surface={surface!r}）：无有效白名单条款支撑"
                    )
                    continue
                kept_clauses = filtered

            valid_findings.append(
                item.model_copy(
                    update={
                        "start": start,
                        "end": end,
                        "surface": surface,
                        "violated_clauses": kept_clauses,
                    }
                )
            )

        valid_exemptions: list[LLMExemptionDecision] = []
        for idx, ex in enumerate(raw_response.exemptions):
            if self.kb.get_exemption(ex.exemption_id) is None:
                warnings.append(
                    f"丢弃无效 exemption[{idx}]：exemption_id={ex.exemption_id!r} 不存在于豁免库"
                )
                continue
            aligned = _realign_surface(text, ex.surface, ex.start, ex.end)
            if aligned is not None:
                start, end, surface = aligned
                ex = ex.model_copy(update={"start": start, "end": end, "surface": surface})
            valid_exemptions.append(ex)

        return (
            raw_response.model_copy(
                update={
                    "findings": valid_findings,
                    "exemptions": valid_exemptions,
                }
            ),
            warnings,
        )

    def review(
        self,
        text: str,
        rule_hits: list[RuleHit],
        clauses: list[Clause],
        exemptions: list[ExemptionRule],
    ) -> ReviewOutcome:
        messages = render_review_prompt(
            text=text,
            clauses=clauses,
            exemptions=exemptions,
            rule_hits=rule_hits,
            enable_exemptions=self.config.enable_exemptions,
        )
        (
            parsed,
            model_id,
            in_tok,
            out_tok,
            latency_ms,
            cache_hit,
            parse_warnings,
        ) = self._parse_with_retry(messages)
        validated, val_warnings = self._post_validate(text, parsed)
        return ReviewOutcome(
            response=validated,
            model=model_id,
            prompt_version_hash=PROMPT_VERSION_HASH,
            input_tokens=in_tok,
            output_tokens=out_tok,
            latency_ms=latency_ms,
            cache_hit=cache_hit,
            warnings=[*parse_warnings, *val_warnings],
        )
