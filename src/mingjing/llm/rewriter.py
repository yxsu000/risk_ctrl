"""Auto-Fix 合规改写器（含 §6.5 二次 RuleEngine 复检闭环）。"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from mingjing.llm.client import LLMClient
from mingjing.llm.prompts import render_rewrite_prompt
from mingjing.rules.engine import RuleEngine
from mingjing.schemas import Finding, RewriteSuggestion

_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


@dataclass
class RewriteOutcome:
    suggestion: RewriteSuggestion
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0
    cache_hit: bool = False


class Rewriter:
    """为高/中风险 finding 生成合规改写建议，并立即经 RuleEngine 复检硬红线。"""

    def __init__(self, client: LLMClient, rule_engine: RuleEngine) -> None:
        self.client = client
        self.rule_engine = rule_engine

    def rewrite(self, text: str, finding: Finding) -> RewriteOutcome:
        messages = render_rewrite_prompt(
            text=text,
            span=finding.span,
            category=finding.category,
            rationale=finding.rationale,
            clauses=finding.violated_clauses,
        )
        completion = self.client.complete(
            messages=messages,
            temperature=0.0,
            max_tokens=512,
            response_format={"type": "json_object"},
        )
        cleaned = _CODE_FENCE_RE.sub("", completion.content.strip()).strip()
        try:
            payload = json.loads(cleaned)
            rewritten = str(payload.get("rewritten", "")).strip()
            rewrite_note = str(payload.get("rewrite_note", "")).strip()
        except json.JSONDecodeError:
            rewritten = cleaned
            rewrite_note = "改写响应非标准 JSON，请人工确认"

        if not rewritten:
            return RewriteOutcome(
                suggestion=RewriteSuggestion(
                    rewritten="",
                    rewrite_note="改写结果为空，需人工撰写",
                    rule_recheck_passed=False,
                    recheck_hits=[],
                ),
                input_tokens=completion.prompt_tokens,
                output_tokens=completion.completion_tokens,
                latency_ms=completion.latency_ms,
                cache_hit=completion.cache_hit,
            )

        recheck_hits = self.rule_engine.scan(rewritten)
        t1_blocking = [
            h.term for h in recheck_hits if h.tier == "T1" and not h.in_negation_window
        ]
        passed = len(t1_blocking) == 0
        if not passed:
            rewrite_note = (
                f"{rewrite_note}（改写后仍触发硬性红线 {t1_blocking}，标记改写失败，需人工撰写）"
            ).strip()

        return RewriteOutcome(
            suggestion=RewriteSuggestion(
                rewritten=rewritten,
                rewrite_note=rewrite_note,
                rule_recheck_passed=passed,
                recheck_hits=t1_blocking,
            ),
            input_tokens=completion.prompt_tokens,
            output_tokens=completion.completion_tokens,
            latency_ms=completion.latency_ms,
            cache_hit=completion.cache_hit,
        )
