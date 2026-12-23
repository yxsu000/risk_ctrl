"""AuditOrchestrator：明镜双轨合规审核唯一对外门面。"""

from __future__ import annotations

import time

from mingjing.adapters.content import ContentAdapter
from mingjing.aggregate.aggregator import RiskAggregator
from mingjing.config import EngineConfig, LLMSettings
from mingjing.kb.regulation_kb import RegulationKB
from mingjing.kb.retriever import BM25Retriever, Retriever, select_exemptions
from mingjing.llm.client import LLMClient
from mingjing.llm.reviewer import LLMReviewer
from mingjing.llm.rewriter import Rewriter
from mingjing.rules.engine import RuleEngine
from mingjing.schemas import (
    AuditMetrics,
    AuditRequest,
    AuditResult,
    Finding,
    RewriteSuggestion,
    RuleHit,
)


class AuditOrchestrator:
    """编排规则初筛、BM25 条款检索、LLM 语义复核、融合分级与可选改写闭环。"""

    def __init__(
        self,
        config: EngineConfig | None = None,
        llm_settings: LLMSettings | None = None,
        kb: RegulationKB | None = None,
        retriever: Retriever | None = None,
        client: LLMClient | None = None,
    ) -> None:
        self.config = config or EngineConfig()
        self.llm_settings = llm_settings or LLMSettings()
        self.adapter = ContentAdapter()
        self.kb = kb or RegulationKB(self.config.data_dir)
        self.rule_engine = RuleEngine(
            self.kb, negation_window_chars=self.config.negation_window_chars
        )
        self.retriever = retriever or BM25Retriever(self.kb)
        self.client = client or LLMClient(
            settings=self.llm_settings,
            use_cache=self.config.use_cache,
            cache_dir=self.config.cache_dir,
        )
        self.reviewer = LLMReviewer(self.client, self.kb, self.config)
        self.aggregator = RiskAggregator(self.kb, self.config)
        self.rewriter = Rewriter(self.client, self.rule_engine)

    def _estimate_cost_cny(self, input_tokens: int, output_tokens: int) -> float:
        cost = (
            (input_tokens / 1_000_000.0) * self.config.input_price_per_1m_cny
            + (output_tokens / 1_000_000.0) * self.config.output_price_per_1m_cny
        )
        return round(cost, 6)

    def audit_text(self, text: str, request_id: str | None = None) -> AuditResult:
        return self.audit(self.adapter.load_text(text, request_id=request_id))

    def rewrite_finding(self, text: str, finding: Finding) -> RewriteSuggestion:
        """按需为单条 finding 生成合规改写建议（含二次 RuleEngine 复检）。"""
        return self.rewriter.rewrite(text, finding).suggestion

    def audit(self, request: AuditRequest) -> AuditResult:
        t_start = time.monotonic()
        text = request.text
        warnings: list[str] = []

        # 1. 轨道 A：确定性规则扫描
        rule_hits: list[RuleHit] = []
        rule_latency_ms = 0.0
        if self.config.enable_rules:
            t_rule = time.monotonic()
            rule_hits = self.rule_engine.scan(text)
            rule_latency_ms = round((time.monotonic() - t_rule) * 1000.0, 2)

        # 2. 轨道 B：按配置与短路策略决定是否调用 LLM
        llm_called = False
        llm_skipped_reason: str | None = None
        llm_cache_hit = False
        model_id: str | None = None
        prompt_hash: str | None = None
        input_tokens = 0
        output_tokens = 0
        llm_latency_ms = 0.0
        degraded = False
        degraded_reason: str | None = None
        llm_response = None

        if not self.config.enable_llm:
            llm_skipped_reason = "llm_disabled"
        elif (
            self.config.enable_rules
            and self.config.short_text_limit > 0
            and len(text) < self.config.short_text_limit
            and bool(rule_hits)
            and all(h.tier == "T1" and not h.needs_llm for h in rule_hits)
        ):
            llm_skipped_reason = "t1_hard_redline_fast_path"
        else:
            clauses = (
                self.retriever.retrieve(
                    text, rule_hits=rule_hits, top_k=self.config.top_k_clauses
                )
                if self.config.enable_bm25
                else []
            )
            exemptions = (
                select_exemptions(self.kb, rule_hits=rule_hits, clauses=clauses)
                if self.config.enable_exemptions
                else []
            )
            try:
                outcome = self.reviewer.review(
                    text=text,
                    rule_hits=rule_hits,
                    clauses=clauses,
                    exemptions=exemptions,
                )
                llm_called = True
                llm_response = outcome.response
                llm_cache_hit = outcome.cache_hit
                model_id = outcome.model
                prompt_hash = outcome.prompt_version_hash
                input_tokens = outcome.input_tokens
                output_tokens = outcome.output_tokens
                llm_latency_ms = float(outcome.latency_ms)
                warnings.extend(outcome.warnings)
            except RuntimeError as exc:
                # 缺少 API Key 属启动配置错误，按 §6.6 必须显式抛出，不得静默降级
                if "LLM_API_KEY" in str(exc):
                    raise
                degraded = True
                degraded_reason = str(exc)
                warnings.append(f"LLM 调用失败，降级为纯规则模式: {exc}")
            except Exception as exc:
                degraded = True
                degraded_reason = str(exc)
                warnings.append(f"LLM 调用异常，降级为纯规则模式: {exc}")

        metrics = AuditMetrics(
            rule_hits=len(rule_hits),
            rule_latency_ms=rule_latency_ms,
            llm_called=llm_called,
            llm_skipped_reason=llm_skipped_reason,
            llm_cache_hit=llm_cache_hit,
            model=model_id,
            prompt_version_hash=prompt_hash,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_cny=self._estimate_cost_cny(input_tokens, output_tokens),
            llm_latency_ms=round(llm_latency_ms, 2),
            latency_ms=0.0,
            warnings=warnings,
        )

        # 3. 融合分级
        result = self.aggregator.aggregate(
            request_id=request.request_id,
            text=text,
            rule_hits=rule_hits,
            llm_response=llm_response,
            metrics=metrics,
            llm_called=llm_called,
            degraded=degraded,
            degraded_reason=degraded_reason,
        )

        # 4. 可选：Auto-Fix 合规改写（含二次 RuleEngine 复检）
        if self.config.enable_rewrite and self.config.enable_llm and not degraded:
            updated_findings = []
            rw_in = 0
            rw_out = 0
            rw_latency = 0.0
            for f in result.findings:
                if f.severity in ("high", "medium"):
                    try:
                        rw_out_obj = self.rewriter.rewrite(text, f)
                        rw_in += rw_out_obj.input_tokens
                        rw_out += rw_out_obj.output_tokens
                        rw_latency += float(rw_out_obj.latency_ms)
                        updated_findings.append(
                            f.model_copy(update={"suggestion": rw_out_obj.suggestion})
                        )
                    except Exception as exc:
                        warnings.append(f"改写建议生成失败（{f.finding_id}）: {exc}")
                        updated_findings.append(f)
                else:
                    updated_findings.append(f)
            input_tokens += rw_in
            output_tokens += rw_out
            llm_latency_ms += rw_latency
            result = result.model_copy(update={"findings": updated_findings})

        total_latency_ms = round((time.monotonic() - t_start) * 1000.0, 2)
        final_metrics = metrics.model_copy(
            update={
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "cost_cny": self._estimate_cost_cny(input_tokens, output_tokens),
                "llm_latency_ms": round(llm_latency_ms, 2),
                "latency_ms": total_latency_ms,
                "warnings": warnings,
            }
        )
        return result.model_copy(update={"metrics": final_metrics})
