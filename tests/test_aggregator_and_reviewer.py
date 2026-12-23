"""融合器、LLM 审核器防幻觉校验、降级策略与二次规则复检单元测试。"""

from __future__ import annotations

import json

from mingjing.aggregate.aggregator import RiskAggregator
from mingjing.config import EngineConfig, LLMSettings
from mingjing.kb.regulation_kb import RegulationKB
from mingjing.llm.client import LLMCompletionResult
from mingjing.llm.reviewer import LLMReviewer
from mingjing.llm.rewriter import Rewriter
from mingjing.orchestrator import AuditOrchestrator
from mingjing.rules.engine import RuleEngine
from mingjing.schemas import (
    AuditMetrics,
    Finding,
    LLMExemptionDecision,
    LLMFinding,
    LLMReviewResponse,
    Span,
)


class FakeLLMClient:
    def __init__(self, responses: list[str] | None = None, raise_exc: Exception | None = None) -> None:
        self._responses = list(responses or [])
        self._raise_exc = raise_exc
        self.calls = 0

    def complete(self, messages, temperature=0.0, max_tokens=1536, response_format=None):
        self.calls += 1
        if self._raise_exc is not None:
            raise self._raise_exc
        content = self._responses.pop(0) if self._responses else "{}"
        return LLMCompletionResult(
            content=content,
            model="fake-model",
            prompt_tokens=100,
            completion_tokens=40,
            total_tokens=140,
            latency_ms=12.5,
            cache_hit=False,
        )


def test_aggregator_merges_contained_rule_hit_and_llm_span() -> None:
    kb = RegulationKB("data/regulations")
    cfg = EngineConfig(enable_exemptions=True)
    engine = RuleEngine(kb)
    agg = RiskAggregator(kb, cfg)

    text = "“产品1:保本保收益型基金8%-12%”"
    hits = engine.scan(text)
    llm_resp = LLMReviewResponse(
        findings=[
            LLMFinding(
                start=5,
                end=19,
                surface="保本保收益型基金8%-12%",
                category="C2.1",
                severity="high",
                violated_clauses=["PRIV-TEMP-15"],
                rationale="承诺保本保收益",
                confidence=0.95,
            )
        ]
    )
    res = agg.aggregate("T1", text, hits, llm_resp, AuditMetrics(llm_called=True), llm_called=True)
    assert res.doc_verdict == "red"
    assert len(res.findings) == 1
    assert res.findings[0].agreement == "both"
    assert res.findings[0].detected_by == ["rule", "llm"]
    assert res.findings[0].span.surface == "保本保收益型基金8%-12%"
    cids = {c.clause_id for c in res.findings[0].violated_clauses}
    assert {"PRIV-TEMP-15", "PRIV-REG-6-3"}.issubset(cids)


def test_aggregator_exemption_clearing_vs_e4_conflict() -> None:
    kb = RegulationKB("data/regulations")
    engine = RuleEngine(kb)
    text = "致力于做值得各方长期托付的世界级综合性资产管理公司。"
    hits = engine.scan(text)
    llm_resp = LLMReviewResponse(
        findings=[],
        exemptions=[
            LLMExemptionDecision(
                surface="世界级",
                start=13,
                end=16,
                rule_term="世界级",
                exemption_id="EX-ADLAW-9-3-2",
                confidence=0.92,
                rationale="属于企业主观目标追求",
            )
        ],
    )

    # E6：高置信合法豁免 → 放行并记录审计轨迹
    res_e6 = RiskAggregator(kb, EngineConfig(enable_exemptions=True)).aggregate(
        "T2", text, hits, llm_resp, AuditMetrics(llm_called=True), llm_called=True
    )
    assert res_e6.doc_verdict == "green"
    assert res_e6.findings == []
    assert len(res_e6.exempted_candidates) == 1
    assert res_e6.exempted_candidates[0].exemption_id == "EX-ADLAW-9-3-2"

    # 低置信度豁免 → 冲突降级转人工
    low_resp = llm_resp.model_copy(
        update={"exemptions": [llm_resp.exemptions[0].model_copy(update={"confidence": 0.4})]}
    )
    res_low = RiskAggregator(kb, EngineConfig(enable_exemptions=True)).aggregate(
        "T3", text, hits, low_resp, AuditMetrics(llm_called=True), llm_called=True
    )
    assert res_low.doc_verdict == "yellow"
    assert res_low.findings[0].agreement == "conflict"
    assert res_low.findings[0].severity == "medium"

    # E4：关闭豁免层 → 冲突降级转人工
    res_e4 = RiskAggregator(kb, EngineConfig(enable_exemptions=False)).aggregate(
        "T4", text, hits, llm_resp, AuditMetrics(llm_called=True), llm_called=True
    )
    assert res_e4.doc_verdict == "yellow"
    assert res_e4.findings[0].agreement == "conflict"
    assert res_e4.exempted_candidates == []


def test_reviewer_whitelist_and_surface_realign_and_retry_fallback() -> None:
    kb = RegulationKB("data/regulations")
    text = "本产品预期年化收益10%"

    # 1. 偏移错误 + 幻觉 clause_id 被剔除 + 合法 clause_id 保留
    payload = {
        "findings": [
            {
                "start": 0,
                "end": 2,
                "surface": "预期年化收益10%",
                "category": "C2.5",
                "severity": "high",
                "violated_clauses": ["FAKE-999", "PRIV-REG-6-4"],
                "rationale": "违规",
                "confidence": 0.9,
            },
            {
                "start": 0,
                "end": 4,
                "surface": "不存在的片段",
                "category": "C2.1",
                "severity": "high",
                "violated_clauses": ["PRIV-REG-6-4"],
                "rationale": "幻觉",
                "confidence": 0.9,
            },
        ],
        "exemptions": [],
        "needs_human": False,
        "notes": "",
    }
    reviewer = LLMReviewer(
        FakeLLMClient([json.dumps(payload, ensure_ascii=False)]),
        kb,
        EngineConfig(enforce_clause_whitelist=True),
    )
    out = reviewer.review(text, [], [], [])
    assert len(out.response.findings) == 1
    assert out.response.findings[0].start == 3
    assert out.response.findings[0].violated_clauses == ["PRIV-REG-6-4"]
    assert any("FAKE-999" in w for w in out.warnings)
    assert any("不存在的片段" in w for w in out.warnings)

    # 2. JSON 连续两次失败 → 降级 needs_human=True（不静默丢弃）
    bad_client = FakeLLMClient(["not json", "{bad json"])
    bad_reviewer = LLMReviewer(bad_client, kb, EngineConfig())
    bad_out = bad_reviewer.review(text, [], [], [])
    assert bad_client.calls == 2
    assert bad_out.response.needs_human is True


def test_orchestrator_llm_exception_degrades_to_yellow() -> None:
    kb = RegulationKB("data/regulations")
    orch = AuditOrchestrator(
        config=EngineConfig(enable_rules=True, enable_llm=True, enable_bm25=True),
        llm_settings=LLMSettings(LLM_API_KEY="dummy"),
        kb=kb,
        client=FakeLLMClient(raise_exc=RuntimeError("LLM API 超时")),  # type: ignore[arg-type]
    )
    res = orch.audit_text("普通宣传文本")
    assert res.degraded is True
    assert res.doc_verdict == "yellow"


def test_rewriter_rule_recheck_loop() -> None:
    kb = RegulationKB("data/regulations")
    engine = RuleEngine(kb)
    finding = Finding(
        finding_id="F1",
        span=Span(start=0, end=8, surface="保本保收益产品"),
        category="C2.1",
        severity="high",
        detected_by=["rule"],
        agreement="rule_only",
    )

    bad_rw = Rewriter(
        FakeLLMClient([json.dumps({"rewritten": "本基金保本稳健", "rewrite_note": "改写"}, ensure_ascii=False)]),  # type: ignore[arg-type]
        engine,
    ).rewrite("保本保收益产品", finding)
    assert bad_rw.suggestion.rule_recheck_passed is False
    assert "保本" in bad_rw.suggestion.recheck_hits

    good_rw = Rewriter(
        FakeLLMClient(
            [
                json.dumps(
                    {
                        "rewritten": "本基金采用多策略配置，历史业绩不代表未来表现，投资有风险。",
                        "rewrite_note": "移除保本承诺并补充风险提示",
                    },
                    ensure_ascii=False,
                )
            ]
        ),  # type: ignore[arg-type]
        engine,
    ).rewrite("保本保收益产品", finding)
    assert good_rw.suggestion.rule_recheck_passed is True
    assert good_rw.suggestion.recheck_hits == []


def test_summary_consistent_when_yellow_without_findings_and_no_prompt_leakage() -> None:
    from pathlib import Path

    from mingjing.llm.prompts import render_review_prompt

    kb = RegulationKB("data/regulations")
    res = RiskAggregator(kb, EngineConfig(enable_exemptions=True)).aggregate(
        "TYELLOW",
        "需要结合合同确认的边界表述",
        [],
        LLMReviewResponse(findings=[], exemptions=[], needs_human=True, notes="不确定"),
        AuditMetrics(llm_called=True),
        llm_called=True,
    )
    assert res.doc_verdict == "yellow"
    assert "转人工复核" in res.summary
    assert "建议放行" not in res.summary

    messages = render_review_prompt(
        text="示例合规文案",
        clauses=[],
        exemptions=kb.all_exemptions(),
        rule_hits=[],
        enable_exemptions=True,
    )
    joined = "\n".join(m["content"] for m in messages)
    eval_path = Path("data/eval/eval_v0.1.jsonl")
    for raw_line in eval_path.read_text(encoding="utf-8").splitlines():
        if not raw_line.strip():
            continue
        sample = json.loads(raw_line)
        sample_text = sample["text"]
        for i in range(0, max(0, len(sample_text) - 7)):
            sub = sample_text[i : i + 8]
            assert sub not in joined, f"Prompt/exemptions leaked {sub!r} from {sample['sample_id']}"


def test_summary_never_negative_when_high_finding_needs_human() -> None:
    kb = RegulationKB("data/regulations")
    text = "保本保收益产品说明"
    llm_resp = LLMReviewResponse(
        findings=[
            LLMFinding(
                start=0,
                end=5,
                surface="保本保收益",
                category="C2.1",
                severity="high",
                violated_clauses=["PRIV-REG-6-3"],
                rationale="高危且需要人工复核",
                confidence=0.45,
                needs_human=True,
            )
        ]
    )
    res = RiskAggregator(kb, EngineConfig(enable_exemptions=True)).aggregate(
        "TNEG", text, [], llm_resp, AuditMetrics(llm_called=True), llm_called=True
    )
    assert "-" not in res.summary
    assert "低危提示" not in res.summary
    assert "1 处高危违规" in res.summary


def test_exemption_rejects_incompatible_category_and_accepts_term_exemption() -> None:
    kb = RegulationKB("data/regulations")
    engine = RuleEngine(kb)
    text = "服务对象包括银行、保险公司等机构投资者。"
    hits = engine.scan(text)
    assert any(h.term == "保险" and h.category == "C2.8" for h in hits)

    # C2.7 广告法豁免不得跨类别放行 C2.8 规则命中
    wrong_resp = LLMReviewResponse(
        findings=[],
        exemptions=[
            LLMExemptionDecision(
                surface="保险",
                start=9,
                end=11,
                rule_term="保险",
                exemption_id="EX-ADLAW-9-3-3",
                confidence=0.95,
                rationale="试图跨类豁免",
            )
        ],
    )
    res_wrong = RiskAggregator(kb, EngineConfig(enable_exemptions=True)).aggregate(
        "TW1", text, hits, wrong_resp, AuditMetrics(llm_called=True), llm_called=True
    )
    assert res_wrong.doc_verdict == "yellow"
    assert res_wrong.exempted_candidates == []
    assert res_wrong.findings[0].agreement == "conflict"

    # C2.8 行业专有名词豁免应正常放行
    right_resp = LLMReviewResponse(
        findings=[],
        exemptions=[
            LLMExemptionDecision(
                surface="保险",
                start=9,
                end=11,
                rule_term="保险",
                exemption_id="EX-FIN-TERM-1",
                confidence=0.92,
                rationale="保险公司为机构类别名称，非担保承诺",
            )
        ],
    )
    res_right = RiskAggregator(kb, EngineConfig(enable_exemptions=True)).aggregate(
        "TR1", text, hits, right_resp, AuditMetrics(llm_called=True), llm_called=True
    )
    assert res_right.doc_verdict == "green"
    assert res_right.findings == []
    assert res_right.exempted_candidates[0].exemption_id == "EX-FIN-TERM-1"


def test_aggregator_deduplicates_identical_span_findings() -> None:
    kb = RegulationKB("data/regulations")
    text = "今日免费送股，下周即将涨停"
    llm_resp = LLMReviewResponse(
        findings=[
            LLMFinding(
                start=0,
                end=len(text),
                surface=text,
                category="C2.5",
                severity="high",
                violated_clauses=["ADLAW-25-1"],
                rationale="预测涨停",
                confidence=0.95,
            ),
            LLMFinding(
                start=0,
                end=len(text),
                surface=text,
                category="C2.1",
                severity="high",
                violated_clauses=["YF2019-316-3-5"],
                rationale="变相保收益",
                confidence=0.88,
            ),
        ]
    )
    res = RiskAggregator(kb, EngineConfig(enable_exemptions=True)).aggregate(
        "TDUP", text, [], llm_resp, AuditMetrics(llm_called=True), llm_called=True
    )
    assert len(res.findings) == 1
    assert res.findings[0].category == "C2.5"
    cids = {c.clause_id for c in res.findings[0].violated_clauses}
    assert {"ADLAW-25-1", "YF2019-316-3-5"}.issubset(cids)


def test_orchestrator_short_text_zero_hits_still_calls_llm_and_preserves_llm_latency() -> None:
    kb = RegulationKB("data/regulations")
    fake_payload = json.dumps(
        {
            "findings": [
                {
                    "start": 0,
                    "end": 13,
                    "surface": "今日免费送股，下周即将涨停",
                    "category": "C2.5",
                    "severity": "high",
                    "violated_clauses": ["ADLAW-25-1"],
                    "rationale": "预测涨幅",
                    "confidence": 0.92,
                }
            ],
            "exemptions": [],
            "needs_human": False,
            "notes": "",
        },
        ensure_ascii=False,
    )
    fake_client = FakeLLMClient([fake_payload])
    orch = AuditOrchestrator(
        config=EngineConfig(
            enable_rules=True,
            enable_llm=True,
            enable_bm25=True,
            short_text_limit=50,
        ),
        llm_settings=LLMSettings(LLM_API_KEY="dummy"),
        kb=kb,
        client=fake_client,  # type: ignore[arg-type]
    )
    res = orch.audit_text("今日免费送股，下周即将涨停")
    assert fake_client.calls == 1
    assert res.metrics.llm_called is True
    assert res.metrics.llm_latency_ms == 12.5
    assert res.doc_verdict == "red"
