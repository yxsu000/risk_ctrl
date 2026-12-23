"""FeedbackStore、ReportExporter 与自重标评分脚本单元测试。"""

from __future__ import annotations

import json
from pathlib import Path

from mingjing.feedback.store import FeedbackStore
from mingjing.report.exporter import export_json, export_markdown
from mingjing.schemas import (
    DEFAULT_DISCLAIMER,
    AuditMetrics,
    AuditResult,
    ClauseCitation,
    ExemptedCandidate,
    FeedbackRecord,
    Finding,
    RewriteSuggestion,
    Span,
)
from scripts.score_recheck import compute_cohens_kappa, score_recheck_records


def test_feedback_store_roundtrip_and_aggregate(tmp_path: Path) -> None:
    store = FeedbackStore(tmp_path / "feedback.jsonl")
    assert store.load_all() == []

    r1 = store.append(
        FeedbackRecord(
            request_id="REQ-1",
            finding_id="F1",
            surface="第一",
            system_verdict="medium",
            system_category="C2.7",
            detected_by=["rule"],
            human_action="false_positive",
            human_note="服务理念豁免",
            ts="",
        )
    )
    r2 = store.append(
        FeedbackRecord(
            request_id="REQ-2",
            finding_id="F1",
            surface="预期年化8%",
            system_verdict="high",
            system_category="C2.5",
            detected_by=["rule", "llm"],
            human_action="confirm_violation",
            ts="",
        )
    )
    assert r1.feedback_id == "FB-0001"
    assert r2.feedback_id == "FB-0002"
    agg = store.aggregate_by_category()
    assert agg["C2.7"]["false_positive"] == 1
    assert agg["C2.5"]["confirm_violation"] == 1
    exported = store.export_jsonl()
    assert len(exported.splitlines()) == 2


def test_report_exporters_include_mandatory_disclaimer_and_details() -> None:
    result = AuditResult(
        request_id="REQ-EXP",
        doc_verdict="red",
        summary="发现 1 处高危违规（文档结论：拦截）。",
        findings=[
            Finding(
                finding_id="F1",
                span=Span(start=0, end=7, surface="本金无忧高收益"),
                category="C2.8",
                severity="high",
                detected_by=["rule", "llm"],
                agreement="both",
                violated_clauses=[
                    ClauseCitation(
                        clause_id="PRIV-REG-6-4",
                        source_no="《关于加强私募投资基金监管的若干规定》第六条第（四）项",
                        quote="不得使用本金无忧等表述",
                        url="http://example.com/clause",
                    )
                ],
                rationale="淡化投资风险",
                confidence=0.95,
                suggestion=RewriteSuggestion(
                    rewritten="投资有风险，入市须谨慎。",
                    rewrite_note="移除禁用词",
                    rule_recheck_passed=True,
                    recheck_hits=[],
                ),
            )
        ],
        exempted_candidates=[
            ExemptedCandidate(
                rule_term="保险",
                tier="T3",
                span=Span(start=0, end=2, surface="保险"),
                exemption_id="EX-FIN-TERM-1",
                exemption_basis="中基协发〔2016〕7号第二十四条",
                confidence=0.9,
                rationale="机构名称",
            )
        ],
        metrics=AuditMetrics(
            rule_hits=1,
            llm_called=True,
            model="deepseek-flash",
            prompt_version_hash="abc123",
            llm_latency_ms=1050.0,
            latency_ms=1060.0,
        ),
    )
    md = export_markdown("本金无忧高收益，服务保险机构", result, git_commit="deadbeef")
    assert DEFAULT_DISCLAIMER in md
    assert "PRIV-REG-6-4" in md
    assert "EX-FIN-TERM-1" in md
    assert "投资有风险，入市须谨慎。" in md
    assert "deadbeef" in md

    raw_json = export_json("本金无忧高收益，服务保险机构", result, git_commit="deadbeef")
    parsed = json.loads(raw_json)
    assert parsed["disclaimer"] == DEFAULT_DISCLAIMER
    assert parsed["result"]["doc_verdict"] == "red"


def test_score_recheck_records_and_kappa() -> None:
    gt_rows = [
        {
            "sample_id": "S1",
            "doc_label": "violation",
            "spans": [{"start": 0, "end": 6, "category": "C2.5"}],
        },
        {
            "sample_id": "S2",
            "doc_label": "compliant",
            "spans": [],
        },
    ]
    blind_rows = [
        {
            "sample_id": "S1",
            "recheck_doc_label": "violation",
            "recheck_spans": [{"start": 0, "end": 6, "category": "C2.5"}],
        },
        {
            "sample_id": "S2",
            "recheck_doc_label": "compliant",
            "recheck_spans": [],
        },
    ]
    assert compute_cohens_kappa([("a", "a"), ("b", "b")]) == 1.0
    summary, disputed = score_recheck_records(gt_rows, blind_rows)
    assert summary["doc_agreement"] == 1.0
    assert summary["doc_cohens_kappa"] == 1.0
    assert summary["span_iou_0_5_f1"] == 1.0
    assert disputed == []
