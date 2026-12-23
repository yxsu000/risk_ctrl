"""评测指标计算模块单元测试。"""

from eval.metrics import (
    compute_experiment_metrics,
    compute_preregistration_checks,
    match_spans_greedy,
    span_iou,
)


def test_span_iou_and_greedy_matching() -> None:
    assert span_iou(0, 10, 5, 15) == 5 / 15
    assert span_iou(0, 5, 5, 10) == 0.0

    gt = [{"start": 0, "end": 10, "category": "C2.5", "severity": "high"}]
    preds = [
        {"span": {"start": 0, "end": 10}, "category": "C2.1"},
        {"span": {"start": 1, "end": 9}, "category": "C2.5"},
    ]
    matched_major, un_gt, un_pred = match_spans_greedy(
        gt, preds, iou_threshold=0.5, category_matcher=lambda g, p: g.split(".")[0] == p.split(".")[0]
    )
    assert len(matched_major) == 1
    assert matched_major[0][1] == 0
    assert un_gt == []
    assert un_pred == [1]

    matched_strict, _, _ = match_spans_greedy(
        gt, preds, iou_threshold=0.5, category_matcher=lambda g, p: g == p
    )
    assert matched_strict[0][1] == 1


def test_metrics_cost_citation_and_preregistration_checks() -> None:
    records = [
        {
            "sample_id": "S1",
            "ground_truth": {
                "doc_label": "violation",
                "is_adversarial": False,
                "text_source": {"traceability_tier": "tier1_doc_no"},
                "spans": [
                    {
                        "start": 0,
                        "end": 10,
                        "category": "C2.5",
                        "severity": "high",
                        "violated_clauses": ["PRIV-REG-6-4"],
                    }
                ],
            },
            "prediction": {
                "doc_verdict": "red",
                "degraded": False,
                "exempted_candidates": [],
                "findings": [
                    {
                        "span": {"start": 0, "end": 10, "surface": "x" * 10},
                        "category": "C2.1",
                        "agreement": "both",
                        "detected_by": ["rule", "llm"],
                        "violated_clauses": [{"clause_id": "PRIV-REG-6-4"}],
                    }
                ],
                "metrics": {
                    "latency_ms": 100.0,
                    "rule_latency_ms": 0.5,
                    "llm_called": True,
                    "llm_cache_hit": True,
                    "input_tokens": 500,
                    "output_tokens": 80,
                    "cost_cny": 0.00164,
                    "model": "test-model",
                    "prompt_version_hash": "abc123",
                },
            },
        },
        {
            "sample_id": "S2",
            "ground_truth": {
                "doc_label": "compliant",
                "is_adversarial": True,
                "text_source": {"traceability_tier": "tier3_public_or_guide"},
                "spans": [],
            },
            "prediction": {
                "doc_verdict": "green",
                "degraded": False,
                "exempted_candidates": [{"exemption_id": "EX-ADLAW-9-3-2"}],
                "findings": [],
                "metrics": {
                    "latency_ms": 80.0,
                    "rule_latency_ms": 0.3,
                    "llm_called": True,
                    "llm_cache_hit": True,
                    "input_tokens": 400,
                    "output_tokens": 60,
                    "cost_cny": 0.00128,
                    "model": "test-model",
                    "prompt_version_hash": "abc123",
                },
            },
        },
    ]
    m = compute_experiment_metrics(records, valid_clause_ids={"PRIV-REG-6-4"})
    assert m["primary_major_class"]["high_severity_recall"] == 1.0
    assert m["primary_major_class"]["cost"] == 0
    assert m["primary_major_class"]["evidence_citation_accuracy"] == 1.0
    assert m["strict_subcategory"]["recall"] == 0.0
    assert m["position_only"]["recall"] == 1.0
    assert m["document_level"]["doc_fpr_all_compliant"] == 0.0
    assert m["document_level"]["doc_fpr_adversarial_compliant"] == 0.0

    fake_e0 = {
        "primary_major_class": {"cost": 100, "high_severity_recall": 0.5},
        "document_level": {"doc_fpr_all_compliant": 0.5},
    }
    fake_e6 = {
        "primary_major_class": {"cost": 60, "high_severity_recall": 0.85},
        "document_level": {"doc_fpr_all_compliant": 0.1},
    }
    checks = compute_preregistration_checks(fake_e0, fake_e6)
    assert checks["cost"]["reduction_pct"] == 0.4
    assert checks["fpr_all_compliant"]["drop_pp"] == 40.0
    assert checks["all_passed"] is True
