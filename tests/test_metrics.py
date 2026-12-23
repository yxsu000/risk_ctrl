"""评测指标计算模块单元测试。"""

from eval.metrics import (
    compute_experiment_metrics,
    compute_preregistration_checks,
    compute_preregistration_checks_v02,
    match_spans_greedy,
    run_confidence_threshold_sweep,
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


def test_v02_metrics_c1_slice_bootstrap_latency_conflict_split_and_sweep() -> None:
    records = [
        {
            "sample_id": "V1",
            "ground_truth": {
                "doc_label": "violation",
                "is_adversarial": False,
                "text_source": {"traceability_tier": "tier2_official_bulletin"},
                "spans": [
                    {
                        "start": 0,
                        "end": 10,
                        "category": "C1",
                        "severity": "high",
                        "violated_clauses": ["YF2019-316-3-4"],
                    },
                    {
                        "start": 11,
                        "end": 19,
                        "category": "C2.8",
                        "severity": "high",
                        "violated_clauses": ["AMAC-RAISE-24"],
                    },
                ],
            },
            "prediction": {
                "doc_verdict": "red",
                "degraded": False,
                "exempted_candidates": [],
                "findings": [
                    {
                        "span": {"start": 11, "end": 19, "surface": "安全稳健回报丰厚"},
                        "category": "C2.8",
                        "severity": "high",
                        "confidence": 0.9,
                        "agreement": "both",
                        "detected_by": ["rule", "llm"],
                        "violated_clauses": [{"clause_id": "AMAC-RAISE-24"}],
                    }
                ],
                "metrics": {
                    "rule_hits": 1,
                    "latency_ms": 0.2,
                    "llm_latency_ms": 1100.0,
                    "rule_latency_ms": 0.02,
                    "llm_called": True,
                    "llm_cache_hit": True,
                    "input_tokens": 2000,
                    "output_tokens": 200,
                    "cost_cny": 0.0056,
                    "model": "test-model",
                    "prompt_version_hash": "hash1",
                },
            },
        },
        {
            "sample_id": "C1_CONF",
            "ground_truth": {
                "doc_label": "compliant",
                "is_adversarial": True,
                "text_source": {"traceability_tier": "tier3_public_or_guide"},
                "spans": [],
            },
            "prediction": {
                "doc_verdict": "yellow",
                "degraded": False,
                "exempted_candidates": [],
                "findings": [
                    {
                        "span": {"start": 0, "end": 2, "surface": "第一"},
                        "category": "C2.7",
                        "severity": "medium",
                        "confidence": 0.5,
                        "agreement": "conflict",
                        "detected_by": ["rule"],
                        "violated_clauses": [{"clause_id": "ADLAW-9-3"}],
                    }
                ],
                "metrics": {
                    "rule_hits": 1,
                    "latency_ms": 0.1,
                    "llm_latency_ms": 900.0,
                    "rule_latency_ms": 0.01,
                    "llm_called": True,
                    "llm_cache_hit": True,
                    "input_tokens": 1800,
                    "output_tokens": 100,
                    "cost_cny": 0.0044,
                    "model": "test-model",
                    "prompt_version_hash": "hash1",
                },
            },
        },
    ]
    m = compute_experiment_metrics(
        records, valid_clause_ids={"AMAC-RAISE-24", "ADLAW-9-3"}, n_bootstrap=200, bootstrap_seed=42
    )
    assert m["primary_major_class"]["high_severity_recall"] == 0.5
    assert m["text_only_excluding_c1"]["high_severity_recall"] == 1.0
    assert m["source_attribution"]["conflict_only_compliant_fp"] == 1
    assert m["source_attribution"]["llm_raw_compliant_fp"] == 0
    assert m["performance"]["api_latency_p50_ms"] == 900.0
    assert m["performance"]["api_latency_p95_ms"] == 1100.0
    assert "high_severity_recall" in m["bootstrap_ci_95"]["intervals"]

    fake_e0 = {
        "primary_major_class": {"cost": 200, "high_severity_recall": 0.1, "evidence_citation_accuracy": 1.0},
        "document_level": {"doc_fpr_all_compliant": 0.4},
        "performance": {"cost_cny_avg": 0.0},
    }
    fake_e3 = {
        "primary_major_class": {"cost": 80, "high_severity_recall": 0.8, "evidence_citation_accuracy": 0.95},
        "document_level": {"doc_fpr_all_compliant": 0.05},
        "performance": {"cost_cny_avg": 0.007},
    }
    fake_e6 = {
        "primary_major_class": {"cost": 70, "high_severity_recall": 0.85, "evidence_citation_accuracy": 0.96},
        "document_level": {"doc_fpr_all_compliant": 0.0},
        "performance": {"cost_cny_avg": 0.008},
    }
    v02 = compute_preregistration_checks_v02(fake_e0, fake_e3, fake_e6)
    assert v02["all_passed"] is True
    assert v02["e6_vs_e3"]["e6_strictly_better_cost"] is True
    assert v02["e6_vs_e3"]["hsr_diff"] == 0.05

    sweep = run_confidence_threshold_sweep(records)
    assert len(sweep["llm_confidence_sweep"]) == 4
    assert len(sweep["exemption_confidence_sweep"]) == 5
