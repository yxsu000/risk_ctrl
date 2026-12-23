"""明镜 / Mingjing 评测指标计算（支持 v0.1 / v0.2 双口径、Bootstrap CI 与阈值扫描）。"""

from __future__ import annotations

import math
import random
from collections import Counter
from typing import Any, Callable


def major_class(category: str) -> str:
    """将子类映射至主大类（如 C2.5 -> C2, C1 -> C1, C5.1 -> C5）。"""
    return category.strip().split(".")[0]


def span_iou(a_start: int, a_end: int, b_start: int, b_end: int) -> float:
    inter = max(0, min(a_end, b_end) - max(a_start, b_start))
    if inter == 0:
        return 0.0
    len_a = max(0, a_end - a_start)
    len_b = max(0, b_end - b_start)
    union = len_a + len_b - inter
    if union <= 0:
        return 0.0
    return inter / union


def match_spans_greedy(
    gt_spans: list[dict[str, Any]],
    pred_findings: list[dict[str, Any]],
    iou_threshold: float,
    category_matcher: Callable[[str, str], bool],
) -> tuple[list[tuple[int, int, float]], list[int], list[int]]:
    """按 IoU 降序执行 1-to-1 贪心匹配，返回 (matched_pairs, unmatched_gt, unmatched_pred)。"""
    candidates: list[tuple[float, int, int]] = []
    for g_idx, gt in enumerate(gt_spans):
        for p_idx, pred in enumerate(pred_findings):
            ps = pred["span"]
            iou = span_iou(gt["start"], gt["end"], ps["start"], ps["end"])
            if iou < iou_threshold:
                continue
            if not category_matcher(gt["category"], pred["category"]):
                continue
            candidates.append((iou, g_idx, p_idx))

    candidates.sort(key=lambda item: (-item[0], item[1], item[2]))
    used_gt: set[int] = set()
    used_pred: set[int] = set()
    matched: list[tuple[int, int, float]] = []

    for iou, g_idx, p_idx in candidates:
        if g_idx in used_gt or p_idx in used_pred:
            continue
        used_gt.add(g_idx)
        used_pred.add(p_idx)
        matched.append((g_idx, p_idx, iou))

    unmatched_gt = [i for i in range(len(gt_spans)) if i not in used_gt]
    unmatched_pred = [i for i in range(len(pred_findings)) if i not in used_pred]
    return matched, unmatched_gt, unmatched_pred


def _safe_div(num: float, den: float) -> float:
    return round(num / den, 4) if den > 0 else 0.0


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = math.ceil((pct / 100.0) * len(ordered)) - 1
    idx = max(0, min(len(ordered) - 1, idx))
    return round(ordered[idx], 2)


def _compute_granularity_metrics(
    records: list[dict[str, Any]],
    iou_threshold: float,
    category_matcher: Callable[[str, str], bool],
    valid_clause_ids: set[str] | None = None,
    exclude_gt_categories: set[str] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    tp = 0
    fp = 0
    fn = 0
    fn_sev = Counter()
    gt_sev = Counter()
    tp_sev = Counter()
    gt_cat = Counter()
    tp_cat = Counter()
    cite_hit = 0
    cite_total = 0
    per_sample_matches: list[dict[str, Any]] = []

    for rec in records:
        gt_spans = rec["ground_truth"]["spans"]
        if exclude_gt_categories:
            gt_spans = [s for s in gt_spans if s["category"] not in exclude_gt_categories]
        pred_findings = rec["prediction"]["findings"]
        matched, unmatched_gt, unmatched_pred = match_spans_greedy(
            gt_spans,
            pred_findings,
            iou_threshold=iou_threshold,
            category_matcher=category_matcher,
        )
        tp += len(matched)
        fp += len(unmatched_pred)
        fn += len(unmatched_gt)

        for gt in gt_spans:
            gt_sev[gt["severity"]] += 1
            gt_cat[gt["category"]] += 1
        for g_idx in unmatched_gt:
            fn_sev[gt_spans[g_idx]["severity"]] += 1
        for g_idx, p_idx, _ in matched:
            gt = gt_spans[g_idx]
            pred = pred_findings[p_idx]
            tp_sev[gt["severity"]] += 1
            tp_cat[gt["category"]] += 1
            cite_total += 1
            pred_cids = {c["clause_id"] for c in pred.get("violated_clauses", [])}
            gt_cids = set(gt.get("violated_clauses", []))
            if valid_clause_ids is not None:
                valid_hits = pred_cids & gt_cids & valid_clause_ids
            else:
                valid_hits = pred_cids & gt_cids
            if valid_hits:
                cite_hit += 1

        per_sample_matches.append(
            {
                "sample_id": rec["sample_id"],
                "matched": matched,
                "unmatched_gt": unmatched_gt,
                "unmatched_pred": unmatched_pred,
            }
        )

    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    f1 = _safe_div(2 * precision * recall, precision + recall)
    high_recall = _safe_div(tp_sev["high"], gt_sev["high"])
    fn_high = fn_sev["high"]
    fn_medium = fn_sev["medium"]
    fn_low = fn_sev["low"]
    cost = 10 * fn_high + 3 * fn_medium + 1 * fn_low + 1 * fp
    alpha_sensitivity = {
        str(alpha): alpha * fn_high + 3 * fn_medium + 1 * fn_low + 1 * fp
        for alpha in (5, 10, 15, 20)
    }

    per_category = {
        cat: {
            "gt": gt_cat[cat],
            "tp": tp_cat[cat],
            "recall": _safe_div(tp_cat[cat], gt_cat[cat]),
        }
        for cat in sorted(gt_cat)
    }

    summary = {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "fn_high": fn_high,
        "fn_medium": fn_medium,
        "fn_low": fn_low,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "high_severity_total": gt_sev["high"],
        "high_severity_tp": tp_sev["high"],
        "high_severity_recall": high_recall,
        "cost": cost,
        "alpha_sensitivity": alpha_sensitivity,
        "evidence_citation_accuracy": _safe_div(cite_hit, cite_total),
        "evidence_citation_hit": cite_hit,
        "evidence_citation_total": cite_total,
        "per_category_recall": per_category,
    }
    return summary, per_sample_matches


def compute_bootstrap_ci_95(
    records: list[dict[str, Any]],
    iou_threshold: float = 0.5,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> dict[str, list[float]]:
    """按样本有放回重采样计算核心指标的 95% Bootstrap 置信区间。"""
    n = len(records)
    if n == 0 or n_bootstrap <= 0:
        return {}

    per_sample: list[dict[str, int]] = []
    for rec in records:
        gt_spans = rec["ground_truth"]["spans"]
        pred_findings = rec["prediction"]["findings"]
        matched, unmatched_gt, unmatched_pred = match_spans_greedy(
            gt_spans,
            pred_findings,
            iou_threshold=iou_threshold,
            category_matcher=lambda g, p: major_class(g) == major_class(p),
        )
        gt_high = sum(1 for s in gt_spans if s["severity"] == "high")
        tp_high = sum(1 for g_idx, _, _ in matched if gt_spans[g_idx]["severity"] == "high")
        fn_high = sum(1 for g_idx in unmatched_gt if gt_spans[g_idx]["severity"] == "high")
        fn_med = sum(1 for g_idx in unmatched_gt if gt_spans[g_idx]["severity"] == "medium")
        fn_low = sum(1 for g_idx in unmatched_gt if gt_spans[g_idx]["severity"] == "low")
        gt_is_viol = rec["ground_truth"]["doc_label"] == "violation"
        pred_is_viol = rec["prediction"]["doc_verdict"] != "green"
        per_sample.append(
            {
                "tp": len(matched),
                "fp": len(unmatched_pred),
                "fn": len(unmatched_gt),
                "gt_high": gt_high,
                "tp_high": tp_high,
                "fn_high": fn_high,
                "fn_med": fn_med,
                "fn_low": fn_low,
                "doc_ok": int(pred_is_viol == gt_is_viol),
                "is_comp": int(not gt_is_viol),
                "comp_fp": int((not gt_is_viol) and pred_is_viol),
            }
        )

    rng = random.Random(seed)
    hsr_vals: list[float] = []
    cost_vals: list[float] = []
    f1_vals: list[float] = []
    doc_acc_vals: list[float] = []
    fpr_vals: list[float] = []

    for _ in range(n_bootstrap):
        tp = fp = fn = gt_high = tp_high = fn_high = fn_med = fn_low = 0
        doc_ok = is_comp = comp_fp = 0
        for _ in range(n):
            item = per_sample[rng.randrange(n)]
            tp += item["tp"]
            fp += item["fp"]
            fn += item["fn"]
            gt_high += item["gt_high"]
            tp_high += item["tp_high"]
            fn_high += item["fn_high"]
            fn_med += item["fn_med"]
            fn_low += item["fn_low"]
            doc_ok += item["doc_ok"]
            is_comp += item["is_comp"]
            comp_fp += item["comp_fp"]
        hsr_vals.append(tp_high / gt_high if gt_high > 0 else 0.0)
        cost_vals.append(float(10 * fn_high + 3 * fn_med + 1 * fn_low + 1 * fp))
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec_v = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1_vals.append((2 * prec * rec_v / (prec + rec_v)) if (prec + rec_v) > 0 else 0.0)
        doc_acc_vals.append(doc_ok / n)
        fpr_vals.append(comp_fp / is_comp if is_comp > 0 else 0.0)

    def _ci(vals: list[float], ndigits: int = 4) -> list[float]:
        s = sorted(vals)
        lo_idx = max(0, min(len(s) - 1, int(0.025 * len(s))))
        hi_idx = max(0, min(len(s) - 1, int(0.975 * len(s))))
        return [round(s[lo_idx], ndigits), round(s[hi_idx], ndigits)]

    return {
        "high_severity_recall": _ci(hsr_vals, 4),
        "cost": _ci(cost_vals, 1),
        "f1": _ci(f1_vals, 4),
        "doc_accuracy": _ci(doc_acc_vals, 4),
        "doc_fpr_all_compliant": _ci(fpr_vals, 4),
    }


def compute_experiment_metrics(
    records: list[dict[str, Any]],
    valid_clause_ids: set[str] | None = None,
    iou_threshold: float = 0.5,
    n_bootstrap: int = 2000,
    bootstrap_seed: int = 42,
) -> dict[str, Any]:
    """计算单个实验组的完整评测指标字典。"""
    primary, _ = _compute_granularity_metrics(
        records,
        iou_threshold=iou_threshold,
        category_matcher=lambda g, p: major_class(g) == major_class(p),
        valid_clause_ids=valid_clause_ids,
    )
    text_only_no_c1, _ = _compute_granularity_metrics(
        records,
        iou_threshold=iou_threshold,
        category_matcher=lambda g, p: major_class(g) == major_class(p),
        valid_clause_ids=valid_clause_ids,
        exclude_gt_categories={"C1"},
    )
    position_only, _ = _compute_granularity_metrics(
        records,
        iou_threshold=iou_threshold,
        category_matcher=lambda _g, _p: True,
        valid_clause_ids=valid_clause_ids,
    )
    strict_sub, _ = _compute_granularity_metrics(
        records,
        iou_threshold=iou_threshold,
        category_matcher=lambda g, p: g == p,
        valid_clause_ids=valid_clause_ids,
    )

    doc_correct = 0
    comp_total = 0
    comp_fp = 0
    adv_comp_total = 0
    adv_comp_fp = 0
    viol_total = 0
    viol_fn = 0
    adv_viol_total = 0
    adv_viol_fn = 0
    tier_stats: dict[str, dict[str, int]] = {}
    agreement_counts = Counter()
    detected_by_counts = Counter()
    all_citations_total = 0
    out_of_kb_citations = 0
    degraded_count = 0
    exempted_candidates_total = 0
    verdict_counts = Counter()
    viol_verdict_counts = Counter()
    comp_verdict_counts = Counter()
    llm_raw_comp_fp = 0
    conflict_only_comp_fp = 0
    rule_hit_samples = 0

    latencies: list[float] = []
    api_latencies: list[float] = []
    rule_latencies: list[float] = []
    llm_called_n = 0
    llm_cache_hits = 0
    total_in_tok = 0
    total_out_tok = 0
    total_cost_cny = 0.0
    models_seen: list[str] = []
    prompt_hashes: list[str] = []

    for rec in records:
        gt = rec["ground_truth"]
        pred = rec["prediction"]
        verdict = pred["doc_verdict"]
        verdict_counts[verdict] += 1
        pred_is_viol = verdict != "green"
        gt_is_viol = gt["doc_label"] == "violation"
        is_correct = pred_is_viol == gt_is_viol
        if is_correct:
            doc_correct += 1

        tier = gt["text_source"]["traceability_tier"]
        t_bucket = tier_stats.setdefault(tier, {"total": 0, "correct": 0})
        t_bucket["total"] += 1
        if is_correct:
            t_bucket["correct"] += 1

        findings = pred.get("findings", [])
        if gt_is_viol:
            viol_total += 1
            viol_verdict_counts[verdict] += 1
            if not pred_is_viol:
                viol_fn += 1
            if gt.get("is_adversarial"):
                adv_viol_total += 1
                if not pred_is_viol:
                    adv_viol_fn += 1
        else:
            comp_total += 1
            comp_verdict_counts[verdict] += 1
            if pred_is_viol:
                comp_fp += 1
                if findings and all(f.get("agreement") == "conflict" for f in findings):
                    conflict_only_comp_fp += 1
                elif any("llm" in f.get("detected_by", []) for f in findings):
                    llm_raw_comp_fp += 1
            if gt.get("is_adversarial"):
                adv_comp_total += 1
                if pred_is_viol:
                    adv_comp_fp += 1

        if pred.get("degraded"):
            degraded_count += 1
        exempted_candidates_total += len(pred.get("exempted_candidates", []))

        for f in findings:
            agreement_counts[f["agreement"]] += 1
            detected_by_counts["+".join(f["detected_by"])] += 1
            for cit in f.get("violated_clauses", []):
                all_citations_total += 1
                if valid_clause_ids is not None and cit["clause_id"] not in valid_clause_ids:
                    out_of_kb_citations += 1

        m = pred.get("metrics", {})
        if int(m.get("rule_hits", 0)) > 0:
            rule_hit_samples += 1
        latencies.append(float(m.get("latency_ms", 0.0)))
        rule_latencies.append(float(m.get("rule_latency_ms", 0.0)))
        if m.get("llm_called"):
            llm_called_n += 1
            api_latencies.append(float(m.get("llm_latency_ms", 0.0)))
            if m.get("llm_cache_hit"):
                llm_cache_hits += 1
        total_in_tok += int(m.get("input_tokens", 0))
        total_out_tok += int(m.get("output_tokens", 0))
        total_cost_cny += float(m.get("cost_cny", 0.0))
        if m.get("model") and m["model"] not in models_seen:
            models_seen.append(m["model"])
        if m.get("prompt_version_hash") and m["prompt_version_hash"] not in prompt_hashes:
            prompt_hashes.append(m["prompt_version_hash"])

    n_samples = len(records)
    out_of_kb_rate = _safe_div(out_of_kb_citations, all_citations_total)
    bootstrap_ci = compute_bootstrap_ci_95(
        records,
        iou_threshold=iou_threshold,
        n_bootstrap=n_bootstrap,
        seed=bootstrap_seed,
    )

    return {
        "n_samples": n_samples,
        "primary_major_class": primary,
        "text_only_excluding_c1": text_only_no_c1,
        "position_only": position_only,
        "strict_subcategory": strict_sub,
        "bootstrap_ci_95": {
            "n_bootstrap": n_bootstrap,
            "seed": bootstrap_seed,
            "intervals": bootstrap_ci,
        },
        "document_level": {
            "doc_accuracy": _safe_div(doc_correct, n_samples),
            "doc_verdict_counts": dict(verdict_counts),
            "violation_verdict_counts": dict(viol_verdict_counts),
            "compliant_verdict_counts": dict(comp_verdict_counts),
            "doc_fpr_all_compliant": _safe_div(comp_fp, comp_total),
            "compliant_fp": comp_fp,
            "compliant_total": comp_total,
            "doc_fpr_adversarial_compliant": _safe_div(adv_comp_fp, adv_comp_total),
            "adversarial_compliant_fp": adv_comp_fp,
            "adversarial_compliant_total": adv_comp_total,
            "doc_fnr_violation": _safe_div(viol_fn, viol_total),
            "violation_fn": viol_fn,
            "violation_total": viol_total,
            "adversarial_violation_fn": adv_viol_fn,
            "adversarial_violation_total": adv_viol_total,
            "by_traceability_tier": {
                k: {
                    **v,
                    "accuracy": _safe_div(v["correct"], v["total"]),
                }
                for k, v in sorted(tier_stats.items())
            },
        },
        "source_attribution": {
            "agreement_counts": dict(agreement_counts),
            "detected_by_counts": dict(detected_by_counts),
            "exempted_candidates_total": exempted_candidates_total,
            "all_citations_total": all_citations_total,
            "out_of_kb_citations": out_of_kb_citations,
            "out_of_kb_citation_rate": out_of_kb_rate,
            "hallucinated_citations": out_of_kb_citations,
            "citation_hallucination_rate": out_of_kb_rate,
            "llm_raw_compliant_fp": llm_raw_comp_fp,
            "conflict_only_compliant_fp": conflict_only_comp_fp,
        },
        "performance": {
            "latency_p50_ms": _percentile(latencies, 50),
            "latency_p95_ms": _percentile(latencies, 95),
            "api_latency_p50_ms": _percentile(api_latencies, 50),
            "api_latency_p95_ms": _percentile(api_latencies, 95),
            "rule_latency_avg_ms": round(sum(rule_latencies) / n_samples, 3)
            if n_samples
            else 0.0,
            "rule_hit_sample_rate": _safe_div(rule_hit_samples, n_samples),
            "llm_called_count": llm_called_n,
            "llm_skip_rate": _safe_div(n_samples - llm_called_n, n_samples),
            "llm_cache_hit_count": llm_cache_hits,
            "llm_cache_hit_rate": _safe_div(llm_cache_hits, llm_called_n),
            "degraded_count": degraded_count,
            "input_tokens_total": total_in_tok,
            "output_tokens_total": total_out_tok,
            "input_tokens_avg": round(total_in_tok / n_samples, 1) if n_samples else 0.0,
            "output_tokens_avg": round(total_out_tok / n_samples, 1) if n_samples else 0.0,
            "cost_cny_total": round(total_cost_cny, 6),
            "cost_cny_avg": round(total_cost_cny / n_samples, 6) if n_samples else 0.0,
            "models_seen": models_seen,
            "prompt_version_hashes": prompt_hashes,
        },
    }


def compute_preregistration_checks(
    e0_metrics: dict[str, Any],
    e6_metrics: dict[str, Any],
) -> dict[str, Any]:
    """核验相对基线 E0 的三项预设通过阈值。"""
    e0_cost = e0_metrics["primary_major_class"]["cost"]
    e6_cost = e6_metrics["primary_major_class"]["cost"]
    cost_reduction_pct = (
        round((e0_cost - e6_cost) / e0_cost, 4) if e0_cost > 0 else 0.0
    )
    cost_pass = cost_reduction_pct >= 0.25

    e0_fpr = e0_metrics["document_level"]["doc_fpr_all_compliant"]
    e6_fpr = e6_metrics["document_level"]["doc_fpr_all_compliant"]
    fpr_drop_pp = round((e0_fpr - e6_fpr) * 100.0, 2)
    fpr_pass = fpr_drop_pp >= 20.0

    e0_hsr = e0_metrics["primary_major_class"]["high_severity_recall"]
    e6_hsr = e6_metrics["primary_major_class"]["high_severity_recall"]
    hsr_pass = (e6_hsr >= e0_hsr) or (e6_hsr >= 0.90)

    return {
        "baseline": "E0",
        "candidate": "E6",
        "cost": {
            "e0": e0_cost,
            "e6": e6_cost,
            "reduction_pct": cost_reduction_pct,
            "target": ">= 0.25",
            "passed": cost_pass,
        },
        "fpr_all_compliant": {
            "e0": e0_fpr,
            "e6": e6_fpr,
            "drop_pp": fpr_drop_pp,
            "target": ">= 20.0 pp",
            "passed": fpr_pass,
        },
        "high_severity_recall": {
            "e0": e0_hsr,
            "e6": e6_hsr,
            "target": ">= E0 or >= 0.90",
            "passed": hsr_pass,
        },
        "all_passed": bool(cost_pass and fpr_pass and hsr_pass),
    }


def compute_preregistration_checks_v02(
    e0_metrics: dict[str, Any],
    e3_metrics: dict[str, Any],
    e6_metrics: dict[str, Any],
) -> dict[str, Any]:
    """核验 PREREGISTRATION_v0.2：E6 vs E0 门槛 + E6 vs E3 正面净增益对照。"""
    vs_e0 = compute_preregistration_checks(e0_metrics, e6_metrics)
    e3_p = e3_metrics["primary_major_class"]
    e6_p = e6_metrics["primary_major_class"]
    e3_d = e3_metrics["document_level"]
    e6_d = e6_metrics["document_level"]
    e3_perf = e3_metrics["performance"]
    e6_perf = e6_metrics["performance"]

    cost_diff = e6_p["cost"] - e3_p["cost"]
    hsr_diff = round(e6_p["high_severity_recall"] - e3_p["high_severity_recall"], 4)
    fpr_diff_pp = round(
        (e6_d["doc_fpr_all_compliant"] - e3_d["doc_fpr_all_compliant"]) * 100.0, 2
    )
    e6_beats_e3_cost = e6_p["cost"] < e3_p["cost"]
    e6_beats_or_ties_e3_hsr = e6_p["high_severity_recall"] >= e3_p["high_severity_recall"]

    return {
        "e6_vs_e0": vs_e0,
        "e6_vs_e3": {
            "hsr_e3": e3_p["high_severity_recall"],
            "hsr_e6": e6_p["high_severity_recall"],
            "hsr_diff": hsr_diff,
            "cost_e3": e3_p["cost"],
            "cost_e6": e6_p["cost"],
            "cost_diff": cost_diff,
            "fpr_all_e3": e3_d["doc_fpr_all_compliant"],
            "fpr_all_e6": e6_d["doc_fpr_all_compliant"],
            "fpr_diff_pp": fpr_diff_pp,
            "cite_acc_e3": e3_p["evidence_citation_accuracy"],
            "cite_acc_e6": e6_p["evidence_citation_accuracy"],
            "cost_cny_avg_e3": e3_perf["cost_cny_avg"],
            "cost_cny_avg_e6": e6_perf["cost_cny_avg"],
            "e6_strictly_better_cost": e6_beats_e3_cost,
            "e6_better_or_equal_hsr": e6_beats_or_ties_e3_hsr,
        },
        "all_passed": vs_e0["all_passed"],
    }


def run_confidence_threshold_sweep(
    records: list[dict[str, Any]],
    valid_clause_ids: set[str] | None = None,
) -> dict[str, Any]:
    """基于已保存预测结果离线扫描置信度阈值（零额外 API 费用）。"""
    llm_thresholds = (0.50, 0.60, 0.70, 0.80)
    ex_thresholds = (0.60, 0.70, 0.75, 0.85, 0.90)

    llm_sweep: list[dict[str, Any]] = []
    for thr in llm_thresholds:
        yellow_count = 0
        flagged_comp = 0
        total_comp = 0
        for rec in records:
            gt_is_viol = rec["ground_truth"]["doc_label"] == "violation"
            pred = rec["prediction"]
            findings = pred.get("findings", [])
            has_high = any(
                f["severity"] == "high" and f.get("agreement") != "conflict"
                for f in findings
            )
            needs_review = any(
                f["severity"] == "medium"
                or f.get("agreement") == "conflict"
                or f.get("confidence", 1.0) < thr
                for f in findings
            )
            verdict = "red" if has_high else ("yellow" if needs_review else "green")
            if verdict == "yellow":
                yellow_count += 1
            if not gt_is_viol:
                total_comp += 1
                if verdict != "green":
                    flagged_comp += 1
        llm_sweep.append(
            {
                "llm_confidence_threshold": thr,
                "yellow_count": yellow_count,
                "doc_fpr_all_compliant": _safe_div(flagged_comp, total_comp),
            }
        )

    ex_sweep: list[dict[str, Any]] = []
    for thr in ex_thresholds:
        recalled_conflicts = 0
        extra_comp_fp = 0
        total_comp = 0
        for rec in records:
            gt_is_viol = rec["ground_truth"]["doc_label"] == "violation"
            pred = rec["prediction"]
            base_findings = pred.get("findings", [])
            low_ex = [
                e
                for e in pred.get("exempted_candidates", [])
                if float(e.get("confidence", 0.0)) < thr
            ]
            recalled_conflicts += len(low_ex)
            if not gt_is_viol:
                total_comp += 1
                if base_findings or low_ex:
                    extra_comp_fp += 1
        ex_sweep.append(
            {
                "exemption_confidence_threshold": thr,
                "exemptions_downgraded_to_conflict": recalled_conflicts,
                "doc_fpr_all_compliant": _safe_div(extra_comp_fp, total_comp),
            }
        )

    return {
        "llm_confidence_sweep": llm_sweep,
        "exemption_confidence_sweep": ex_sweep,
        "note": "基于 E6 冻结预测结果离线模拟阈值变动（零 API 成本）",
    }
