#!/usr/bin/env python3
"""评分 12 月 27 日盲标自重标结果：计算文档级一致率、Cohen's Kappa 与 Span IoU 一致率。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.metrics import major_class, match_spans_greedy


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def compute_cohens_kappa(pairs: list[tuple[str, str]]) -> float:
    n = len(pairs)
    if n == 0:
        return 0.0
    agree = sum(1 for a, b in pairs if a == b)
    p_o = agree / n
    labels = {a for a, _ in pairs} | {b for _, b in pairs}
    p_e = sum(
        (sum(1 for a, _ in pairs if a == lbl) / n)
        * (sum(1 for _, b in pairs if b == lbl) / n)
        for lbl in labels
    )
    if abs(1.0 - p_e) < 1e-12:
        return 1.0 if abs(p_o - 1.0) < 1e-12 else 0.0
    return round((p_o - p_e) / (1.0 - p_e), 4)


def score_recheck_records(
    gt_rows: list[dict[str, Any]],
    blind_rows: list[dict[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    gt_by_id = {r["sample_id"]: r for r in gt_rows}
    doc_pairs: list[tuple[str, str]] = []
    disputed: list[dict[str, Any]] = []
    span_tp = span_fp = span_fn = 0

    for row in blind_rows:
        recheck_label = str(row.get("recheck_doc_label", "")).strip()
        if recheck_label not in {"violation", "compliant"}:
            continue
        sid = row["sample_id"]
        if sid not in gt_by_id:
            continue
        gt = gt_by_id[sid]
        gt_label = gt["doc_label"]
        doc_pairs.append((gt_label, recheck_label))

        rc_spans_raw = row.get("recheck_spans", []) or []
        rc_findings = [
            {
                "span": {"start": int(s["start"]), "end": int(s["end"])},
                "category": str(s.get("category", "")),
            }
            for s in rc_spans_raw
            if isinstance(s, dict) and "start" in s and "end" in s
        ]
        gt_spans = gt.get("spans", [])
        matched, un_gt, un_pred = match_spans_greedy(
            gt_spans,
            rc_findings,
            iou_threshold=0.5,
            category_matcher=lambda g, p: (not p) or (major_class(g) == major_class(p)),
        )
        span_tp += len(matched)
        span_fn += len(un_gt)
        span_fp += len(un_pred)

        if recheck_label != gt_label or un_gt or un_pred:
            disputed.append(
                {
                    "sample_id": sid,
                    "original_doc_label": gt_label,
                    "recheck_doc_label": recheck_label,
                    "original_spans": gt_spans,
                    "recheck_spans": rc_spans_raw,
                    "recheck_notes": row.get("recheck_notes", ""),
                }
            )

    n_scored = len(doc_pairs)
    doc_agree = (
        round(sum(1 for a, b in doc_pairs if a == b) / n_scored, 4)
        if n_scored
        else 0.0
    )
    span_denom = 2 * span_tp + span_fp + span_fn
    span_f1 = round((2 * span_tp) / span_denom, 4) if span_denom else 0.0
    summary = {
        "n_scored": n_scored,
        "doc_agreement": doc_agree,
        "doc_cohens_kappa": compute_cohens_kappa(doc_pairs),
        "span_iou_0_5_tp": span_tp,
        "span_iou_0_5_fp": span_fp,
        "span_iou_0_5_fn": span_fn,
        "span_iou_0_5_f1": span_f1,
        "disputed_count": len(disputed),
    }
    return summary, disputed


def main() -> int:
    parser = argparse.ArgumentParser(description="计算盲标自重标一致率并输出争议样本")
    parser.add_argument("--dataset", type=str, default="data/eval/eval_v0.1.jsonl")
    parser.add_argument(
        "--blind",
        type=str,
        default="data/eval/recheck/blind_v0.1_subset.jsonl",
    )
    parser.add_argument(
        "--summary-out",
        type=str,
        default="data/eval/recheck/recheck_summary.json",
    )
    parser.add_argument(
        "--disputed-out",
        type=str,
        default="data/eval/disputed.jsonl",
    )
    args = parser.parse_args()
    summary, disputed = score_recheck_records(
        _load_jsonl(ROOT / args.dataset), _load_jsonl(ROOT / args.blind)
    )
    out_path = ROOT / args.summary_out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    disputed_path = ROOT / args.disputed_out
    with disputed_path.open("w", encoding="utf-8") as fh:
        for item in disputed:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
