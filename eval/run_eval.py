#!/usr/bin/env python3
"""明镜 / Mingjing 消融评测运行器（仅调用 AuditOrchestrator 公开接口）。"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from eval.metrics import compute_experiment_metrics, compute_preregistration_checks
from mingjing.adapters.content import ContentAdapter
from mingjing.config import LLMSettings, load_engine_config
from mingjing.orchestrator import AuditOrchestrator


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                rows.append(json.loads(stripped))
    return rows


def _load_valid_clause_ids(clauses_path: Path) -> set[str]:
    return {row["clause_id"] for row in _load_jsonl(clauses_path)}


def _git_commit() -> str:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        return proc.stdout.strip() or "unknown"
    except OSError:
        return "unknown"


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_single_experiment(
    config_path: Path,
    dataset_path: Path,
    out_dir: Path,
    valid_clause_ids: set[str],
    no_cache: bool = False,
) -> tuple[str, dict[str, Any]]:
    overrides: dict[str, Any] = {}
    if no_cache:
        overrides["use_cache"] = False
    config = load_engine_config(config_path, **overrides)
    llm_settings = LLMSettings()
    orchestrator = AuditOrchestrator(config=config, llm_settings=llm_settings)
    adapter = ContentAdapter()
    samples = _load_jsonl(dataset_path)

    out_dir.mkdir(parents=True, exist_ok=True)
    exp_slug = config.exp_name.lower()
    pred_path = out_dir / f"{exp_slug}_predictions.jsonl"
    metrics_path = out_dir / f"{exp_slug}_metrics.json"

    records: list[dict[str, Any]] = []
    for sample in samples:
        req = adapter.load_text(
            sample["text"],
            request_id=sample["sample_id"],
            meta={"channel": sample["text_source"]["channel"]},
        )
        result = orchestrator.audit(req)
        rec = {
            "sample_id": sample["sample_id"],
            "ground_truth": sample,
            "prediction": result.model_dump(),
        }
        records.append(rec)

    with pred_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    exp_metrics = compute_experiment_metrics(
        records, valid_clause_ids=valid_clause_ids, iou_threshold=0.5
    )
    exp_metrics["config"] = config.model_dump()
    exp_metrics["predictions_file"] = str(pred_path.relative_to(PROJECT_ROOT))
    metrics_path.write_text(
        json.dumps(exp_metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    p = exp_metrics["primary_major_class"]
    d = exp_metrics["document_level"]
    perf = exp_metrics["performance"]
    print(
        f"[{config.exp_name}] "
        f"HSR={p['high_severity_recall']:.4f} | "
        f"Cost={p['cost']} | "
        f"P={p['precision']:.4f} R={p['recall']:.4f} F1={p['f1']:.4f} | "
        f"FPR(all)={d['doc_fpr_all_compliant']:.4f} "
        f"FPR(adv)={d['doc_fpr_adversarial_compliant']:.4f} | "
        f"CiteAcc={p['evidence_citation_accuracy']:.4f} | "
        f"LLM={perf['llm_called_count']}(cache={perf['llm_cache_hit_count']}) | "
        f"Tok={perf['input_tokens_total']}+{perf['output_tokens_total']}"
    )
    return config.exp_name, exp_metrics


def _print_summary_table(experiments: dict[str, dict[str, Any]]) -> None:
    header = (
        f"{'Exp':<5} {'HSR':>7} {'Cost':>6} {'P':>7} {'R':>7} {'F1':>7} "
        f"{'FPR_all':>8} {'FPR_adv':>8} {'CiteAcc':>8} {'Halluc':>7} {'p50ms':>7} {'p95ms':>7}"
    )
    print("\n" + header)
    print("-" * len(header))
    for name, m in experiments.items():
        p = m["primary_major_class"]
        d = m["document_level"]
        s = m["source_attribution"]
        perf = m["performance"]
        print(
            f"{name:<5} {p['high_severity_recall']:>7.4f} {p['cost']:>6d} "
            f"{p['precision']:>7.4f} {p['recall']:>7.4f} {p['f1']:>7.4f} "
            f"{d['doc_fpr_all_compliant']:>8.4f} {d['doc_fpr_adversarial_compliant']:>8.4f} "
            f"{p['evidence_citation_accuracy']:>8.4f} {s['citation_hallucination_rate']:>7.4f} "
            f"{perf['latency_p50_ms']:>7.1f} {perf['latency_p95_ms']:>7.1f}"
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="明镜 / Mingjing 评测流水线")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--config", type=str, help="运行单个实验配置 YAML")
    group.add_argument("--configs", nargs="+", type=str, help="批量运行多个实验配置并汇总")
    parser.add_argument(
        "--dataset",
        type=str,
        default="data/eval/eval_v0.1.jsonl",
        help="评测数据集路径",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="eval/results",
        help="输出目录",
    )
    parser.add_argument(
        "--summary-out",
        type=str,
        default="eval/results/metrics.json",
        help="汇总 JSON 输出路径（仅 --configs 模式）",
    )
    parser.add_argument("--no-cache", action="store_true", help="禁用缓存读取")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    dataset_path = PROJECT_ROOT / args.dataset
    out_dir = PROJECT_ROOT / args.out_dir
    clauses_path = PROJECT_ROOT / "data/regulations/clauses.jsonl"
    valid_clause_ids = _load_valid_clause_ids(clauses_path)
    llm_settings = LLMSettings()

    config_paths = [args.config] if args.config else list(args.configs)
    experiments: dict[str, dict[str, Any]] = {}
    for cfg in config_paths:
        cfg_path = Path(cfg) if Path(cfg).is_absolute() else (PROJECT_ROOT / cfg)
        name, metrics = run_single_experiment(
            config_path=cfg_path,
            dataset_path=dataset_path,
            out_dir=out_dir,
            valid_clause_ids=valid_clause_ids,
            no_cache=args.no_cache,
        )
        experiments[name] = metrics

    if args.configs:
        summary_out = (
            Path(args.summary_out)
            if Path(args.summary_out).is_absolute()
            else (PROJECT_ROOT / args.summary_out)
        )
        summary_out.parent.mkdir(parents=True, exist_ok=True)
        models_all: list[str] = []
        for m in experiments.values():
            for model_id in m["performance"]["models_seen"]:
                if model_id not in models_all:
                    models_all.append(model_id)
        checks = (
            compute_preregistration_checks(experiments["E0"], experiments["E6"])
            if ("E0" in experiments and "E6" in experiments)
            else None
        )
        summary = {
            "schema_version": "0.1",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "git_commit": _git_commit(),
            "dataset_path": args.dataset,
            "dataset_sha256": _file_sha256(dataset_path),
            "preregistration_path": "eval/PREREGISTRATION.md",
            "base_url": llm_settings.llm_base_url,
            "configured_model": llm_settings.llm_model,
            "api_returned_models": models_all,
            "pricing_meta": {
                "note": "估算 RMB 成本基于以下单价假设，与真实计费账单分开披露",
                "input_price_per_1m_cny": 2.0,
                "output_price_per_1m_cny": 8.0,
            },
            "experiments": experiments,
            "preregistration_checks": checks,
        }
        summary_out.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        _print_summary_table(experiments)
        if checks is not None:
            print("\n预注册阈值核验（E6 vs E0）:")
            print(
                f"  - Cost 降幅: {checks['cost']['reduction_pct']*100:.2f}% "
                f"(目标 {checks['cost']['target']}) -> {'PASS' if checks['cost']['passed'] else 'FAIL'}"
            )
            print(
                f"  - FPR(all) 降幅: {checks['fpr_all_compliant']['drop_pp']:.2f} pp "
                f"(目标 {checks['fpr_all_compliant']['target']}) -> {'PASS' if checks['fpr_all_compliant']['passed'] else 'FAIL'}"
            )
            print(
                f"  - High-Severity Recall: {checks['high_severity_recall']['e6']:.4f} "
                f"vs E0 {checks['high_severity_recall']['e0']:.4f} "
                f"(目标 {checks['high_severity_recall']['target']}) -> "
                f"{'PASS' if checks['high_severity_recall']['passed'] else 'FAIL'}"
            )
            print(f"  - 综合结论: {'ALL PASSED' if checks['all_passed'] else 'NOT ALL PASSED'}")
        print(f"\n汇总已写出: {summary_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
