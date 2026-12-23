"""明镜 / Mingjing 命令行入口（仅依赖 AuditOrchestrator 公开门面）。"""

from __future__ import annotations

import argparse
import sys

from mingjing.adapters.content import ContentAdapter
from mingjing.config import load_engine_config
from mingjing.orchestrator import AuditOrchestrator
from mingjing.schemas import AuditResult

_VERDICT_BADGE = {
    "red": "RED（高危拦截）",
    "yellow": "YELLOW（人工复核）",
    "green": "GREEN（建议放行）",
}


def _format_human_report(result: AuditResult) -> str:
    lines: list[str] = [
        f"请求 ID: {result.request_id}",
        f"文档结论: {_VERDICT_BADGE.get(result.doc_verdict, result.doc_verdict)}",
        f"摘要: {result.summary}",
    ]
    if result.degraded:
        lines.append(f"[降级警告] {result.degraded_reason}")

    if result.findings:
        lines.append("\n违规 / 待复核项：")
        for f in result.findings:
            cids = ", ".join(c.clause_id for c in f.violated_clauses) or "无"
            lines.append(
                f"  - [{f.finding_id}] {f.severity.upper()} | {f.category} | "
                f"来源={','.join(f.detected_by)}({f.agreement}) | 置信度={f.confidence:.2f}"
            )
            lines.append(
                f"    原文[{f.span.start}:{f.span.end}]: {f.span.surface!r}"
            )
            lines.append(f"    条款: {cids}")
            lines.append(f"    说明: {f.rationale}")
            if f.suggestion is not None:
                status = "通过" if f.suggestion.rule_recheck_passed else "未通过"
                lines.append(f"    建议改写: {f.suggestion.rewritten}")
                lines.append(
                    f"    改写说明: {f.suggestion.rewrite_note} [二次规则复检：{status}]"
                )

    if result.exempted_candidates:
        lines.append("\n依法豁免放行记录（审计追踪）：")
        for ex in result.exempted_candidates:
            lines.append(
                f"  - 词条={ex.rule_term!r}({ex.tier}) | 豁免ID={ex.exemption_id} | "
                f"置信度={ex.confidence:.2f}"
            )
            lines.append(f"    依据: {ex.exemption_basis}")
            lines.append(f"    理由: {ex.rationale}")

    m = result.metrics
    lines.append(
        f"\n运行统计: 规则命中={m.rule_hits} | 规则耗时={m.rule_latency_ms:.2f}ms | "
        f"LLM调用={m.llm_called}(缓存命中={m.llm_cache_hit}) | "
        f"模型={m.model or '-'} | Tokens={m.input_tokens}+{m.output_tokens} | "
        f"估算成本=¥{m.cost_cny:.6f} | 总耗时={m.latency_ms:.2f}ms"
    )
    if m.warnings:
        lines.append("警告：")
        for w in m.warnings:
            lines.append(f"  * {w}")
    lines.append(f"\n免责声明: {result.disclaimer}")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="明镜 / Mingjing 金融营销宣传合规审核 CLI")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--text", type=str, help="直接传入待审核文本")
    group.add_argument("--file", type=str, help="待审核的 UTF-8 .txt / .md 文件路径")
    parser.add_argument(
        "--config",
        type=str,
        default="eval/configs/default.yaml",
        help="YAML 配置文件路径（默认 eval/configs/default.yaml）",
    )
    parser.add_argument("--rewrite", action="store_true", help="对中高危违规项生成合规改写建议")
    parser.add_argument("--no-cache", action="store_true", help="本次调用禁用 LLM 磁盘缓存")
    parser.add_argument("--json", action="store_true", help="以 JSON 格式输出结果")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    overrides: dict[str, object] = {}
    if args.rewrite:
        overrides["enable_rewrite"] = True
    if args.no_cache:
        overrides["use_cache"] = False

    config = load_engine_config(args.config, **overrides)
    orchestrator = AuditOrchestrator(config=config)
    adapter = ContentAdapter()
    request = (
        adapter.load_text(args.text)
        if args.text is not None
        else adapter.load_file(args.file)
    )
    result = orchestrator.audit(request)
    if args.json:
        print(result.model_dump_json(indent=2))
    else:
        print(_format_human_report(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
