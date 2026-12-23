"""审核报告导出器（Markdown / JSON，强制包含免责声明，对齐设计文档 §8.4）。"""

from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from mingjing.config import PROJECT_ROOT
from mingjing.schemas import DEFAULT_DISCLAIMER, AuditResult

_VERDICT_LABEL = {
    "red": "🔴 RED（高危拦截）",
    "yellow": "🟡 YELLOW（转人工复核）",
    "green": "🟢 GREEN（建议放行）",
}


def get_git_commit(cwd: Path = PROJECT_ROOT) -> str:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=cwd,
            capture_output=True,
            text=True,
            check=False,
        )
        return proc.stdout.strip() or "unknown"
    except OSError:
        return "unknown"


def export_markdown(
    text: str,
    result: AuditResult,
    git_commit: str | None = None,
) -> str:
    commit = git_commit if git_commit is not None else get_git_commit()
    ts = datetime.now(timezone.utc).isoformat()
    disclaimer = result.disclaimer or DEFAULT_DISCLAIMER
    m = result.metrics

    lines: list[str] = [
        "# 明镜 / Mingjing 金融营销内容合规审核报告",
        "",
        f"> **免责声明**：{disclaimer}",
        "",
        "## 1. 审核概览",
        "",
        "| 字段 | 内容 |",
        "| :--- | :--- |",
        f"| 请求 ID | `{result.request_id}` |",
        f"| 文档级结论 | **{_VERDICT_LABEL.get(result.doc_verdict, result.doc_verdict)}** |",
        f"| 摘要 | {result.summary} |",
        f"| 降级状态 | {'是（纯规则降级，须全量人工复核）' if result.degraded else '否'} |",
        f"| 生成时间 (UTC) | `{ts}` |",
        f"| 代码 Commit | `{commit}` |",
        f"| 提示词哈希 | `{m.prompt_version_hash or '-'}` |",
        f"| 调用模型 | `{m.model or '-'}` |",
        f"| Tokens / 估算成本 | `{m.input_tokens} + {m.output_tokens}` / `¥{m.cost_cny:.6f}` |",
        f"| 规则耗时 / API 耗时 / 总耗时 | `{m.rule_latency_ms:.2f} ms` / `{m.llm_latency_ms:.2f} ms` / `{m.latency_ms:.2f} ms` |",
        "",
    ]

    if result.degraded and result.degraded_reason:
        lines.extend(
            [
                f"> **降级原因**：{result.degraded_reason}",
                "",
            ]
        )

    lines.extend(
        [
            "## 2. 待审文案原文",
            "",
            "```text",
            text,
            "```",
            "",
            f"## 3. 违规与待复核项（共 {len(result.findings)} 项）",
            "",
        ]
    )

    if not result.findings:
        lines.append("未检出违规或待复核片段。")
        lines.append("")
    else:
        for f in result.findings:
            lines.extend(
                [
                    f"### {f.finding_id}｜`{f.category}`｜`{f.severity.upper()}`｜来源：`{'+'.join(f.detected_by)}`（`{f.agreement}`，置信度 `{f.confidence:.2f}`）",
                    "",
                    f"- **原文片段** `[{f.span.start}:{f.span.end}]`：`{f.span.surface}`",
                    f"- **判定说明**：{f.rationale}",
                ]
            )
            if f.violated_clauses:
                lines.append("- **命中条款依据**：")
                for c in f.violated_clauses:
                    url_part = f"（[官方原文]({c.url})）" if c.url else ""
                    lines.append(f"  - `{c.clause_id}` {c.source_no}{url_part}")
                    if c.quote:
                        lines.append(f"    > {c.quote.replace(chr(10), ' ')}")
            else:
                lines.append("- **命中条款依据**：无")
            if f.suggestion is not None:
                status = "通过" if f.suggestion.rule_recheck_passed else f"未通过（触发 {f.suggestion.recheck_hits}）"
                lines.extend(
                    [
                        f"- **Auto-Fix 改写建议**：{f.suggestion.rewritten}",
                        f"- **改写说明**：{f.suggestion.rewrite_note}",
                        f"- **二次规则复检**：{status}",
                    ]
                )
            lines.append("")

    lines.extend(
        [
            f"## 4. 依法豁免放行审计记录（共 {len(result.exempted_candidates)} 项）",
            "",
        ]
    )
    if not result.exempted_candidates:
        lines.append("本次无规则命中被依法豁免放行。")
        lines.append("")
    else:
        lines.extend(
            [
                "| 规则词条 | 层级 | 豁免 ID | 置信度 | 法规依据 | 豁免理由 |",
                "| :--- | :---: | :---: | :---: | :--- | :--- |",
            ]
        )
        for ex in result.exempted_candidates:
            lines.append(
                f"| `{ex.rule_term}` | `{ex.tier}` | `{ex.exemption_id}` | `{ex.confidence:.2f}` | {ex.exemption_basis} | {ex.rationale} |"
            )
        lines.append("")

    if m.warnings:
        lines.extend(["## 5. 系统警告日志", ""])
        for w in m.warnings:
            lines.append(f"- {w}")
        lines.append("")

    lines.extend(["---", "", f"*{disclaimer}*", ""])
    return "\n".join(lines)


def export_json(
    text: str,
    result: AuditResult,
    git_commit: str | None = None,
) -> str:
    commit = git_commit if git_commit is not None else get_git_commit()
    payload: dict[str, Any] = {
        "schema_version": "0.2",
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": commit,
        "input_text": text,
        "result": result.model_dump(),
        "disclaimer": result.disclaimer or DEFAULT_DISCLAIMER,
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)
