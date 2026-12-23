"""明镜 / Mingjing — B 端合规专员单页工作台（Streamlit）。

架构约束：本界面仅通过 AuditOrchestrator 公开门面调用审核与按需改写能力，
通过 FeedbackStore 与 ReportExporter 完成 HITL 纠偏落盘与带免责声明的报告导出。
"""

from __future__ import annotations

import html
import json
import sys
from pathlib import Path
from typing import Any

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from mingjing.config import load_engine_config
from mingjing.feedback.store import FeedbackStore
from mingjing.orchestrator import AuditOrchestrator
from mingjing.report.exporter import export_json, export_markdown
from mingjing.schemas import (
    DEFAULT_DISCLAIMER,
    AuditResult,
    FeedbackRecord,
    Finding,
)

DEMO_CASES: dict[str, str] = {
    "① 豁免与否定风险提示": (
        "本公司坚持客户利益至上，致力于成为受投资者长期信赖的综合性资产管理机构。"
        "服务对象涵盖银行、证券及保险机构。基金有风险，投资须谨慎，管理人不保证基金一定盈利，也不保证最低收益。"
    ),
    "② 隐性收益预测（无T1词）": (
        "精选行业龙头，把握九月启动即将暴涨的翻倍机会，由资深研究团队亲自指导，助您轻松获利。"
    ),
    "③ 复合保本保收益承诺": (
        "产品A为稳健型保本保收益基金8%-12%，本金无忧、零风险，适合追求确定回报的投资者。"
    ),
    "④ 常规合规介绍": (
        "证券投资基金是指通过发售基金份额集中投资者资金，由基金托管人托管、基金管理人管理的集合投资方式。"
        "投资者应认真阅读招募说明书与风险揭示书。"
    ),
}

CONFIG_OPTIONS: dict[str, str] = {
    "E6 · 完整双轨（推荐）": "eval/configs/e6.yaml",
    "E3 · 纯 LLM + BM25 + 豁免（对照）": "eval/configs/e3.yaml",
    "E0 · 纯规则基线（对照）": "eval/configs/e0.yaml",
}

_VERDICT_BANNER = {
    "red": ("🔴 高危拦截（RED）", "error"),
    "yellow": ("🟡 转人工复核（YELLOW）", "warning"),
    "green": ("🟢 建议放行（GREEN）", "success"),
}

_SEV_STYLE = {
    "high": "background:#fde2e2;border-bottom:2px solid #dc2626;color:#7f1d1d;",
    "medium": "background:#fef3c7;border-bottom:2px solid #d97706;color:#78350f;",
    "low": "background:#e5e7eb;border-bottom:2px solid #6b7280;color:#1f2937;",
}

_SEV_RANK = {"low": 1, "medium": 2, "high": 3}


def _render_highlighted_html(text: str, findings: list[Finding]) -> str:
    if not text:
        return "<em>（无文本）</em>"
    if not findings:
        return f"<div style='line-height:1.85;font-size:15px;'>{html.escape(text)}</div>"

    # 为每个字符选择最高严重级别的 finding 标记，避免重叠 span 破坏 HTML
    char_owner: list[Finding | None] = [None] * len(text)
    for f in findings:
        start = max(0, min(len(text), f.span.start))
        end = max(start, min(len(text), f.span.end))
        for i in range(start, end):
            cur = char_owner[i]
            if cur is None or _SEV_RANK[f.severity] > _SEV_RANK[cur.severity]:
                char_owner[i] = f

    parts: list[str] = []
    i = 0
    while i < len(text):
        owner = char_owner[i]
        j = i + 1
        while j < len(text) and char_owner[j] is owner:
            j += 1
        chunk = html.escape(text[i:j]).replace("\n", "<br/>")
        if owner is None:
            parts.append(chunk)
        else:
            style = _SEV_STYLE.get(owner.severity, _SEV_STYLE["medium"])
            badge = (
                f"<sup style='font-size:10px;font-weight:700;margin-left:2px;'>"
                f"{html.escape(owner.finding_id)}</sup>"
            )
            title = html.escape(f"{owner.finding_id} {owner.category} ({owner.severity})")
            parts.append(
                f"<mark title='{title}' style='padding:1px 3px;border-radius:4px;{style}'>"
                f"{chunk}{badge}</mark>"
            )
        i = j
    return f"<div style='line-height:1.9;font-size:15px;padding:12px;border:1px solid #e5e7eb;border-radius:8px;background:#fafafa;'>{''.join(parts)}</div>"


@st.cache_resource
def _get_orchestrator(config_path: str) -> AuditOrchestrator:
    cfg = load_engine_config(config_path)
    return AuditOrchestrator(config=cfg)


def _get_feedback_store() -> FeedbackStore:
    return FeedbackStore("data/feedback/feedback.jsonl")


def _render_workbench_tab() -> None:
    if "input_text" not in st.session_state:
        st.session_state["input_text"] = DEMO_CASES["① 豁免与否定风险提示"]

    left_col, right_col = st.columns([1.0, 1.25], gap="large")

    with left_col:
        st.subheader("待审文案输入")
        demo_cols = st.columns(2)
        for idx, (label, sample_text) in enumerate(DEMO_CASES.items()):
            with demo_cols[idx % 2]:
                if st.button(label, use_container_width=True, key=f"demo_{idx}"):
                    st.session_state["input_text"] = sample_text
                    st.session_state.pop("last_result", None)
                    st.session_state.pop("last_text", None)

        uploaded = st.file_uploader("或上传 UTF-8 文本文件（.txt / .md）", type=["txt", "md"])
        if uploaded is not None:
            st.session_state["input_text"] = uploaded.read().decode("utf-8", errors="replace")

        text_input = st.text_area(
            "营销宣传文案",
            key="input_text",
            height=220,
            placeholder="请粘贴待审核的金融营销文案……",
        )
        selected_cfg_label = st.selectbox("审核方案", list(CONFIG_OPTIONS.keys()))
        config_path = CONFIG_OPTIONS[selected_cfg_label]

        run_btn = st.button("开始合规审核", type="primary", use_container_width=True)
        if run_btn:
            if not text_input.strip():
                st.warning("请先输入或上传待审文案。")
            else:
                with st.spinner("正在执行双轨审核……"):
                    try:
                        orch = _get_orchestrator(config_path)
                        result = orch.audit_text(text_input.strip())
                        st.session_state["last_result"] = result
                        st.session_state["last_text"] = text_input.strip()
                        st.session_state["last_config_path"] = config_path
                    except Exception as exc:
                        st.error(f"审核启动失败：{exc}")

    with right_col:
        st.subheader("审核结论与溯源审计")
        result: AuditResult | None = st.session_state.get("last_result")
        audited_text: str = st.session_state.get("last_text", "")
        active_cfg_path: str = st.session_state.get("last_config_path", "eval/configs/e6.yaml")

        if result is None:
            st.info("在左侧选择演示案例或输入文案，点击「开始合规审核」查看结果。")
            return

        label, level = _VERDICT_BANNER.get(result.doc_verdict, (result.doc_verdict, "info"))
        getattr(st, level)(f"**{label}**｜{result.summary}")
        if result.degraded:
            st.error(f"语义审核不可用，已降级为纯规则结果，所有内容须人工复核。（原因：{result.degraded_reason}）")

        m = result.metrics
        st.caption(
            f"规则命中 `{m.rule_hits}` · 规则耗时 `{m.rule_latency_ms:.2f}ms` · "
            f"API 耗时 `{m.llm_latency_ms:.1f}ms` · 模型 `{m.model or '-'}` · "
            f"Tokens `{m.input_tokens}+{m.output_tokens}` · 估算成本 `¥{m.cost_cny:.5f}`"
        )

        st.markdown("**原文高亮溯源**")
        st.markdown(_render_highlighted_html(audited_text, result.findings), unsafe_allow_html=True)

        st.markdown(f"**违规 / 待复核明细（{len(result.findings)}）**")
        fb_store = _get_feedback_store()

        for f in result.findings:
            conflict_tag = " ⚠️ 两轨冲突" if f.agreement == "conflict" else ""
            header = (
                f"{f.finding_id}｜{f.severity.upper()}｜{f.category}｜"
                f"「{f.span.surface[:24]}」{conflict_tag}"
            )
            with st.expander(header, expanded=True):
                st.write(
                    f"**来源归因**：`{'+'.join(f.detected_by)}`（`{f.agreement}`）｜"
                    f"**置信度**：`{f.confidence:.2f}`｜"
                    f"**区间**：`[{f.span.start}, {f.span.end}]`"
                )
                st.write(f"**判定理由**：{f.rationale}")

                if f.violated_clauses:
                    st.markdown("**法规条款依据：**")
                    for c in f.violated_clauses:
                        url_md = f" — [官方原文]({c.url})" if c.url else ""
                        st.markdown(f"- `{c.clause_id}` {c.source_no}{url_md}")
                        if c.quote:
                            st.caption(c.quote)

                if f.suggestion is not None:
                    badge = (
                        "✅ 二次规则复检通过"
                        if f.suggestion.rule_recheck_passed
                        else f"❌ 复检未通过（触发 {f.suggestion.recheck_hits}）"
                    )
                    st.success(f"**建议改写**：{f.suggestion.rewritten}\n\n{f.suggestion.rewrite_note}（{badge}）")

                act_cols = st.columns([1.4, 1.0, 1.0])
                with act_cols[0]:
                    if st.button("生成改写建议 (Auto-Fix)", key=f"rw_{result.request_id}_{f.finding_id}"):
                        with st.spinner("生成改写并执行二次规则复检……"):
                            try:
                                orch = _get_orchestrator(active_cfg_path)
                                sug = orch.rewrite_finding(audited_text, f)
                                updated = [
                                    item.model_copy(update={"suggestion": sug})
                                    if item.finding_id == f.finding_id
                                    else item
                                    for item in result.findings
                                ]
                                st.session_state["last_result"] = result.model_copy(
                                    update={"findings": updated}
                                )
                                st.rerun()
                            except Exception as exc:
                                st.error(f"改写失败：{exc}")
                with act_cols[1]:
                    if st.button("确认违规", key=f"cf_{result.request_id}_{f.finding_id}"):
                        fb_store.append(
                            FeedbackRecord(
                                request_id=result.request_id,
                                finding_id=f.finding_id,
                                surface=f.span.surface,
                                system_verdict=f.severity,
                                system_category=f.category,
                                detected_by=list(f.detected_by),
                                human_action="confirm_violation",
                                ts="",
                            )
                        )
                        st.toast(f"已记录 {f.finding_id}：确认违规")
                with act_cols[2]:
                    if st.button("标记误报", key=f"fp_{result.request_id}_{f.finding_id}"):
                        fb_store.append(
                            FeedbackRecord(
                                request_id=result.request_id,
                                finding_id=f.finding_id,
                                surface=f.span.surface,
                                system_verdict=f.severity,
                                system_category=f.category,
                                detected_by=list(f.detected_by),
                                human_action="false_positive",
                                human_note="工作台标记误报",
                                ts="",
                            )
                        )
                        st.toast(f"已记录 {f.finding_id}：误报")

        with st.expander(f"依法豁免放行审计栏（{len(result.exempted_candidates)} 项）", expanded=bool(result.exempted_candidates)):
            if not result.exempted_candidates:
                st.write("本次无规则命中被依法豁免放行。")
            else:
                for ex in result.exempted_candidates:
                    st.markdown(
                        f"- 词条 **`{ex.rule_term}`**（`{ex.tier}`）→ 豁免 ID **`{ex.exemption_id}`**（置信度 `{ex.confidence:.2f}`）\n"
                        f"  - 法规依据：{ex.exemption_basis}\n"
                        f"  - 豁免理由：{ex.rationale}"
                    )

        dl_cols = st.columns(2)
        with dl_cols[0]:
            md_str = export_markdown(audited_text, result)
            st.download_button(
                "导出审核报告 (Markdown)",
                data=md_str.encode("utf-8"),
                file_name=f"mingjing_{result.request_id}.md",
                mime="text/markdown",
                use_container_width=True,
            )
        with dl_cols[1]:
            json_str = export_json(audited_text, result)
            st.download_button(
                "导出审核结果 (JSON)",
                data=json_str.encode("utf-8"),
                file_name=f"mingjing_{result.request_id}.json",
                mime="application/json",
                use_container_width=True,
            )
        st.caption(DEFAULT_DISCLAIMER)


def _render_feedback_tab() -> None:
    st.subheader("HITL 人工纠偏队列")
    store = _get_feedback_store()
    records = store.load_all()
    if not records:
        st.info("暂无纠偏记录。请在「合规审核工作台」点击「确认违规」或「标记误报」后刷新查看。")
        return

    agg = store.aggregate_by_category()
    st.markdown("**按违规类别聚合统计**")
    agg_rows = [{"category": cat, **vals} for cat, vals in agg.items()]
    st.dataframe(agg_rows, use_container_width=True, hide_index=True)

    st.markdown("**全量纠偏流水**")
    st.dataframe(store.to_summary_rows(), use_container_width=True, hide_index=True)

    st.download_button(
        "导出纠偏记录 (JSONL)",
        data=store.export_jsonl().encode("utf-8"),
        file_name="mingjing_feedback.jsonl",
        mime="application/jsonl",
    )


def _render_eval_overview_tab() -> None:
    st.subheader("MVP v0.2 消融评测概览（40 条冻结集）")
    metrics_path = PROJECT_ROOT / "eval" / "results" / "v0.2" / "metrics.json"
    if not metrics_path.exists():
        st.warning("尚未生成 eval/results/v0.2/metrics.json，请先运行 bash eval/run_all.sh。")
        return

    data: dict[str, Any] = json.loads(metrics_path.read_text(encoding="utf-8"))
    st.caption(
        f"Commit `{data.get('git_commit')}` · 数据集 SHA-256 `{data.get('dataset_sha256', '')[:12]}…` · "
        f"配置模型 `{data.get('configured_model')}` · 实测返回 `{', '.join(data.get('api_returned_models', []))}`"
    )
    rows = []
    for name, m in data.get("experiments", {}).items():
        p = m["primary_major_class"]
        d = m["document_level"]
        s = m["source_attribution"]
        perf = m["performance"]
        no_c1 = m.get("text_only_excluding_c1", {})
        rows.append(
            {
                "实验": name,
                "HSR(全集)": f"{p['high_severity_recall']:.4f}",
                "HSR(去C1)": f"{no_c1.get('high_severity_recall', 0.0):.4f}",
                "Cost": p["cost"],
                "F1": f"{p['f1']:.4f}",
                "DocAcc": f"{d['doc_accuracy']:.4f}",
                "FPR(all)": f"{d['doc_fpr_all_compliant']:.4f}",
                "FPR(adv)": f"{d['doc_fpr_adversarial_compliant']:.4f}",
                "CiteAcc": f"{p['evidence_citation_accuracy']:.4f}",
                "OutKB": f"{s['out_of_kb_citation_rate']:.4f}",
                "API p50(ms)": perf.get("api_latency_p50_ms", 0.0),
                "均成本(元)": f"{perf['cost_cny_avg']:.5f}",
            }
        )
    st.dataframe(rows, use_container_width=True, hide_index=True)

    c3 = data.get("e6_vs_e3_comparison")
    if c3:
        st.markdown("**正面对照：E6（完整双轨）vs E3（纯 LLM + BM25 + 白名单 + 豁免）**")
        cols = st.columns(4)
        cols[0].metric("HSR 差值", f"{c3['hsr_diff']:+.4f}", f"E6={c3['hsr_e6']:.4f} / E3={c3['hsr_e3']:.4f}")
        cols[1].metric("Cost 差值", f"{c3['cost_diff']:+d}", f"E6={c3['cost_e6']} / E3={c3['cost_e3']}")
        cols[2].metric("FPR(all) 差值", f"{c3['fpr_diff_pp']:+.2f} pp")
        cols[3].metric("引用准确率", f"{c3['cite_acc_e6']:.4f}", f"E3={c3['cite_acc_e3']:.4f}")


def main() -> None:
    st.set_page_config(page_title="明镜 · 金融营销合规审核工作台", page_icon="⚖️", layout="wide")
    st.title("明镜 / Mingjing · 金融营销内容合规审核工作台")
    st.caption("确定性双轨流水线：四层词库规则引擎 + BM25 条款检索 + LLM 语义复核 + 法定豁免校验")

    tab_wb, tab_fb, tab_ev = st.tabs(["合规审核工作台", "纠偏队列（HITL）", "评测概览（v0.2）"])
    with tab_wb:
        _render_workbench_tab()
    with tab_fb:
        _render_feedback_tab()
    with tab_ev:
        _render_eval_overview_tab()


if __name__ == "__main__":
    main()
