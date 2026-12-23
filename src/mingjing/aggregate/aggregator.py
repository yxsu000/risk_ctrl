"""RiskAggregator：规则轨与 LLM 轨区间融合、豁免放行、冲突降级与三级分档。"""

from __future__ import annotations

from mingjing.config import EngineConfig
from mingjing.kb.regulation_kb import RegulationKB
from mingjing.schemas import (
    DEFAULT_DISCLAIMER,
    VALID_CATEGORIES,
    AuditMetrics,
    AuditResult,
    ClauseCitation,
    DocVerdict,
    ExemptedCandidate,
    Finding,
    LLMExemptionDecision,
    LLMFinding,
    LLMReviewResponse,
    RuleHit,
    Severity,
    Span,
)

_SEVERITY_RANK: dict[Severity, int] = {"low": 1, "medium": 2, "high": 3}


def _span_overlap(a_start: int, a_end: int, b_start: int, b_end: int) -> tuple[float, float]:
    inter = max(0, min(a_end, b_end) - max(a_start, b_start))
    if inter == 0:
        return 0.0, 0.0
    len_a = max(1, a_end - a_start)
    len_b = max(1, b_end - b_start)
    union = max(1, len_a + len_b - inter)
    iou = inter / union
    containment = inter / min(len_a, len_b)
    return iou, containment


def _is_same_region(hit: RuleHit, llm_f: LLMFinding) -> bool:
    iou, containment = _span_overlap(
        hit.span.start, hit.span.end, llm_f.start, llm_f.end
    )
    return iou > 0.5 or containment >= 0.8


def _stricter_severity(a: Severity, b: Severity) -> Severity:
    return a if _SEVERITY_RANK[a] >= _SEVERITY_RANK[b] else b


def _normalize_category(llm_cat: str, fallback: str) -> str:
    cleaned = llm_cat.strip()
    if cleaned in VALID_CATEGORIES:
        return cleaned
    return fallback


class RiskAggregator:
    """融合轨道 A（RuleHit）与轨道 B（LLMReviewResponse），输出可审计结果。"""

    def __init__(self, kb: RegulationKB, config: EngineConfig) -> None:
        self.kb = kb
        self.config = config

    def _build_citations(self, clause_ids: list[str]) -> list[ClauseCitation]:
        citations: list[ClauseCitation] = []
        seen: set[str] = set()
        for cid in clause_ids:
            if not cid or cid in seen:
                continue
            seen.add(cid)
            clause = self.kb.get_clause(cid)
            if clause is not None:
                citations.append(
                    ClauseCitation(
                        clause_id=clause.clause_id,
                        source_no=f"《{clause.source_doc}》（{clause.source_no}）{clause.article}",
                        quote=clause.text,
                        url=clause.fetched_url,
                    )
                )
            else:
                # 仅在关闭白名单（如 E2 零样本评测）时保留原始输出，用于如实度量条款幻觉率
                citations.append(
                    ClauseCitation(
                        clause_id=cid,
                        source_no="",
                        quote="",
                        url="",
                    )
                )
        return citations

    def _match_exemption(
        self,
        hit: RuleHit,
        exemptions: list[LLMExemptionDecision],
        require_threshold: bool = True,
    ) -> LLMExemptionDecision | None:
        best: LLMExemptionDecision | None = None
        for ex in exemptions:
            ex_rule = self.kb.get_exemption(ex.exemption_id)
            if ex_rule is None:
                continue
            if hit.category not in ex_rule.applicable_categories():
                continue
            if require_threshold and ex.confidence < self.config.exemption_confidence_threshold:
                continue
            term_match = ex.rule_term is not None and ex.rule_term.strip() == hit.term
            surface_match = bool(ex.surface) and (
                hit.term in ex.surface or ex.surface in hit.span.surface
            )
            span_match = False
            if ex.end > ex.start:
                iou, containment = _span_overlap(
                    hit.span.start, hit.span.end, ex.start, ex.end
                )
                span_match = iou > 0.3 or containment >= 0.5
            if term_match or surface_match or span_match:
                if best is None or ex.confidence > best.confidence:
                    best = ex
        return best

    def _merge_two_findings(self, a: Finding, b: Finding, text: str) -> Finding:
        def _priority_key(f: Finding) -> tuple[int, bool, float]:
            return (_SEVERITY_RANK[f.severity], f.agreement != "conflict", f.confidence)

        primary, secondary = (a, b) if _priority_key(a) >= _priority_key(b) else (b, a)
        m_start = min(a.span.start, b.span.start)
        m_end = max(a.span.end, b.span.end)
        m_surface = (
            text[m_start:m_end]
            if 0 <= m_start <= m_end <= len(text)
            else primary.span.surface
        )
        detected_by = []
        for src in ("rule", "llm"):
            if src in a.detected_by or src in b.detected_by:
                detected_by.append(src)
        agreement = "both" if ("rule" in detected_by and "llm" in detected_by) else primary.agreement
        merged_clauses: list[ClauseCitation] = []
        seen_cids: set[str] = set()
        for cit in [*primary.violated_clauses, *secondary.violated_clauses]:
            if cit.clause_id and cit.clause_id not in seen_cids:
                seen_cids.add(cit.clause_id)
                merged_clauses.append(cit)
        return primary.model_copy(
            update={
                "span": Span(start=m_start, end=m_end, surface=m_surface),
                "severity": _stricter_severity(a.severity, b.severity),
                "detected_by": detected_by,
                "agreement": agreement,
                "violated_clauses": merged_clauses,
                "confidence": max(a.confidence, b.confidence),
            }
        )

    def _deduplicate_findings(
        self, findings: list[Finding], text: str, iou_threshold: float = 0.85
    ) -> list[Finding]:
        if len(findings) <= 1:
            return list(findings)
        merged: list[Finding] = []
        for item in findings:
            matched_idx: int | None = None
            for idx, existing in enumerate(merged):
                iou, _ = _span_overlap(
                    existing.span.start,
                    existing.span.end,
                    item.span.start,
                    item.span.end,
                )
                if iou >= iou_threshold:
                    matched_idx = idx
                    break
            if matched_idx is not None:
                merged[matched_idx] = self._merge_two_findings(
                    merged[matched_idx], item, text
                )
            else:
                merged.append(item)
        return merged

    def aggregate(
        self,
        request_id: str,
        text: str,
        rule_hits: list[RuleHit],
        llm_response: LLMReviewResponse | None,
        metrics: AuditMetrics,
        llm_called: bool,
        degraded: bool = False,
        degraded_reason: str | None = None,
    ) -> AuditResult:
        llm_findings = llm_response.findings if (llm_called and llm_response is not None) else []
        llm_exemptions = (
            llm_response.exemptions if (llm_called and llm_response is not None) else []
        )
        llm_needs_human = bool(llm_response.needs_human) if (llm_called and llm_response) else False

        matched_rule_indices: set[int] = set()
        raw_findings: list[Finding] = []
        exempted_candidates: list[ExemptedCandidate] = []

        # 1. 以 LLMFinding 为主锚点融合重叠的 RuleHit
        for llm_f in llm_findings:
            covered_hits: list[RuleHit] = []
            for r_idx, hit in enumerate(rule_hits):
                if r_idx in matched_rule_indices:
                    continue
                if _is_same_region(hit, llm_f):
                    matched_rule_indices.add(r_idx)
                    covered_hits.append(hit)

            if covered_hits:
                merged_start = min([llm_f.start, *(h.span.start for h in covered_hits)])
                merged_end = max([llm_f.end, *(h.span.end for h in covered_hits)])
                # 优先采用完整且合法的并集区间，保证 surface 与原文逐字一致
                merged_span = Span(
                    start=merged_start,
                    end=merged_end,
                    surface=text[merged_start:merged_end],
                )
                severity = llm_f.severity
                for h in covered_hits:
                    severity = _stricter_severity(severity, h.severity_default)
                clause_ids = list(llm_f.violated_clauses)
                for h in covered_hits:
                    if h.source_clause_id not in clause_ids:
                        clause_ids.append(h.source_clause_id)
                needs_human = llm_f.needs_human or (
                    llm_f.confidence < self.config.llm_confidence_threshold
                )
                raw_findings.append(
                    Finding(
                        finding_id="",
                        span=merged_span,
                        category=_normalize_category(llm_f.category, covered_hits[0].category),
                        severity=severity,
                        detected_by=["rule", "llm"],
                        agreement="both",
                        violated_clauses=self._build_citations(clause_ids),
                        rationale=llm_f.rationale
                        or f"规则与语义复核共同命中（{', '.join(h.term for h in covered_hits)}）。",
                        confidence=llm_f.confidence,
                        needs_human=needs_human,
                    )
                )
            else:
                needs_human = llm_f.needs_human or (
                    llm_f.confidence < self.config.llm_confidence_threshold
                )
                raw_findings.append(
                    Finding(
                        finding_id="",
                        span=Span(
                            start=llm_f.start,
                            end=llm_f.end,
                            surface=llm_f.surface,
                        ),
                        category=_normalize_category(llm_f.category, llm_f.category),
                        severity=llm_f.severity,
                        detected_by=["llm"],
                        agreement="llm_only",
                        violated_clauses=self._build_citations(llm_f.violated_clauses),
                        rationale=llm_f.rationale,
                        confidence=llm_f.confidence,
                        needs_human=needs_human,
                    )
                )

        # 2. 处理未被 LLM 确认到 findings 的 RuleHit
        for r_idx, hit in enumerate(rule_hits):
            if r_idx in matched_rule_indices:
                continue

            # 情况 A：纯规则模式（LLM 未调用或降级）
            if not llm_called or llm_response is None:
                raw_findings.append(
                    Finding(
                        finding_id="",
                        span=hit.span,
                        category=hit.category,
                        severity=hit.severity_default,
                        detected_by=["rule"],
                        agreement="rule_only",
                        violated_clauses=self._build_citations([hit.source_clause_id]),
                        rationale=(
                            f"规则层命中 {hit.tier} 词条「{hit.term}」"
                            + (
                                f"（检测到前向否定线索：{hit.negation_cue}，需人工结合语境复核）"
                                if hit.in_negation_window
                                else ""
                            )
                        ),
                        confidence=1.0,
                        needs_human=hit.needs_llm,
                    )
                )
                continue

            # 情况 B：T2/T3/T4 或处于否定窗口内的 T1（needs_llm=True）
            if hit.needs_llm:
                if self.config.enable_exemptions:
                    matched_ex = self._match_exemption(
                        hit, llm_exemptions, require_threshold=True
                    )
                    if matched_ex is not None:
                        ex_rule = self.kb.get_exemption(matched_ex.exemption_id)
                        exempted_candidates.append(
                            ExemptedCandidate(
                                rule_term=hit.term,
                                tier=hit.tier,
                                span=hit.span,
                                exemption_id=matched_ex.exemption_id,
                                exemption_basis=ex_rule.basis if ex_rule else "",
                                confidence=matched_ex.confidence,
                                rationale=matched_ex.rationale
                                or (ex_rule.condition if ex_rule else "满足法定豁免条件"),
                                status="exempted",
                            )
                        )
                        continue
                # E4（关闭豁免）或无有效高置信豁免依据 → 冲突降级人工复核
                low_conf_ex = (
                    self._match_exemption(hit, llm_exemptions, require_threshold=False)
                    if self.config.enable_exemptions
                    else None
                )
                detail = (
                    f"语义复核给出的豁免 {low_conf_ex.exemption_id} 置信度 "
                    f"{low_conf_ex.confidence:.2f} 低于阈值 "
                    f"{self.config.exemption_confidence_threshold:.2f}，降级转人工复核。"
                    if low_conf_ex is not None
                    else "语义复核未给出有效豁免依据且未判违规，两轨分歧降级转人工复核。"
                )
                raw_findings.append(
                    Finding(
                        finding_id="",
                        span=hit.span,
                        category=hit.category,
                        severity="medium",
                        detected_by=["rule"],
                        agreement="conflict",
                        violated_clauses=self._build_citations([hit.source_clause_id]),
                        rationale=f"规则命中「{hit.term}」（{hit.tier}）。{detail}",
                        confidence=low_conf_ex.confidence if low_conf_ex else 0.5,
                        needs_human=True,
                    )
                )
                continue

            # 情况 C：非否定窗口的 T1 硬性红线（needs_llm=False）
            attempted_ex = self._match_exemption(
                hit, llm_exemptions, require_threshold=False
            )
            if attempted_ex is not None:
                raw_findings.append(
                    Finding(
                        finding_id="",
                        span=hit.span,
                        category=hit.category,
                        severity="medium",
                        detected_by=["rule"],
                        agreement="conflict",
                        violated_clauses=self._build_citations([hit.source_clause_id]),
                        rationale=(
                            f"规则命中非否定语境硬性红线「{hit.term}」（T1），"
                            f"语义复核试图援引 {attempted_ex.exemption_id} 豁免，"
                            "两轨冲突，降级转人工复核。"
                        ),
                        confidence=attempted_ex.confidence,
                        needs_human=True,
                    )
                )
            else:
                raw_findings.append(
                    Finding(
                        finding_id="",
                        span=hit.span,
                        category=hit.category,
                        severity="high",
                        detected_by=["rule"],
                        agreement="rule_only",
                        violated_clauses=self._build_citations([hit.source_clause_id]),
                        rationale=(
                            f"规则层命中硬性红线「{hit.term}」（T1），"
                            "语义复核未单独输出，保留硬红线拦截。"
                        ),
                        confidence=1.0,
                        needs_human=False,
                    )
                )

        # 3. 合并高度重叠（IoU >= 0.85）的同区间重复 finding，排序并分配 finding_id
        deduped_findings = self._deduplicate_findings(raw_findings, text, iou_threshold=0.85)
        deduped_findings.sort(
            key=lambda f: (f.span.start, f.span.end, -_SEVERITY_RANK[f.severity])
        )
        final_findings: list[Finding] = [
            f.model_copy(update={"finding_id": f"F{idx}"})
            for idx, f in enumerate(deduped_findings, start=1)
        ]

        # 4. 计算文档级三级分档（降级状态绝不输出 green）
        doc_verdict = self._compute_verdict(
            final_findings, degraded=degraded, llm_needs_human=llm_needs_human
        )
        summary = self._build_summary(
            final_findings, exempted_candidates, doc_verdict, degraded=degraded
        )

        return AuditResult(
            request_id=request_id,
            doc_verdict=doc_verdict,
            summary=summary,
            findings=final_findings,
            exempted_candidates=exempted_candidates,
            degraded=degraded,
            degraded_reason=degraded_reason,
            metrics=metrics,
            disclaimer=DEFAULT_DISCLAIMER,
        )

    def _compute_verdict(
        self,
        findings: list[Finding],
        degraded: bool,
        llm_needs_human: bool,
    ) -> DocVerdict:
        if degraded:
            return "yellow"
        if any(f.severity == "high" and f.agreement != "conflict" for f in findings):
            return "red"
        if (
            any(
                f.severity == "medium" or f.agreement == "conflict" or f.needs_human
                for f in findings
            )
            or llm_needs_human
        ):
            return "yellow"
        return "green"

    def _build_summary(
        self,
        findings: list[Finding],
        exempted: list[ExemptedCandidate],
        verdict: DocVerdict,
        degraded: bool,
    ) -> str:
        if degraded:
            return (
                f"语义审核不可用，当前已降级为纯规则结果（共命中 {len(findings)} 处），"
                "所有内容须人工复核。"
            )
        if not findings:
            if verdict == "yellow":
                return "未检出明确违规片段，但语义复核标记存在不确定性或需结合上下文确认（文档结论：转人工复核）。"
            if exempted:
                return f"未发现违规项；已依法豁免 {len(exempted)} 处规则线索，建议放行。"
            return "未发现违规项，建议放行。"
        high_n = sum(1 for f in findings if f.severity == "high" and f.agreement != "conflict")
        review_n = sum(
            1
            for f in findings
            if not (f.severity == "high" and f.agreement != "conflict")
            and (f.severity == "medium" or f.agreement == "conflict" or f.needs_human)
        )
        low_n = len(findings) - high_n - review_n
        parts: list[str] = []
        if high_n:
            parts.append(f"{high_n} 处高危违规")
        if review_n:
            parts.append(f"{review_n} 处需人工复核")
        if low_n:
            parts.append(f"{low_n} 处低危提示")
        prefix = "发现 " + "、".join(parts)
        if exempted:
            prefix += f"；另豁免放行 {len(exempted)} 处规则线索"
        verdict_cn = {"red": "拦截", "yellow": "转人工复核", "green": "放行"}[verdict]
        return f"{prefix}（文档结论：{verdict_cn}）。"
