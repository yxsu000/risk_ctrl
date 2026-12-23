"""明镜 / Mingjing 对外数据契约与内部 Pydantic v2 Schema 定义。"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

DEFAULT_DISCLAIMER = (
    "本结果由自动化系统生成，仅供合规审核参考，不构成最终合规结论。"
    "发布决定须由人工合规官作出。"
)

Severity = Literal["high", "medium", "low"]
Tier = Literal["T1", "T2", "T3", "T4"]
DocVerdict = Literal["red", "yellow", "green"]
DetectedBy = Literal["rule", "llm"]
Agreement = Literal["both", "rule_only", "llm_only", "conflict"]

VALID_CATEGORIES: tuple[str, ...] = (
    "C1",
    "C2",
    "C2.1",
    "C2.2",
    "C2.3",
    "C2.4",
    "C2.5",
    "C2.6",
    "C2.7",
    "C2.8",
    "C2.9",
    "C2.10",
    "C2.11",
    "C2.12",
    "C5",
    "C5.1",
)


class Span(BaseModel):
    start: int = Field(ge=0)
    end: int = Field(ge=0)
    surface: str


class Clause(BaseModel):
    clause_id: str
    source_doc: str
    source_no: str
    issuer: list[str]
    effective_date: str
    hierarchy: str
    article: str
    text: str
    raw_file: str
    fetched_at: str
    fetched_url: str
    maps_to_categories: list[str] = Field(default_factory=list)
    severity_default: Severity = "medium"
    notes: str = ""


class LexiconEntry(BaseModel):
    term: str
    tier: Tier
    category: str
    severity_default: Severity
    needs_llm: bool
    source_clause_id: str
    exemption_ids: list[str] = Field(default_factory=list)


class ExemptionRule(BaseModel):
    exemption_id: str
    applies_to_category: str
    applies_to_categories: list[str] = Field(default_factory=list)
    basis: str
    source_clause_id: str
    condition: str
    pass_example: str
    block_example: str
    decision_hint: str

    def applicable_categories(self) -> set[str]:
        return (
            set(self.applies_to_categories)
            if self.applies_to_categories
            else {self.applies_to_category}
        )


class AuditRequest(BaseModel):
    request_id: str
    text: str
    source: str = "text"
    meta: dict[str, Any] = Field(default_factory=dict)


class RuleHit(BaseModel):
    term: str
    tier: Tier
    span: Span
    category: str
    severity_default: Severity
    needs_llm: bool
    source_clause_id: str
    exemption_ids: list[str] = Field(default_factory=list)
    in_negation_window: bool = False
    negation_cue: str | None = None


class LLMFinding(BaseModel):
    start: int = Field(default=0, ge=0)
    end: int = Field(default=0, ge=0)
    surface: str
    category: str
    severity: Severity
    violated_clauses: list[str] = Field(default_factory=list)
    rationale: str = ""
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)
    needs_human: bool = False


class LLMExemptionDecision(BaseModel):
    surface: str
    start: int = Field(default=0, ge=0)
    end: int = Field(default=0, ge=0)
    rule_term: str | None = None
    exemption_id: str
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)
    rationale: str = ""


class LLMReviewResponse(BaseModel):
    findings: list[LLMFinding] = Field(default_factory=list)
    exemptions: list[LLMExemptionDecision] = Field(default_factory=list)
    needs_human: bool = False
    notes: str = ""


class ClauseCitation(BaseModel):
    clause_id: str
    source_no: str
    quote: str
    url: str = ""


class RewriteSuggestion(BaseModel):
    rewritten: str
    rewrite_note: str
    rule_recheck_passed: bool
    recheck_hits: list[str] = Field(default_factory=list)


class Finding(BaseModel):
    finding_id: str
    span: Span
    category: str
    severity: Severity
    detected_by: list[DetectedBy]
    agreement: Agreement
    violated_clauses: list[ClauseCitation] = Field(default_factory=list)
    rationale: str = ""
    confidence: float = 1.0
    needs_human: bool = False
    suggestion: RewriteSuggestion | None = None


class ExemptedCandidate(BaseModel):
    rule_term: str
    tier: Tier
    span: Span
    exemption_id: str
    exemption_basis: str
    confidence: float
    rationale: str
    status: Literal["exempted"] = "exempted"


class AuditMetrics(BaseModel):
    rule_hits: int = 0
    rule_latency_ms: float = 0.0
    llm_called: bool = False
    llm_skipped_reason: str | None = None
    llm_cache_hit: bool = False
    model: str | None = None
    prompt_version_hash: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    cost_cny: float = 0.0
    llm_latency_ms: float = 0.0
    latency_ms: float = 0.0
    warnings: list[str] = Field(default_factory=list)


class AuditResult(BaseModel):
    request_id: str
    doc_verdict: DocVerdict
    summary: str
    findings: list[Finding] = Field(default_factory=list)
    exempted_candidates: list[ExemptedCandidate] = Field(default_factory=list)
    degraded: bool = False
    degraded_reason: str | None = None
    metrics: AuditMetrics = Field(default_factory=AuditMetrics)
    disclaimer: str = DEFAULT_DISCLAIMER


class FeedbackRecord(BaseModel):
    feedback_id: str = ""
    request_id: str
    finding_id: str
    surface: str = ""
    system_verdict: str
    system_category: str
    detected_by: list[str] = Field(default_factory=list)
    human_action: Literal["confirm_violation", "false_positive", "false_negative"]
    human_category: str | None = None
    human_note: str = ""
    reviewer: str = "demo"
    ts: str
