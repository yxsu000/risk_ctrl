"""条款检索器抽象接口与纯 Python Okapi BM25 实现（仅在本模块内部使用 jieba）。"""

from __future__ import annotations

import math
import re
from abc import ABC, abstractmethod
from collections import Counter

import jieba

from mingjing.kb.regulation_kb import RegulationKB
from mingjing.schemas import Clause, ExemptionRule, RuleHit

_PUNCT_OR_SPACE_RE = re.compile(r"^[\s\W_]+$", re.UNICODE)
_STOPWORDS: frozenset[str] = frozenset(
    {
        "的",
        "了",
        "和",
        "与",
        "或",
        "及",
        "等",
        "在",
        "是",
        "为",
        "对",
        "以",
        "于",
        "向",
        "由",
        "将",
        "被",
        "而",
        "且",
        "但",
        "不",
        "不得",
        "应当",
        "可以",
        "包括",
        "相关",
        "情形",
        "行为",
        "规定",
        "条款",
        "本",
        "该",
        "其",
        "之",
        "一",
        "二",
        "三",
        "四",
        "五",
        "六",
        "七",
        "八",
        "九",
        "十",
    }
)

# 隐性违规短句与条文词元重叠度低时，兜底补齐的高频核心合规条款顺序
_CORE_FALLBACK_CLAUSE_IDS: tuple[str, ...] = (
    "ADLAW-25-1",
    "YF2019-316-3-5",
    "PRIV-REG-6-4",
    "AMAC-RAISE-24",
    "PRIV-TEMP-15",
    "PRIV-REG-6-3",
    "ADLAW-28-1",
    "YF2019-316-3-4",
)


def _tokenize_for_bm25(text: str) -> list[str]:
    tokens: list[str] = []
    for tok in jieba.lcut(text):
        cleaned = tok.strip().lower()
        if not cleaned:
            continue
        if _PUNCT_OR_SPACE_RE.match(cleaned):
            continue
        if cleaned in _STOPWORDS:
            continue
        if len(cleaned) == 1 and not cleaned.isalnum():
            continue
        tokens.append(cleaned)
    return tokens


class Retriever(ABC):
    """条款检索器统一接口，便于后续在 BM25 与其他实现间切换。"""

    @abstractmethod
    def retrieve(
        self,
        text: str,
        rule_hits: list[RuleHit] | None = None,
        top_k: int = 8,
    ) -> list[Clause]:
        raise NotImplementedError


class BM25Retriever(Retriever):
    """基于 Okapi BM25（k1=1.5, b=0.75）与规则线索优先置顶的可解释检索器。"""

    def __init__(self, kb: RegulationKB, k1: float = 1.5, b: float = 0.75) -> None:
        self.kb = kb
        self.k1 = k1
        self.b = b
        self._clauses: list[Clause] = []
        self._doc_tfs: list[Counter[str]] = []
        self._doc_lens: list[int] = []
        self._avgdl: float = 0.0
        self._idf: dict[str, float] = {}
        self.rebuild_index()

    def rebuild_index(self) -> None:
        clauses = self.kb.all_clauses()
        doc_tfs: list[Counter[str]] = []
        doc_lens: list[int] = []
        df: Counter[str] = Counter()

        for clause in clauses:
            combined = " ".join(
                [
                    clause.source_doc,
                    clause.article,
                    clause.text,
                    " ".join(clause.maps_to_categories),
                    clause.notes,
                ]
            )
            tokens = _tokenize_for_bm25(combined)
            tf = Counter(tokens)
            doc_tfs.append(tf)
            doc_lens.append(len(tokens))
            for term in tf:
                df[term] += 1

        n_docs = len(clauses)
        avgdl = (sum(doc_lens) / n_docs) if n_docs > 0 else 0.0
        idf = {
            term: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

        self._clauses = clauses
        self._doc_tfs = doc_tfs
        self._doc_lens = doc_lens
        self._avgdl = avgdl
        self._idf = idf

    def _score_doc(self, query_tokens: list[str], idx: int) -> float:
        if not query_tokens or self._avgdl <= 0.0:
            return 0.0
        tf = self._doc_tfs[idx]
        doc_len = self._doc_lens[idx]
        score = 0.0
        for token in query_tokens:
            freq = tf.get(token, 0)
            if freq == 0:
                continue
            idf = self._idf.get(token, 0.0)
            denom = freq + self.k1 * (1.0 - self.b + self.b * (doc_len / self._avgdl))
            score += idf * (freq * (self.k1 + 1.0)) / denom
        return score

    def retrieve(
        self,
        text: str,
        rule_hits: list[RuleHit] | None = None,
        top_k: int = 8,
    ) -> list[Clause]:
        if top_k <= 0:
            return []
        if len(self._clauses) != len(self.kb.all_clauses()):
            self.rebuild_index()

        selected: list[Clause] = []
        seen: set[str] = set()

        def _push(clause_id: str) -> None:
            if len(selected) >= top_k or clause_id in seen:
                return
            clause = self.kb.get_clause(clause_id)
            if clause is not None:
                seen.add(clause_id)
                selected.append(clause)

        # 1. 规则命中直接关联的源条款与豁免依据条款置顶
        for hit in rule_hits or []:
            _push(hit.source_clause_id)
            for ex_id in hit.exemption_ids:
                ex = self.kb.get_exemption(ex_id)
                if ex is not None:
                    _push(ex.source_clause_id)

        # 2. BM25 相似度打分补齐
        query_tokens = _tokenize_for_bm25(text)
        scored: list[tuple[float, int, str]] = []
        for idx, clause in enumerate(self._clauses):
            if clause.clause_id in seen:
                continue
            score = self._score_doc(query_tokens, idx)
            if score > 0.0:
                scored.append((score, -idx, clause.clause_id))
        scored.sort(reverse=True)
        for _, _, clause_id in scored:
            _push(clause_id)
            if len(selected) >= top_k:
                break

        # 3. 若短句/隐性违规词元重叠度不足，用核心高风险条款兜底补足
        if len(selected) < top_k:
            for clause_id in _CORE_FALLBACK_CLAUSE_IDS:
                _push(clause_id)
                if len(selected) >= top_k:
                    break

        return selected[:top_k]


def select_exemptions(
    kb: RegulationKB,
    rule_hits: list[RuleHit],
    clauses: list[Clause],
) -> list[ExemptionRule]:
    """按规则线索与条款类别相关性排序选取豁免规则。"""
    all_exemptions = kb.all_exemptions()
    if not all_exemptions:
        return []

    ordered: list[ExemptionRule] = []
    seen: set[str] = set()

    def _add(ex_id: str) -> None:
        if ex_id in seen:
            return
        ex = kb.get_exemption(ex_id)
        if ex is not None:
            seen.add(ex_id)
            ordered.append(ex)

    # 1. 规则命中显式绑定的豁免
    for hit in rule_hits:
        for ex_id in hit.exemption_ids:
            _add(ex_id)

    # 2. 与检索条款映射类别相交的豁免
    clause_cats: set[str] = set()
    clause_majors: set[str] = set()
    for clause in clauses:
        for cat in clause.maps_to_categories:
            clause_cats.add(cat)
            clause_majors.add(cat.split(".")[0])

    for ex in all_exemptions:
        ex_cats = ex.applicable_categories()
        ex_majors = {c.split(".")[0] for c in ex_cats}
        if (ex_cats & clause_cats) or (ex_majors & clause_majors):
            _add(ex.exemption_id)

    # 3. 当豁免规则总数 <= 12（MVP 阶段仅 6 条）时，按优先级保留全部以覆盖无规则命中边界样本
    if len(all_exemptions) <= 12:
        for ex in all_exemptions:
            _add(ex.exemption_id)

    return ordered
