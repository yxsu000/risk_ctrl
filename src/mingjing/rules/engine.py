"""确定性规则引擎：全半角与插符归一、原文坐标回映射、长词优先去重、前向否定窗口。"""

from __future__ import annotations

import unicodedata

from mingjing.kb.regulation_kb import RegulationKB
from mingjing.schemas import LexiconEntry, RuleHit, Span

# 仅剥离常见插入干扰符，不剥离换行符以免跨段误拼
_IGNORED_SEPARATORS: frozenset[str] = frozenset(
    {
        " ",
        "\t",
        "\u3000",
        "\u200b",
        "\u200c",
        "\u200d",
        "\ufeff",
        "*",
        "·",
        "-",
        "_",
    }
)

_SENTENCE_BOUNDARIES: tuple[str, ...] = ("。", "！", "？", "；", "\n", "\r")

# 按长度降序排列的前向否定线索（不跨越句界标点）
_NEGATION_CUES: tuple[str, ...] = (
    "不得承诺",
    "不构成",
    "不保证",
    "不承诺",
    "不保本",
    "不承担",
    "非保本",
    "无保本",
    "并非",
    "不对",
    "不向",
    "不作",
    "不会",
    "不予",
    "并未",
)


def _normalize_with_map(text: str) -> tuple[str, list[int]]:
    """规范化文本（全半角 NFKC、英文字母小写、剥离插符）并保留每个字符的原文下标。"""
    norm_chars: list[str] = []
    orig_map: list[int] = []
    for idx, raw_ch in enumerate(text):
        nfkc = unicodedata.normalize("NFKC", raw_ch)
        for ch in nfkc:
            if ch in _IGNORED_SEPARATORS:
                continue
            norm_chars.append(ch.lower())
            orig_map.append(idx)
    return "".join(norm_chars), orig_map


def _normalize_term(term: str) -> str:
    norm, _ = _normalize_with_map(term)
    return norm


def _detect_negation(
    text: str,
    start: int,
    window_chars: int,
) -> tuple[bool, str | None]:
    """检查命中位置前向 window_chars 字符（不跨句界）是否存在否定极性线索。"""
    if window_chars <= 0 or start <= 0:
        return False, None
    window = text[max(0, start - window_chars) : start]
    last_boundary = -1
    for sep in _SENTENCE_BOUNDARIES:
        pos = window.rfind(sep)
        if pos > last_boundary:
            last_boundary = pos
    if last_boundary >= 0:
        window = window[last_boundary + 1 :]
    if not window:
        return False, None
    for cue in _NEGATION_CUES:
        if cue in window:
            return True, cue
    # 处理紧邻否定前缀（如“不保证”“不承诺”“非保本”“未承诺”“不得承诺”）
    stripped_window = window.rstrip()
    for prefix in ("不得", "并非", "不", "非", "未"):
        if stripped_window.endswith(prefix):
            return True, prefix
    return False, None


class RuleEngine:
    """四层禁用词库规则扫描器，严格直接匹配规范化原始字符串（不使用 jieba）。"""

    def __init__(self, kb: RegulationKB, negation_window_chars: int = 16) -> None:
        self.kb = kb
        self.negation_window_chars = negation_window_chars
        self._sorted_terms: list[tuple[str, LexiconEntry]] = []
        self.reload()

    def reload(self) -> None:
        pairs: list[tuple[str, LexiconEntry]] = []
        for entry in self.kb.all_lexicon():
            norm_term = _normalize_term(entry.term)
            if norm_term:
                pairs.append((norm_term, entry))
        # 长词优先，便于去重时保留更完整的命中词条（如“预期年化收益率”优先于“预期收益”）
        pairs.sort(key=lambda item: (-len(item[0]), item[1].tier))
        self._sorted_terms = pairs

    def scan(self, text: str) -> list[RuleHit]:
        if not text:
            return []
        norm_text, orig_map = _normalize_with_map(text)
        if not norm_text:
            return []

        kept_spans: list[tuple[int, int]] = []
        hits: list[RuleHit] = []

        for norm_term, entry in self._sorted_terms:
            search_from = 0
            term_len = len(norm_text)
            while True:
                pos = norm_text.find(norm_term, search_from)
                if pos == -1:
                    break
                end_pos = pos + len(norm_term)
                search_from = pos + 1
                if end_pos > term_len:
                    continue

                orig_start = orig_map[pos]
                orig_end = orig_map[end_pos - 1] + 1

                # 若当前区间被更长已保留命中完全包含，则去重丢弃
                if any(s <= orig_start and orig_end <= e for s, e in kept_spans):
                    continue

                in_neg, cue = _detect_negation(
                    text, orig_start, self.negation_window_chars
                )
                needs_llm = entry.needs_llm or in_neg

                kept_spans.append((orig_start, orig_end))
                hits.append(
                    RuleHit(
                        term=entry.term,
                        tier=entry.tier,
                        span=Span(
                            start=orig_start,
                            end=orig_end,
                            surface=text[orig_start:orig_end],
                        ),
                        category=entry.category,
                        severity_default=entry.severity_default,
                        needs_llm=needs_llm,
                        source_clause_id=entry.source_clause_id,
                        exemption_ids=list(entry.exemption_ids),
                        in_negation_window=in_neg,
                        negation_cue=cue,
                    )
                )

        hits.sort(key=lambda h: (h.span.start, h.span.end, h.tier))
        return hits
