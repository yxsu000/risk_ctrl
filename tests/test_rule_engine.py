"""规则引擎单元测试：长词优先、插符归一、坐标回映射与否定窗口。"""

from mingjing.kb.regulation_kb import RegulationKB
from mingjing.rules.engine import RuleEngine


def _engine() -> RuleEngine:
    return RuleEngine(RegulationKB("data/regulations"), negation_window_chars=16)


def test_full_phrase_no_jieba_split() -> None:
    engine = _engine()
    text = "本产品预期年化收益率8%"
    hits = engine.scan(text)
    assert len(hits) == 1
    assert hits[0].term == "预期年化收益率"
    assert hits[0].tier == "T1"
    assert hits[0].needs_llm is False
    assert hits[0].span.surface == "预期年化收益率"
    assert text[hits[0].span.start : hits[0].span.end] == "预期年化收益率"


def test_separator_stripping_and_fullwidth_normalization() -> None:
    engine = _engine()
    text = "稳妥保*本，做到零 风险与保　本承诺"
    hits = engine.scan(text)
    surfaces = [h.span.surface for h in hits]
    assert "保*本" in surfaces
    assert "零 风险" in surfaces
    assert "保\u3000本" in surfaces
    for h in hits:
        assert text[h.span.start : h.span.end] == h.span.surface


def test_longest_match_dedup() -> None:
    engine = _engine()
    text = "产品1:保本保收益型基金8%-12%"
    hits = engine.scan(text)
    terms = [h.term for h in hits]
    assert "保本保收益" in terms
    assert "保本" not in terms


def test_negation_window_and_sentence_boundary() -> None:
    engine = _engine()
    # EVAL-0008 中“非保本”应翻转 needs_llm=True
    neg_text = "产品3:非保本分成型基金-20%-80%"
    neg_hits = engine.scan(neg_text)
    assert len(neg_hits) == 1
    assert neg_hits[0].term == "保本"
    assert neg_hits[0].in_negation_window is True
    assert neg_hits[0].needs_llm is True

    # 否定式风险提示句
    risk_text = "基金管理人不保证本基金一定盈利，也不保证最低收益。"
    risk_hits = engine.scan(risk_text)
    assert risk_hits
    assert all(h.in_negation_window is True and h.needs_llm is True for h in risk_hits)

    # 跨句号不应触发前向否定窗口
    cross_text = "本说明不构成承诺。保本收益产品热销中"
    cross_hits = engine.scan(cross_text)
    t1_hits = [h for h in cross_hits if h.term == "保本"]
    assert len(t1_hits) == 1
    assert t1_hits[0].in_negation_window is False
    assert t1_hits[0].needs_llm is False
