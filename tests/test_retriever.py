"""知识库加载与 BM25 条款检索器单元测试。"""

from mingjing.kb.regulation_kb import RegulationKB
from mingjing.kb.retriever import BM25Retriever, select_exemptions
from mingjing.rules.engine import RuleEngine


def test_kb_loads_frozen_p1_assets_and_reloads() -> None:
    kb = RegulationKB("data/regulations")
    assert len(kb.all_clauses()) == 19
    assert len(kb.all_lexicon()) == 38
    assert len(kb.all_exemptions()) == 7
    assert kb.get_clause("ADLAW-9-3") is not None
    assert kb.get_exemption("EX-FIN-COND-1") is not None
    assert kb.get_exemption("EX-FIN-TERM-1") is not None
    kb.reload()
    assert len(kb.all_clauses()) == 19


def test_bm25_prioritizes_rule_clauses_and_selects_exemptions() -> None:
    kb = RegulationKB("data/regulations")
    engine = RuleEngine(kb)
    retriever = BM25Retriever(kb)

    text = "致力于做值得各方长期托付的世界级综合性资产管理公司。"
    rule_hits = engine.scan(text)
    assert any(h.term == "世界级" for h in rule_hits)

    clauses = retriever.retrieve(text, rule_hits=rule_hits, top_k=5)
    assert len(clauses) == 5
    clause_ids = [c.clause_id for c in clauses]
    assert clause_ids[0] == "ADLAW-9-3"
    assert "ADGUIDE-2023-5" in clause_ids

    exemptions = select_exemptions(kb, rule_hits=rule_hits, clauses=clauses)
    ex_ids = [e.exemption_id for e in exemptions]
    assert "EX-ADLAW-9-3-2" in ex_ids
    assert "EX-FIN-COND-1" in ex_ids
