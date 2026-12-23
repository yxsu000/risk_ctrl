"""法规条款库、四层禁用词库与豁免规则库加载器（支持热加载）。"""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from mingjing.config import resolve_project_path
from mingjing.schemas import Clause, ExemptionRule, LexiconEntry


class RegulationKB:
    """加载并索引 clauses.jsonl、lexicon.yaml 与 exemptions.jsonl。"""

    def __init__(self, data_dir: str | Path = "data/regulations") -> None:
        self.data_dir = resolve_project_path(data_dir)
        self.clauses_by_id: dict[str, Clause] = {}
        self.exemptions_by_id: dict[str, ExemptionRule] = {}
        self.lexicon_entries: list[LexiconEntry] = []
        self._clauses_list: list[Clause] = []
        self._exemptions_list: list[ExemptionRule] = []
        self.reload()

    def reload(self) -> None:
        clauses_path = self.data_dir / "clauses.jsonl"
        lexicon_path = self.data_dir / "lexicon.yaml"
        exemptions_path = self.data_dir / "exemptions.jsonl"

        clauses_by_id: dict[str, Clause] = {}
        clauses_list: list[Clause] = []
        with clauses_path.open("r", encoding="utf-8") as fh:
            for line_no, raw_line in enumerate(fh, start=1):
                line = raw_line.strip()
                if not line:
                    continue
                clause = Clause.model_validate(json.loads(line))
                if clause.clause_id in clauses_by_id:
                    raise ValueError(
                        f"clauses.jsonl 第 {line_no} 行存在重复 clause_id: {clause.clause_id}"
                    )
                clauses_by_id[clause.clause_id] = clause
                clauses_list.append(clause)

        lexicon_raw = yaml.safe_load(lexicon_path.read_text(encoding="utf-8")) or {}
        tiers_dict = lexicon_raw.get("tiers", {})
        if not isinstance(tiers_dict, dict):
            raise ValueError(f"lexicon.yaml 的 tiers 字段必须为映射对象: {lexicon_path}")

        lexicon_entries: list[LexiconEntry] = []
        for tier_name in ("T1", "T2", "T3", "T4"):
            items = tiers_dict.get(tier_name, []) or []
            for item in items:
                entry = LexiconEntry.model_validate(item)
                if entry.source_clause_id not in clauses_by_id:
                    raise ValueError(
                        f"词条 {entry.term!r} 引用的 source_clause_id 不存在: "
                        f"{entry.source_clause_id}"
                    )
                lexicon_entries.append(entry)

        exemptions_by_id: dict[str, ExemptionRule] = {}
        exemptions_list: list[ExemptionRule] = []
        with exemptions_path.open("r", encoding="utf-8") as fh:
            for line_no, raw_line in enumerate(fh, start=1):
                line = raw_line.strip()
                if not line:
                    continue
                exemption = ExemptionRule.model_validate(json.loads(line))
                if exemption.exemption_id in exemptions_by_id:
                    raise ValueError(
                        f"exemptions.jsonl 第 {line_no} 行存在重复 exemption_id: "
                        f"{exemption.exemption_id}"
                    )
                if exemption.source_clause_id not in clauses_by_id:
                    raise ValueError(
                        f"豁免规则 {exemption.exemption_id} 引用的 source_clause_id 不存在: "
                        f"{exemption.source_clause_id}"
                    )
                exemptions_by_id[exemption.exemption_id] = exemption
                exemptions_list.append(exemption)

        self.clauses_by_id = clauses_by_id
        self._clauses_list = clauses_list
        self.lexicon_entries = lexicon_entries
        self.exemptions_by_id = exemptions_by_id
        self._exemptions_list = exemptions_list

    def get_clause(self, clause_id: str) -> Clause | None:
        return self.clauses_by_id.get(clause_id)

    def get_exemption(self, exemption_id: str) -> ExemptionRule | None:
        return self.exemptions_by_id.get(exemption_id)

    def all_clauses(self) -> list[Clause]:
        return list(self._clauses_list)

    def all_exemptions(self) -> list[ExemptionRule]:
        return list(self._exemptions_list)

    def all_lexicon(self) -> list[LexiconEntry]:
        return list(self.lexicon_entries)

    def search_by_categories(self, categories: list[str]) -> list[Clause]:
        if not categories:
            return []
        cat_set = set(categories)
        matched: list[Clause] = []
        for clause in self._clauses_list:
            clause_cats = set(clause.maps_to_categories)
            if clause_cats & cat_set:
                matched.append(clause)
                continue
            major_cats = {c.split(".")[0] for c in clause_cats}
            if any(c.split(".")[0] in major_cats for c in cat_set):
                matched.append(clause)
        return matched

    def lexicon(self, category: str | None = None) -> list[LexiconEntry]:
        if category is None:
            return list(self.lexicon_entries)
        return [
            entry
            for entry in self.lexicon_entries
            if entry.category == category or entry.category.startswith(f"{category}.")
        ]
