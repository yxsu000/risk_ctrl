"""轨道 A：确定性规则引擎（禁止依赖分词器切词，直接基于规范化原文串匹配）。"""

from mingjing.rules.engine import RuleEngine

__all__ = ["RuleEngine"]
