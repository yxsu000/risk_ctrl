"""五段式可消融合规审核提示词与改写提示词模板（Jinja2）。"""

from __future__ import annotations

import hashlib

from jinja2 import Template

from mingjing.schemas import Clause, ClauseCitation, ExemptionRule, RuleHit, Span

_REVIEW_SYSTEM_TEMPLATE_SRC = """[角色与任务]
你是金融机构的资深合规审核专家。请依据中国金融营销宣传相关法律法规，对[待审文案]进行逐句合规审查，识别违规风险片段（span）并判断是否存在法定豁免或合规风险揭示情形。

违规分类体系（仅限以下类别）：
- C1：非法或超范围开展金融营销宣传（无资质主体宣传金融业务、面向不特定对象公开推介私募等）
- C2.1：明示或暗示保本保收益、承诺投资本金不受损失、承诺最低收益、刚性兑付或稳赚获利
- C2.2：夸大或片面宣传（夸张描述能力、业绩或市场把握度）
- C2.3：虚假或误导性陈述（与事实不符的产品条件、额度期限、资质或误导性数据）
- C2.4：未准确完整引用数据/统计资料或隐瞒限制条件
- C2.5：预测或承诺未来收益/涨幅/预期收益率/目标收益率/基准收益率
- C2.6：偷换概念、不当类比或隐去关键假设
- C2.7：违反《广告法》的绝对化用语（国家级、最高级、最佳、唯一、第一、首家、世界级、顶级等）
- C2.8：淡化投资风险（安全、零风险、无风险、高收益、本金无忧、收益有保障等误导性风险判断用语）
- C2.9：片面强调集中营销时间限制（欲购从速、申购良机等）
- C2.10：片面节选过往业绩（少于6个月等）
- C2.11：不具有可比性/公平性/权威性的不当业绩比较或排名表述
- C2.12：利用学术机构、行业协会、专业人士、知名专家或受益者名义作推荐、证明或背书
- C5.1：未显著披露风险提示、限制条件或广告可识别性不足

严重程度（severity）标准：
- high：明确红线（C1 无资质、C2.1 保本保收益/刚兑、C2.3 虚假宣传、C2.5 收益预测/预期收益率、C2.8 零风险/无风险/高收益/安全性高、C2.12 专家推荐背书等）
- medium：语境相关风险（C2.2 一般性夸大、C2.7 绝对化用语、C2.9 营销施压、C2.11 不当业绩排名比较等）
- low：轻微披露或表述瑕疵（如 C5.1 提示不够醒目）"""

_REVIEW_USER_TEMPLATE_SRC = """{% if clauses %}
[法规上下文]
以下为检索到的相关法规条款。每一条 finding 的 violated_clauses 必须且只能引用下面给出的 clause_id，禁止编造不存在的条款 ID：
{% for c in clauses %}- {{ c.clause_id }} | 《{{ c.source_doc }}》（{{ c.source_no }}）{{ c.article }}：{{ c.text }}
{% endfor %}
{% endif %}{% if enable_exemptions and exemptions %}
[豁免规则]
判定违规前必须核查是否满足以下法定豁免或否定极性规则。若某条词库线索或潜在敏感表达满足豁免条件，请不要放入 findings，而应在 exemptions 列表中输出对应的 exemption_id、confidence（0~1）与理由：
{% for ex in exemptions %}- {{ ex.exemption_id }}（适用类别 {{ ex.applicable_categories() | sort | join(' / ') }}）：{{ ex.condition }}
  判定提示：{{ ex.decision_hint }}
  正例（应放行）：{{ ex.pass_example }}
  反例（应拦截）：{{ ex.block_example }}
{% endfor %}
{% endif %}{% if rule_hits %}
[规则轨线索]
以下为确定性词库初筛命中的线索词（仅作语义关注提醒，不包含位置约束）；你可以确认违规并标注包含线索词在内的完整违规语义短语，也可以结合上下文与豁免规则推翻（若启用豁免规则，请对每条应放行的规则线索在 exemptions 中显式说明依据与适用类别）：
{% for h in rule_hits %}- 线索词「{{ h.term }}」 | 层级 {{ h.tier }} | 参考条款 {{ h.source_clause_id }} | 处于否定窗口={{ h.in_negation_window }}{% if h.negation_cue %}（线索：{{ h.negation_cue }}）{% endif %}
{% endfor %}
{% endif %}
[输出契约]
严格输出合法 JSON 对象（不要输出任何 Markdown 代码块或多余文字），结构如下：
{
  "findings": [
    {
      "start": 0,
      "end": 10,
      "surface": "必须是待审文案中的连续逐字子串",
      "category": "如 C2.1 / C2.5 / C2.7 / C2.8 / C1",
      "severity": "high | medium | low",
      "violated_clauses": ["clause_id"],
      "rationale": "简洁说明为何违规",
      "confidence": 0.9,
      "needs_human": false
    }
  ],
  "exemptions": [
    {
      "surface": "被豁免的原文片段或命中词",
      "start": 0,
      "end": 4,
      "rule_term": "对应的规则命中词（无规则词可填 null）",
      "exemption_id": "EX-...",
      "confidence": 0.9,
      "rationale": "简洁说明满足哪项豁免条件"
    }
  ],
  "needs_human": false,
  "notes": ""
}

硬性要求：
1. surface 必须是[待审文案]中连续逐字出现的原文片段，不得改写或拼接；start 与 end 为 0-based Python 字符串切片下标。必须以完整的违规语义短语或独立分句为单位标注 surface（包含关键修饰语、数值与主宾语边界），严禁围绕单个[规则轨线索]触发词截断或劈开复合违规短语（如含收益率区间的完整产品描述、主谓宾完整的承诺句必须作为单一连续 span 输出）；同一违规片段只输出最核心的 1 个主类别，不要对完全相同的原文区间重复输出多条 finding。
2. 不得漏报无敏感关键词的隐性收益承诺、价格/涨幅预测、虚假贷款/资质条件或变相刚性兑付表达。
3. 不要对正常公司介绍、客观历史事实陈述、规范投顾/基金风险揭示声明过度误报。
4. {% if clauses %}violated_clauses 只能填写[法规上下文]中出现的 clause_id；若确实没有合适条款，设 needs_human=true。{% else %}若你认为违规，可在 violated_clauses 中填写你知晓的法规条款标识或留空；不得捏造文案中不存在的违规片段。{% endif %}
5. {% if enable_exemptions %}对于[规则轨线索]中每条命中，要么在 findings 中确认违规，要么在 exemptions 中给出[豁免规则]里适用类别匹配且符合条件的 exemption_id、confidence 与简洁理由，禁止跨类别套用豁免规则，不得遗漏处置。{% else %}本次未开启豁免规则放行，请仅依据是否构成违规输出 findings，exemptions 留空 []。{% endif %}
6. 若文本完全合规且无违规片段，findings 返回 []。

[待审文案]
{{ text }}"""

_REWRITE_SYSTEM_TEMPLATE_SRC = """你是金融机构的合规文案改写专家。请根据违规片段和相关法规条款，将违规表达改写为合规、中性、保留原营销或沟通意图且带有必要风险提示的表达，禁止简单删空。
严格输出合法 JSON 对象：
{"rewritten": "改写后的合规完整文案", "rewrite_note": "说明修改了什么以及合规依据"}"""

_REWRITE_USER_TEMPLATE_SRC = """[原始文案]
{{ text }}

[违规片段]
「{{ span.surface }}」（区间 [{{ span.start }}, {{ span.end }}]，类别 {{ category }}）

[违规原因]
{{ rationale }}

{% if clauses %}[相关法规条款]
{% for c in clauses %}- {{ c.clause_id }}（{{ c.source_no }}）：{{ c.quote }}
{% endfor %}{% endif %}

要求：
1. 必须彻底移除保本、保收益、零风险、无风险、预期收益率、绝对化宣称、虚假承诺等禁止用语；
2. 保留原句合理的业务沟通意图（如介绍产品策略、服务理念或历史定位），并按需补充“投资有风险、历史业绩不代表未来表现”等中性提示；
3. 仅输出 JSON 对象 {"rewritten": "...", "rewrite_note": "..."}。"""

_REVIEW_SYSTEM_TEMPLATE = Template(_REVIEW_SYSTEM_TEMPLATE_SRC)
_REVIEW_USER_TEMPLATE = Template(_REVIEW_USER_TEMPLATE_SRC)
_REWRITE_SYSTEM_TEMPLATE = Template(_REWRITE_SYSTEM_TEMPLATE_SRC)
_REWRITE_USER_TEMPLATE = Template(_REWRITE_USER_TEMPLATE_SRC)


def compute_prompt_version_hash() -> str:
    combined = "\n---\n".join(
        [
            _REVIEW_SYSTEM_TEMPLATE_SRC,
            _REVIEW_USER_TEMPLATE_SRC,
            _REWRITE_SYSTEM_TEMPLATE_SRC,
            _REWRITE_USER_TEMPLATE_SRC,
        ]
    )
    return hashlib.sha256(combined.encode("utf-8")).hexdigest()[:12]


PROMPT_VERSION_HASH: str = compute_prompt_version_hash()


def render_review_prompt(
    text: str,
    clauses: list[Clause],
    exemptions: list[ExemptionRule],
    rule_hits: list[RuleHit],
    enable_exemptions: bool,
) -> list[dict[str, str]]:
    system_msg = _REVIEW_SYSTEM_TEMPLATE.render().strip()
    user_msg = _REVIEW_USER_TEMPLATE.render(
        text=text,
        clauses=clauses,
        exemptions=exemptions,
        rule_hits=rule_hits,
        enable_exemptions=enable_exemptions,
    ).strip()
    return [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_msg},
    ]


def render_rewrite_prompt(
    text: str,
    span: Span,
    category: str,
    rationale: str,
    clauses: list[ClauseCitation],
) -> list[dict[str, str]]:
    system_msg = _REWRITE_SYSTEM_TEMPLATE.render().strip()
    user_msg = _REWRITE_USER_TEMPLATE.render(
        text=text,
        span=span,
        category=category,
        rationale=rationale,
        clauses=clauses,
    ).strip()
    return [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_msg},
    ]
