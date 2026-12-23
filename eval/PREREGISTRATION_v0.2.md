# 明镜 / Mingjing MVP 评测预注册文档（PREREGISTRATION v0.2）

> **预注册日期**：2026-12-23  
> **冻结状态**：本文件在运行任何 v0.2 模型API实验前冻结。实验启动后，**禁止**回溯修改样本标签、指标定义、代价权重或通过阈值。历史基线快照已以 git tag `eval-v0.1` 永久留痕。

---

## 1. 相对 `eval-v0.1` 的合法变更审计声明

| 变更项 | 具体内容 | 是否修改评测样本 |
| :--- | :--- | :---: |
| **评测数据集** | 继续使用冻结的 [eval_v0.1.jsonl](file:///Users/suooo/Documents/risk_ctrl/data/eval/eval_v0.1.jsonl)（40 条，35 个违规 span：`high=27, medium=8`），SHA-256 保持 `a6ce4d1989bd908e9f9be3282741c7af555787470e49ae609906d40b4ae226ec` | **否（原封不动）** |
| **彻底去泄露** | 重写 [exemptions.jsonl](file:///Users/suooo/Documents/risk_ctrl/data/regulations/exemptions.jsonl) 中与 `EVAL-0020` / `EVAL-0035` / `EVAL-0038` 重合的例句与案号绑定；新增第 7 条通用行业名词豁免 `EX-FIN-TERM-1`；单元测试强制校验渲染后的完整 Prompt（含全部 7 条豁免）与 40 条样本无任何 `len >= 8` 连续子串重叠 | 否 |
| **引擎通用缺陷修复** | ① 修复 `RiskAggregator._build_summary` 计数不互斥导致的 `-1 处低危提示`；② 增加 `_match_exemption` 显式 `applies_to_categories` 兼容性硬校验；③ 增加同区间（`IoU >= 0.85`）重复 finding 合并；④ `[规则轨线索]` 移除 `[start, end]` 坐标锚点；⑤ 修复短文本无规则命中误跳过 LLM 隐患并透传 `llm_latency_ms` | 否 |
| **评测矩阵与口径升级** | 新增 **`E3`（LLM + BM25 + 白名单 + 豁免，关闭规则轨）** 形成 5 组消融；新增去 `C1` 纯文本可判定子集、95% Bootstrap CI、E4 误报归因拆解、E2 引用“库外率 + 人工分类核验”拆解、离线置信度阈值扫描 | 否 |

---

## 2. 5 组消融实验矩阵

| 编号 | 方案定义 | 规则轨 | BM25+白名单 | LLM | 豁免规则 | 验证目标 |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`E0`** | 纯规则基线 | ✅ | ❌ | ❌ | ❌ | 量化纯词库漏报与误报下界 |
| **`E2`** | 纯大模型零样本 | ❌ | ❌ | ✅ | ❌（关闭白名单） | 验证裸调 LLM 的召回上限与引用规范性问题 |
| **`E3`** | **纯 LLM + BM25 + 白名单 + 豁免（新增）** | ❌ | ✅ | ✅ | ✅ | **正面隔离“RAG+白名单+豁免”与“规则轨”的各自净贡献** |
| **`E4`** | 双轨无豁免层 | ✅ | ✅ | ✅ | ❌ | 观察无豁免通道时的误报构成（**拆分披露 LLM 原始误报 vs 聚合器冲突降级**） |
| **`E6`** | **完整双轨混合架构** | ✅ | ✅ | ✅ | ✅ | 最终方案（默认 `short_text_limit=0`，全量走 LLM 语义复核） |

---

## 3. 指标定义与双口径报告规范

### 3.1 主口径（40 条全集）与辅口径（纯文本可判定子集）
- **主口径（40 条全集，35 spans / 27 high）**：`primary_major_class`（`IoU >= 0.5` 且主大类一致）
  - **高危召回率（`HSR`）** = `TP_high / 27`
  - **业务非对称代价（`Cost`）** = `10 × FN_high + 3 × FN_medium + 1 × FN_low + 1 × FP`（同步扫描 `α ∈ {5, 10, 15, 20}`）
- **辅助对照口径（`text_only_excluding_c1`）**：排除 2 个依赖外部主体牌照库的 `C1` span（`EVAL-0016-S1`、`EVAL-0021-S1`）后按 33 spans / 25 high 统计 `HSR`、`Cost`、`Precision / Recall / F1`（保留全部预测 span，不隐匿 FP）。
- **三档匹配透明披露**：同步输出 `position_only`、`primary_major_class`、`strict_subcategory`。

### 3.2 文档级判定口径说明
- 明确采用 **`doc_verdict != "green"`**（即 `red` 拦截 或 `yellow` 转人工复核）视为文档级检出/拦住。
- 报告中必须同时列出违规样本（24 条）与合规样本（16 条）各自的 **`red / yellow / green` 分布计数**，不将 `yellow` 与 `red` 混为一谈。
- 针对合规误报，必须拆分 **`llm_raw_compliant_fp`**（LLM 本身输出违规 finding）与 **`conflict_only_compliant_fp`**（LLM 未报违规，由聚合器冲突降级规则强制转 `yellow`）。

### 3.3 统计不确定性与引用规范性
- **95% Bootstrap 置信区间**：固定随机种子 `seed=42`，对 40 条样本有放回重采样 **`B=2000`** 次，为 `HSR`、`Cost`、`F1`、`doc_accuracy`、`FPR_all` 报告 95% CI（`[p2.5, p97.5]`）。
- **E2 引用拆解**：自动统计 `out_of_kb_citation_rate`（未命中 `clauses.jsonl` 的比例），并在评测报告中对 E2 全部引用逐条人工核验分为四类：① 误填类别码、② 编造/不存在法规名、③ 真实法规但条文错引、④ 真实法规（含已废止标注）。

### 3.4 性能、延迟与阈值扫描
- 同时记录 **`api_latency_p50_ms / api_latency_p95_ms`**（基于缓存持久化的 `llm_latency_ms` 真实 API 耗时）与墙钟重放耗时 `latency_p50_ms / latency_p95_ms`。
- 统计纯规则层 **T1 硬红线单轨覆盖样本占比**（回答“为何当前评测刻意关闭短文本短路”）。
- 基于 `E6` 保存的预测结果，离线零成本扫描 `llm_confidence_threshold ∈ {0.50, 0.60, 0.70, 0.80}` 与 `exemption_confidence_threshold ∈ {0.60, 0.70, 0.75, 0.85, 0.90}`。

---

## 4. 升级后的通过阈值与诚实承诺

1. **`E6 vs E0`（相对纯规则基线）**：
   - `Cost` 下降 **≥ 25%**
   - `FPR_all`（16 条合规）下降 **≥ 20.0 pp**
   - `HSR` **≥ `E0`**
2. **`E6 vs E3`（正面硬刚纯 LLM + BM25 + 白名单 + 豁免）**：
   - 在主表、去 `C1` 子集与 95% CI 上直接报告 `HSR`、`Cost`、`FPR_all`、`FPR_adv`、`CiteAcc` 差值与 `api_latency` / 单篇估算成本对比。
   - **如实承诺**：若在 40 条短片段上 `E6` 未能显著超越 `E3`（或 95% CI 大面积重叠），报告必须如实记录“无统计显著优势 / 输于 E3”及具体根因（如规则短词仍引发边界切分干扰），**严禁**事后调整阈值、增删样本或隐藏不利结果。

---

## 5. 可复现性要求
- 固定 `temperature=0.0`、`max_tokens=1536`；记录 `configured_model`、`api_returned_models`、`prompt_version_hash`、`dataset_sha256`、`git_commit`。
- 输出独立落盘至 `eval/results/v0.2/`（不覆盖 v0.1 原始结果）。
- 连跑两次 `bash eval/run_all.sh`，第二次须验证 `E2/E3/E4/E6` 全部 **`cache=40/40`** 且指标、`api_latency_p50/p95_ms` 完全一致。
