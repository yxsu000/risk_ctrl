# 明镜 / Mingjing — 金融营销内容合规审核系统

> **运行环境提醒**：`conda activate risk_ctrl`（Python 3.12.15）  
> **免责声明**：本项目为学习性质的 B 端产品与工程原型，所有审核结果仅供参考，不构成法律意见或最终合规结论，发布决定须由人工合规官作出。

明镜（`mingjing`）是一套面向 B 端合规专员的**确定性双轨金融营销内容合规审核流水线**，核心解决三大问题：纯关键词规则在法定豁免语境下误报极高、隐性违规无法靠词表覆盖、裸调大模型会产生无依据法条引用。

---

## 1. 架构总览

```text
待审文案 (粘贴 / txt / md)
   │
   ▼
ContentAdapter
   ├── 轨道 A：RuleEngine（四层词库 T1–T4、全半角/插符归一、前向否定窗口）
   └── 轨道 B：BM25Retriever（可解释条款检索） + LLMReviewer（结构化复核 + 白名单硬拦截）
                  │
                  ▼
           RiskAggregator（豁免类别兼容校验 / 同区间去重 / 冲突降级三级分档）
                  │
        ┌─────────┼─────────┐
        ▼         ▼         ▼
     红/黄/绿   Auto-Fix  HITL 纠偏队列
     高亮溯源   二次复检  + MD/JSON 报告导出
```

- **设计克制**：采用朴素的顺序门面编排 `AuditOrchestrator`，不引入多智能体编排框架或多模态 OCR/ASR 模块；所有规则词条与法规条文均外置为 JSONL/YAML 并可热加载。
- **防幻觉硬约束**：条款引用均经 `clauses.jsonl` 白名单后置校验；豁免放行均校验 `exemption_id` 与适用类别 `applicable_categories()`；任何 API 异常、冲突或低置信均收敛至 **`yellow`（人工复核）**，绝不收敛至 `green`。

---

## 2. 快速开始（30 秒演示）

### 2.1 安装环境
```bash
conda create -n risk_ctrl python=3.12
conda activate risk_ctrl
pip install -r requirements.txt
pip install -e . --no-build-isolation
```

### 2.2 配置密钥（绝不入库）
```bash
cp .env.example .env
# 在 .env 中填入你的 OpenAI 兼容端点凭据（默认 DeepSeek）
```

### 2.3 启动 Streamlit 合规专员工作台
```bash
streamlit run app/streamlit_app.py
```
界面提供 **3 个 Tab**：`合规审核工作台`（内置 4 条典型演示案例、原文高亮、条款出处展开、豁免审计栏、按需 Auto-Fix 改写含二次规则复检、MD/JSON 报告导出）、`纠偏队列（HITL）` 与 `评测概览（v0.2）`。

### 2.4 CLI 单次审核
```bash
python -m mingjing.cli --text "本基金致力于做世界级资产管理公司，不保证最低收益。"
python -m mingjing.cli --text "产品保本保收益，年化12%" --rewrite --json
```

---

## 3. MVP v0.2 评测结果（40 条冻结集，零泄露版）

绑定预注册：[PREREGISTRATION_v0.2.md](eval/PREREGISTRATION_v0.2.md)｜完整报告：[mvp_v0.2_report.md](docs/eval-report/mvp_v0.2_report.md)｜原始数据：[metrics.json](eval/results/v0.2/metrics.json)（历史快照已保留于 git tag `eval-v0.1`）。

| 实验 | 方案 | HSR (主口径) | HSR (去 C1) | Cost | F1 | DocAcc | FPR_all (16) | FPR_adv (6) | CiteAcc | OutKB | API p50 / p95 (ms) | 单篇估算成本 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`E0`** | 纯规则基线 | `0.1111` | `0.1200` | `278` | `0.1875` | `0.5500` | `0.3750` | `0.8333` | `1.0000` | `0.0000` | `0.0 / 0.0` | `¥0.00000` |
| **`E2`** | 纯 LLM 零样本 | `0.8519` | `0.9200` | `59` | `0.7533` | `0.9000` | `0.1875` | `0.5000` | `0.0000` | `1.0000` | `922.5 / 1903.6` | `¥0.00342` |
| **`E3`** | LLM+BM25+豁免（无规则） | `0.8148` | `0.8800` | `60` | **`0.8000`** | **`0.9250`** | **`0.0625`** | **`0.1667`** | `0.8000` | **`0.0000`** | `1056.9 / 1770.3` | `¥0.00884` |
| **`E4`** | 双轨无豁免 | **`0.8889`** | **`0.9600`** | **`55`** | `0.7142` | `0.8000` | `0.4375` | `1.0000` | **`0.9333`** | **`0.0000`** | `940.4 / 1854.0` | `¥0.00677` |
| **`E6`** | **完整双轨** | `0.7407` | `0.8000` | `90` | `0.6934` | **`0.9250`** | **`0.0625`** | **`0.1667`** | `0.8846` | **`0.0000`** | `1127.7 / 1995.4` | `¥0.00895` |

- **真实发现与诚实局限**：
  - `E6 vs E0` 三项预注册阈值全 `PASS`（`Cost` ↓ `67.63%`，`FPR_all` ↓ `31.25 pp`，`HSR` ↑ `62.96 pp`）。
  - 去泄露后 `E2` 的 65 条引用中 **60.0%（39/65）为误填类别码、编造法规名、错引或已废止法规**；`E3/E6` 通过检索与白名单将库外引用压至 **`0.0%`**。
  - `E6 vs E3` 正面对照：`DocAcc` 与 `FPR` 持平，`E6` 引用准确率领先 **`+8.46 pp`** 并输出豁免审计轨迹；span 级 `Cost` 差距（`90 vs 60`）100% 来自 3 处边界切分差异，95% Bootstrap CI 大面积重叠。
  - 非否定窗口 T1 规则仅覆盖 `25.0%`（6/24）违规样本，因此系统默认关闭短文本跳过 LLM（`short_text_limit=0`）。
  - 成本基于 `¥2.0 / 1M` 输入、`¥8.0 / 1M` 输出估算；40 条评测集为短片段（中位违规 21 字 vs 合规 58 字），不可外推为长篇图文准确率。

---

## 4. 一键复现与测试

```bash
# 1. 数据资产防造假与逐字核验（预期 TOTAL ERRORS: 0）
python scripts/validate_p1_assets.py

# 2. 运行全量单元测试（含全库 Prompt 零泄露强校验）
pytest -v

# 3. 复现 v0.2 5 组消融实验（首次调用 DeepSeek API 估算约 ¥1.12 RMB，耗时约 2.5–3 分钟）
bash eval/run_all.sh
# 再次运行将 100% 命中本地 eval/cache/ 并保持 api_latency_p50/p95_ms 一致
```

---

## 5. 目录结构

- `src/mingjing/`：核心包（`schemas.py`、`config.py`、`orchestrator.py`、`rules/`、`kb/`、`llm/`、`aggregate/`、`feedback/`、`report/`）
- `data/regulations/`：8 部官方现行法规纯 HTML 原文、`clauses.jsonl`（19）、`lexicon.yaml`（38）、`exemptions.jsonl`（7）
- `data/eval/`：40 条冻结评测集 `eval_v0.1.jsonl`、盲标自重标目录 `recheck/`
- `eval/`：预注册文档、消融配置、评测与 Bootstrap 脚本、`results/v0.2/`
- `app/streamlit_app.py`：B 端合规专员单页工作台
- `docs/`：设计文档、精简 PRD（`docs/prd/`）、v0.1/v0.2 评测报告（`docs/eval-report/`）
- `scripts/`：资产校验、抓取、LLM 冒烟及盲标自重标脚本（`prepare_recheck.py` / `score_recheck.py`）
