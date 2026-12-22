# ScholarAgent：科研文献多源检索、筛选与 RAG 综述助手

基于广东省高校「超星杯」研究生信息检索大赛省一等奖真实方法论，将「多源检索规划（S1→S3）→ 脏数据清洗与三级去重 → A/B/C/D 两轮人机协同筛选（HITL）→ 核心文献双语混合 RAG 与防幻觉溯源」工程化为可评测、可演示的完整 Agent 应用。

## 全链路完成清单

- [x] **Step 1**：多库题录清洗 + 三级跨库去重（`990 → 746`，拦截 290 条伪 DOI，抢救 155 篇错位摘要，Group F1 **99.80%**）
- [x] **Step 2**：LangGraph 检索规划 Agent（S1→S3 歧义自纠偏 + 双向差集）与 A/B/C/D 两轮筛选 + HITL 人工复核（60 篇真实抽样：A 类 Recall **100%**、F1 **85.7%**、省去 **91.7%** 人工工作量）
- [x] **Step 3**：核心文献多语言混合检索 RAG（`paraphrase-multilingual-MiniLM-L12-v2` 384 维 ONNX 语义向量 + BM25 + 门控 RRF 重排 + 父文档回溯 + 引用防幻觉核验，零人工领域词表；20 题消融评测：Hit@5 **55.6% → 77.8% → 88.9%**、MRR@5 **0.556 → 0.787**、零编造 ID **100%**、库外拒答 **100%**）+ FastAPI 演示工作台

## 快速运行与演示

```powershell
# 1. 运行全套 15 项单元测试（离线零成本，~2 秒）
.\.venv\Scripts\python.exe -m pytest -v

# 2. 启动交互演示工作台（浏览器打开 http://127.0.0.1:8008）
.\.venv\Scripts\python.exe -m uvicorn scholar_agent.web_app:app --app-dir src --port 8008

# 3. 复现三份离线评测报告（产物保存在 data/processed/）
.\.venv\Scripts\python.exe eval\eval_dedup.py
.\.venv\Scripts\python.exe eval\eval_screening.py --sample 60 --workers 8
.\.venv\Scripts\python.exe eval\eval_rag.py --workers 6
```

## 评测报告汇总

- [Step 1：清洗与三级跨库去重评测报告](data/processed/dedup_eval_report.md)
- [Step 2：A/B/C/D 两轮筛选与 HITL 评测报告](data/processed/screening_eval_report.md)
- [Step 3：核心文献双语混合 RAG 与防幻觉评测报告](data/processed/rag_eval_report.md)
