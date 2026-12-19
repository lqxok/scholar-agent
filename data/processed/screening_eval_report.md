# Step 2：A/B/C/D 文献筛选 Agent 离线对比评测报告

- 模型：`deepseek-chat`
- 评测样本：60 篇真实去重文献（来自 `dedup_747.csv` 金标准：A 类 15 / C 类 25 / D 类 20，含原 B 类难边界样本 18 篇）
- 总耗时：16.9 秒

## 1. 核心指标对比（A 类核心文献识别）

| 方案 | A 类 Precision | A 类 Recall | A 类 F1 | 三分类准确率 | 误纳 (FP) | 漏检 (FN) | 人工复核量 | 人工省力率 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline（单轮朴素 Prompt） | 66.67% | 93.33% | 77.78% | 65.00% | 7 | 1 | 0 篇 | — |
| Two-Round Agent（全自动，不看 B 类） | 73.68% | 93.33% | 82.35% | 66.67% | 5 | 1 | 0 篇 | 100.0% |
| **Two-Round Agent + HITL（仅人工核 B 类）** | **75.00%** | **100.00%** | **85.71%** | **75.00%** | **5** | **0** | **5 篇** | **91.7%** |

> 过程统计：二轮共对 `28` 篇高价值/低置信度候选做了二次三问核查，最终仅将 `5` 篇边界模糊的 B 类样本交给人工确认，省去了 **91.7%** 的人工逐篇筛查工作量。

## 2. Baseline 典型 Bad Cases（前 5 例）

### Baseline 误纳（把 C/D 当成 A）
- `[#9]` 真实=`C`（初筛曾为 `C`）| 预测=`A`
  - 标题：A survey and benchmark for household electricity forecasting: From statistical to foundation models
  - 理由：该论文系统综述并基准评测了包括时间序列基础模型（TSFM）在内的30种模型在住宅电力负荷预测任务上的表现，直接涉及大模型/基础模型赋能电力负荷预测，属于核心相关文献。
- `[#43]` 真实=`C`（初筛曾为 `C`）| 预测=`A`
  - 标题：RoadPowerFM: Graphormer-JEPA-Based Foundation Model for Road-Power Coupling Network
  - 理由：该论文提出基于Graphormer-JEPA的电力-道路耦合网络基础模型，明确将电动汽车充电站负荷预测作为下游任务并取得SOTA性能，属于大模型赋能电力负荷预测的核心文献。
- `[#101]` 真实=`C`（初筛曾为 `B`）| 预测=`A`
  - 标题：Physics-informed LLM-guided dynamic spatio-temporal graph deep network for short-term wind farm power forecasting
  - 理由：该论文提出物理信息与大语言模型引导的动态时空图深度网络用于短期风电场功率预测，直接属于大模型赋能电力负荷/功率预测的核心文献。
- `[#134]` 真实=`C`（初筛曾为 `B`）| 预测=`A`
  - 标题：基于大语言模型的微电网负荷最优分配方案的研究综述
  - 理由：该综述明确将大语言模型应用于微电网负荷优化分配，并专节梳理LLM在负荷预测中的应用方式与研究进展，属于大模型赋能电力负荷预测的核心相关文献。
- `[#176]` 真实=`C`（初筛曾为 `C`）| 预测=`A`
  - 标题：面向电力需求响应的虚拟电厂管理平台设计与开发
  - 理由：该文设计虚拟电厂管理平台，明确整合LSTM与Ollama大模型实现负荷预测与自然交互，属于大模型赋能电力负荷预测的核心应用文献。

### Baseline 漏检（漏掉真实 A 类）
- `[#422]` 真实=`A`（初筛曾为 `B`）| 预测=`C`
  - 标题：Forecasting Daily Household Electricity Demand in a Hot-Arid City: A Comparative Benchmark of Local, Global, Deep and Foundation Models on ESHED-38
  - 理由：该文是家庭日用电负荷预测的基准评测，涉及零样本时间序列基础模型（Chronos-2、TimesFM-2.5等），与电力负荷预测及基础模型相关，但研究对象是居民智能电表日负荷而非电网级负荷预测，且未涉及大模型（LLM）赋能预测方法，属于外围相关。

## 3. 优化版（Two-Round + HITL）残余 Bad Cases

### 误纳（FP = 5）
- `[#9]` 真实=`C`（初筛曾为 `C`）| 预测=`A`
  - 标题：A survey and benchmark for household electricity forecasting: From statistical to foundation models
  - 理由：研究对象明确为居民电力负荷预测，且时间序列基础模型（TSFM）实际参与零样本负荷预测基准评测，符合A类核心文献标准。
- `[#43]` 真实=`C`（初筛曾为 `C`）| 预测=`A`
  - 标题：RoadPowerFM: Graphormer-JEPA-Based Foundation Model for Road-Power Coupling Network
  - 理由：研究对象明确包含EVCS充电负荷预测，属电力负荷范畴；模型为图预训练基础模型（Graphormer+JEPA）并实际用于负荷预测下游任务，符合基础模型参与负荷预测的纳入条件。
- `[#134]` 真实=`C`（初筛曾为 `B`）| 预测=`A`
  - 标题：基于大语言模型的微电网负荷最优分配方案的研究综述
  - 理由：对象为微电网负荷优化分配且明确涵盖负荷预测环节，属电力负荷范畴；模型为LLM且以系统综述形式梳理其在负荷预测等环节的应用，符合A类综述要求。
- `[#219]` 真实=`C`（初筛曾为 `C`）| 预测=`A`
  - 标题：基于大语言模型的电力系统预测技术研究综述
  - 理由：该文为LLM在电力系统预测领域的系统性综述，核心预测对象明确包含电力负荷预测，且模型为真实的大语言模型，满足A类两项条件。
- `[#312]` 真实=`C`（初筛曾为 `C`）| 预测=`A`
  - 标题：A Novel Parallel Snake Optimizer with LLM-Enhanced Cross-Population Communication for KELM Hyperparameter Optimization and Applied in Power Load Forecasting
  - 理由：预测对象明确为电力负荷，且 LLM 真实参与超参数优化建模流程（增强优化器通信），符合 A 类；但 LLM 并非直接做负荷预测，属大模型赋能负荷预测建模，置信度略降。

### 漏检（FN = 0）
- 无
