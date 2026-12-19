"""检索规划与歧义自纠偏 Agent（基于 LangGraph 状态机）。

直接工程化复现「超星杯」省赛检索技术路线：
1. plan_node：将课题拆解为 A/B/C 核心概念组，拓展中英文同义词并生成 S1 检索式（含 WoS/CNKI/开放 API 语法）；
2. execute_search_node：调用开放学术 API（arXiv / OpenAlex）真实试检，自动与上一轮计算双向差集（新增 vs 剔除）；
3. reflect_and_refine_node：诊断本轮命中是否「噪声过多（如 load 混入机械/医疗载荷）」或「过严漏检」，
   在最大轮次内自动收紧或放宽检索式并循环验证，直到检索池规模与相关性达标。
"""

from __future__ import annotations

from dataclasses import asdict
from typing import Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, ConfigDict, Field

from .academic_apis import AcademicSearchProvider, LiveAcademicSearchProvider
from .cleaning import normalize_title
from .llm import StructuredLLM


class ConceptGroup(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(description="概念组名称，如 A-大模型 / B-电力负荷 / C-预测")
    zh_terms: list[str] = Field(min_length=1, description="中文核心词与同义词")
    en_terms: list[str] = Field(min_length=1, description="英文核心词、同义词与缩写")


class SearchPlanOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    concept_groups: list[ConceptGroup] = Field(min_length=2, max_length=4)
    api_query: str = Field(min_length=3, description="用于开放 API 试检的英文布尔检索式")
    wos_query: str = Field(min_length=3, description="可直接粘贴到 Web of Science 的高级检索式")
    cnki_query: str = Field(min_length=3, description="可直接用于知网/万方的中文检索式")
    rationale: str = Field(min_length=3, description="检索式构造说明与潜在歧义预警")


class SearchRefinementOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    diagnosis: Literal["balanced", "too_noisy", "too_narrow"]
    should_refine: bool
    noise_examples: list[str] = Field(default_factory=list, description="识别出的典型无关噪声标题")
    refined_api_query: str = Field(min_length=3, description="优化后的英文检索式（若不需修改则保持原式）")
    refined_wos_query: str = Field(default="", description="同步优化后的 WoS 检索式（可选）")
    reason: str = Field(min_length=3, description="本轮诊断结论与调整原因")


class SearchAgentState(TypedDict, total=False):
    topic: str
    max_rounds: int
    max_per_source: int
    target_min_hits: int
    target_max_hits: int
    round_num: int
    concept_groups: list[dict]
    current_api_query: str
    current_wos_query: str
    current_cnki_query: str
    rounds: list[dict]
    collected_papers: list[dict]
    should_continue: bool
    stop_reason: str


PLAN_SYSTEM_PROMPT = """你是资深学术信息检索专家，擅长将科研课题拆解为高质量的多库检索策略。
请按以下专业流程完成首轮检索规划（S1）：
1. 将课题拆解为 2~3 个正交的核心概念组（概念组内用 OR 拓展同义词/缩写/下位词，概念组间用 AND 组合）；
2. 生成 3 套规范检索式：
   - api_query：简洁准确的英文布尔检索式，适合 arXiv / OpenAlex 试检；
   - wos_query：Web of Science 高级检索语法（TS=(...)）；
   - cnki_query：知网/万方中文主题检索式；
3. 在 rationale 中主动指出可能引入歧义的宽泛词（如英文 load 可能混入机械载荷/计算负载）。"""

REFINE_SYSTEM_PROMPT = """你是学术文献检索质量审查专家，负责做检索式迭代优化（对应 S1 → S2 → S3 纠偏）。
你会看到当前课题、本轮检索式、命中总数、样本标题列表，以及与上一轮的差集变化。
请判断是否需要继续调整检索式：
- 若命中过多且样本中出现明显跨学科歧义噪声（如 load 混入机械载荷、生物韧带载荷、服务器负载）→ diagnosis="too_noisy", should_refine=true，移除宽泛歧义词或改为更精确的领域短语/邻近限定；
- 若命中过少（漏检风险高，例如删词过猛把具体应用场景文献漏掉）→ diagnosis="too_narrow", should_refine=true，适度放宽或补充常见同义短语；
- 若命中规模合理且样本高度相关 → diagnosis="balanced", should_refine=false。"""


def build_search_agent_graph(
    llm: StructuredLLM,
    provider: AcademicSearchProvider | None = None,
):
    """构建检索规划与迭代自纠偏 LangGraph 状态机。"""
    search_provider = provider or LiveAcademicSearchProvider()

    def plan_node(state: SearchAgentState) -> dict:
        topic = state["topic"]
        plan = llm.complete_json(
            PLAN_SYSTEM_PROMPT,
            f"请为以下研究课题构建核心概念组与首轮检索式（S1）：\n课题：{topic}",
            SearchPlanOutput,
        )
        return {
            "round_num": 0,
            "concept_groups": [g.model_dump() for g in plan.concept_groups],
            "current_api_query": plan.api_query,
            "current_wos_query": plan.wos_query,
            "current_cnki_query": plan.cnki_query,
            "rounds": [],
            "collected_papers": [],
            "should_continue": True,
            "stop_reason": "",
        }

    def execute_search_node(state: SearchAgentState) -> dict:
        next_round = state.get("round_num", 0) + 1
        query = state["current_api_query"]
        max_per_source = state.get("max_per_source", 15)
        batch = search_provider.search(query, max_per_source=max_per_source)

        papers_dicts = [asdict(p) for p in batch.papers]
        curr_title_map = {
            normalize_title(p["title"]): p["title"]
            for p in papers_dicts
            if p.get("title")
        }

        rounds = list(state.get("rounds", []))
        diff_summary = {"added_count": len(curr_title_map), "removed_count": 0, "added_examples": [], "removed_examples": []}
        if rounds:
            prev_titles: dict[str, str] = rounds[-1].get("_title_map", {})
            added_keys = [k for k in curr_title_map if k not in prev_titles]
            removed_keys = [k for k in prev_titles if k not in curr_title_map]
            diff_summary = {
                "added_count": len(added_keys),
                "removed_count": len(removed_keys),
                "added_examples": [curr_title_map[k] for k in added_keys[:5]],
                "removed_examples": [prev_titles[k] for k in removed_keys[:5]],
            }

        round_record = {
            "round": f"S{next_round}",
            "api_query": query,
            "wos_query": state.get("current_wos_query", ""),
            "total_hits": batch.total_hits,
            "source_hits": batch.source_hits,
            "fetched_count": len(papers_dicts),
            "sample_titles": [p["title"] for p in papers_dicts[:10]],
            "diff_vs_prev": diff_summary,
            "errors": batch.errors,
            "_title_map": curr_title_map,
        }
        rounds.append(round_record)
        return {
            "round_num": next_round,
            "rounds": rounds,
            "collected_papers": papers_dicts,
        }

    def reflect_and_refine_node(state: SearchAgentState) -> dict:
        rounds = list(state.get("rounds", []))
        latest = rounds[-1]
        round_num = state.get("round_num", 1)
        max_rounds = state.get("max_rounds", 3)
        min_hits = state.get("target_min_hits", 15)
        max_hits = state.get("target_max_hits", 200)

        sample_lines = "\n".join(
            f"{i + 1}. {t}" for i, t in enumerate(latest["sample_titles"])
        ) or "（无返回样本）"
        diff = latest["diff_vs_prev"]

        user_prompt = (
            f"研究课题：{state['topic']}\n"
            f"当前轮次：{latest['round']}（最大允许 {max_rounds} 轮）\n"
            f"目标合理命中区间：{min_hits} ~ {max_hits} 篇\n"
            f"当前检索式：{latest['api_query']}\n"
            f"各源命中数：{latest['source_hits']}，合计命中：{latest['total_hits']}\n"
            f"与上轮样本差集：新增 {diff['added_count']} 篇，剔除 {diff['removed_count']} 篇\n"
            f"本轮返回的前 10 条样本标题：\n{sample_lines}\n\n"
            "请诊断检索式质量并决定是否优化。"
        )
        decision = llm.complete_json(REFINE_SYSTEM_PROMPT, user_prompt, SearchRefinementOutput)

        latest["diagnosis"] = decision.diagnosis
        latest["noise_examples"] = decision.noise_examples
        latest["refine_reason"] = decision.reason

        if not decision.should_refine or round_num >= max_rounds:
            stop_reason = (
                "检索命中规模与主题相关性已平衡"
                if not decision.should_refine
                else f"已达到最大迭代轮次（S{max_rounds}）"
            )
            return {
                "rounds": rounds,
                "should_continue": False,
                "stop_reason": stop_reason,
            }

        return {
            "rounds": rounds,
            "current_api_query": decision.refined_api_query,
            "current_wos_query": decision.refined_wos_query or state.get("current_wos_query", ""),
            "should_continue": True,
        }

    def route_after_reflect(state: SearchAgentState) -> str:
        return "execute_search_node" if state.get("should_continue") else END

    builder = StateGraph(SearchAgentState)
    builder.add_node("plan_node", plan_node)
    builder.add_node("execute_search_node", execute_search_node)
    builder.add_node("reflect_and_refine_node", reflect_and_refine_node)
    builder.add_edge(START, "plan_node")
    builder.add_edge("plan_node", "execute_search_node")
    builder.add_edge("execute_search_node", "reflect_and_refine_node")
    builder.add_conditional_edges(
        "reflect_and_refine_node",
        route_after_reflect,
        {"execute_search_node": "execute_search_node", END: END},
    )
    return builder.compile()


def run_search_agent(
    topic: str,
    llm: StructuredLLM,
    provider: AcademicSearchProvider | None = None,
    *,
    max_rounds: int = 3,
    max_per_source: int = 15,
    target_min_hits: int = 15,
    target_max_hits: int = 200,
) -> dict:
    """运行检索规划与自纠偏 Agent，返回干净的可序列化结果。"""
    graph = build_search_agent_graph(llm=llm, provider=provider)
    result = graph.invoke(
        {
            "topic": topic,
            "max_rounds": max_rounds,
            "max_per_source": max_per_source,
            "target_min_hits": target_min_hits,
            "target_max_hits": target_max_hits,
        }
    )
    # 清理内部辅助字典 _title_map
    clean_rounds = []
    for item in result.get("rounds", []):
        copied = {k: v for k, v in item.items() if not k.startswith("_")}
        clean_rounds.append(copied)
    result["rounds"] = clean_rounds
    return result
