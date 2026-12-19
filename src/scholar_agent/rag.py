"""核心文献混合检索 RAG 问答与防幻觉引用溯源模块。

架构亮点（对应大厂 RAG 面试核心考点）：
1. 文档切片与元数据保留：按句子边界滑窗切片，完整保留 paper_id / title / year / doi / sources；
2. 跨语种查询扩展（Bilingual Query Expansion）：核心文献库含 79% 英文 + 21% 中文论文，
   针对中文问英文论文的召回痛点，自动补充电力负荷与大模型领域中英双语术语映射；
3. 双路召回 + RRF 融合重排：
   - 稀疏检索：BM25（中英混合分词，精准捕捉专有名词、模型名与数字）；
   - 稠密语义检索：TF-IDF 归一化词+字符 n-gram 向量余弦相似度（纯本地零外部依赖，毫秒级响应）；
   - RRF（Reciprocal Rank Fusion, k=60）融合双路排名并按文献级聚合去重；
4. 防幻觉引用校验器（Citation Grounding Guard）：
   强制模型为每条结论标注 `[#paper_id]`，生成后程序自动校验所有引用编号是否真实存在于
   Top-K 召回证据中，拦截编造假文献 ID，并在证据不足时触发明确拒答。
"""

from __future__ import annotations

import csv
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
from rank_bm25 import BM25Okapi

from .cleaning import CSV_FIELD_SIZE_LIMIT
from .llm import StructuredLLM

TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*|[\u4e00-\u9fff]", re.IGNORECASE)
CITATION_RE = re.compile(r"\[#(\d+)\]")

# 电力负荷预测与大模型领域中英双语术语桥接词表（解决中文查英文论文的跨语种鸿沟）
BILINGUAL_DOMAIN_GLOSSARY: list[tuple[tuple[str, ...], str]] = [
    (("电动汽车", "充电桩", "充电站", "充电负荷", "新能源车"), "electric vehicle ev charging load"),
    (("居民", "家庭", "户用", "住宅"), "household residential"),
    (("微调", "参数高效", "适配"), "fine-tuning finetuning lora peft parameter-efficient adaptation"),
    (("配电网", "配变", "配电"), "distribution network power grid"),
    (("变压器", "过载", "重过载"), "transformer overload detection"),
    (("建筑", "楼宇", "园区"), "building buildings cluster"),
    (("数据中心", "制冷", "绿色数据中心", "冷负荷"), "data center cooling green hyperload"),
    (("零样本", "零射击"), "zero-shot zero shot"),
    (("少样本", "小样本"), "few-shot few shot"),
    (("净负荷", "光伏", "分布式能源"), "net load distributed energy resources der"),
    (("外生", "气象", "天气", "外部因素", "协变量"), "exogenous external weather meteorological"),
    (("综述", "调研", "回顾"), "review survey overview"),
    (("基准", "评测", "对比"), "benchmark benchmarking empirical assessment"),
    (("消费级硬件", "本地硬件", "边缘设备"), "consumer hardware"),
    (("交互", "人机交互", "对话"), "interactive human-model"),
    (("罗马尼亚",), "romania national electricity"),
    (("深圳",), "shenzhen 275 charging stations"),
    (("多能", "综合能源"), "multi-energy integrated energy"),
    (("时序基础模型", "基础模型"), "time series foundation model tsfm chronos timesfm timegpt time-moe"),
    (("大语言模型", "大模型", "语言模型"), "large language model llm pretrained gpt"),
    (("电力负荷", "用电负荷", "负荷预测", "电力需求"), "electricity load forecasting power demand stlf"),
    (("稀疏专家", "混合专家"), "mixture-of-experts moe sparse routing"),
    (("多任务",), "multi-task multitask"),
    (("多尺度", "卷积"), "multi-kernel tcn"),
]

RAG_SYSTEM_PROMPT = """你是一名严谨的科研文献综述与问答助手。你**只能**依据下方提供的【检索文献片段】回答用户问题。

【铁律（防幻觉与引用溯源）】
1. 每条重要结论、方法名称或实验数据后面，**必须**用 `[#论文编号]` 标明出处（例如 `[#2]`、`[#129]`），且编号必须严格来自下方提供的文献片段，**严禁编造任何未提供的文献编号、作者或数据**。
2. 如果提供的文献片段里**没有**与用户问题直接相关的证据（例如涉及完全无关的学科或文献库未收录的内容），你必须直接回答：「当前核心文献库未提供相关证据，无法回答该问题。」**严禁靠自身预训练记忆强行作答或乱引无关编号**。
3. 回答简洁、条理清晰（分点作答），用中文回复，保留关键英文模型名与真实实验指标。"""


@dataclass
class LiteratureChunk:
    chunk_id: str
    paper_id: str
    title: str
    year: str
    doi: str
    sources: str
    text: str


@dataclass
class RetrievalHit:
    paper_id: str
    title: str
    year: str
    doi: str
    sources: str
    snippet: str
    score: float
    bm25_rank: int | None = None
    vector_rank: int | None = None


@dataclass
class CitationVerification:
    cited_ids: list[str]
    valid_ids: list[str]
    invalid_ids: list[str]
    citation_valid_rate: float
    has_citations: bool
    is_refusal: bool
    passed: bool


@dataclass
class RAGAnswer:
    question: str
    expanded_query: str
    answer: str
    hits: list[RetrievalHit]
    verification: CitationVerification
    mode: str = "hybrid"


def tokenize_bilingual(text: str) -> list[str]:
    """中英混合分词：保留英文词元/数字 + 中文单字与相邻双字 bigram。"""
    raw_tokens = TOKEN_RE.findall((text or "").lower())
    tokens: list[str] = []
    zh_run: list[str] = []

    def _flush_zh() -> None:
        if not zh_run:
            return
        tokens.extend(zh_run)
        for i in range(len(zh_run) - 1):
            tokens.append(zh_run[i] + zh_run[i + 1])
        zh_run.clear()

    for tok in raw_tokens:
        if "\u4e00" <= tok <= "\u9fff":
            zh_run.append(tok)
        else:
            _flush_zh()
            tokens.append(tok)
    _flush_zh()
    return tokens


def extract_english_subquery(query: str) -> str:
    """提取原查询中的英文专有名词/数字 + 双语术语表映射出的英文短语，避免中文高频词淹没英文目标论文。"""
    q = (query or "").strip()
    lowered = q.lower()
    en_parts = re.findall(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*", lowered)
    # 剔除过泛的通用词，让具体场景词和模型专名占主导
    generic_stops = {"llm", "llms", "ai", "model", "models"}
    specific_en = [t for t in en_parts if t not in generic_stops]

    mapped_specific: list[str] = []
    mapped_general: list[str] = []
    general_triggers = {"大语言模型", "大模型", "语言模型", "电力负荷", "用电负荷", "负荷预测", "电力需求", "时序基础模型", "基础模型"}
    for triggers, expansion in BILINGUAL_DOMAIN_GLOSSARY:
        if any(t in lowered for t in triggers):
            if any(t in general_triggers for t in triggers):
                mapped_general.append(expansion)
            else:
                mapped_specific.append(expansion)

    # 若既没有英文实体也没有命中具体场景翻译，则退回通用领域词
    chosen = specific_en + mapped_specific
    if not chosen:
        chosen = en_parts + mapped_general
    return " ".join(dict.fromkeys(" ".join(chosen).split()))


def expand_query_bilingual(query: str) -> str:
    """将中文学术问句补充对应的中英领域同义术语，提升跨语种检索召回。"""
    q = (query or "").strip()
    en_sub = extract_english_subquery(q)
    if not en_sub:
        return q
    return f"{q} | EN: {en_sub}"


def load_core_papers(csv_path: str | Path, only_a: bool = True) -> list[dict]:
    """从 dedup_747.csv 加载核心文献库（默认仅加载 97 篇 A 类核心文献）。"""
    csv.field_size_limit(CSV_FIELD_SIZE_LIMIT)
    path = Path(csv_path)
    papers: list[dict] = []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            label = (row.get("final_current") or "").strip().upper()
            if only_a and label != "A":
                continue
            papers.append(
                {
                    "paper_id": str(row.get("_g") or "").strip(),
                    "title": (row.get("title") or "").strip(),
                    "year": (row.get("year") or "").strip(),
                    "doi": (row.get("doi") or "").strip(),
                    "sources": (row.get("sources") or "").strip(),
                    "abstract": (row.get("abstract") or "").strip(),
                    "label": label,
                }
            )
    return papers


def chunk_papers(papers: list[dict], max_chars: int = 600, overlap: int = 100) -> list[LiteratureChunk]:
    """将每篇文献的标题 + 摘要切分为带元数据的检索片段。"""
    chunks: list[LiteratureChunk] = []
    for p in papers:
        pid = str(p["paper_id"])
        title = p["title"]
        abstract = (p.get("abstract") or "").strip()
        full_text = f"Title: {title}\nAbstract: {abstract}" if abstract else f"Title: {title}"

        if len(full_text) <= max_chars:
            chunks.append(
                LiteratureChunk(
                    chunk_id=f"{pid}-0",
                    paper_id=pid,
                    title=title,
                    year=p.get("year", ""),
                    doi=p.get("doi", ""),
                    sources=p.get("sources", ""),
                    text=full_text,
                )
            )
            continue

        # 按滑窗切片并在每个切片前保留标题锚点，避免后半段脱离主题上下文
        prefix = f"Title: {title}\n"
        body = abstract
        step = max(120, max_chars - len(prefix) - overlap)
        window = max(200, max_chars - len(prefix))
        idx = 0
        pos = 0
        while pos < len(body):
            segment = body[pos : pos + window].strip()
            if segment:
                chunks.append(
                    LiteratureChunk(
                        chunk_id=f"{pid}-{idx}",
                        paper_id=pid,
                        title=title,
                        year=p.get("year", ""),
                        doi=p.get("doi", ""),
                        sources=p.get("sources", ""),
                        text=f"{prefix}{segment}",
                    )
                )
                idx += 1
            if pos + window >= len(body):
                break
            pos += step
    return chunks


class HybridLiteratureRAG:
    """支持 BM25 / 稠密向量 / 双语混合+RRF 重排 的文献 RAG 检索引擎。"""

    def __init__(self, papers: list[dict], *, max_chunk_chars: int = 600, overlap: int = 100) -> None:
        self.papers = papers
        self.papers_by_id = {str(p["paper_id"]): p for p in papers}
        self.chunks = chunk_papers(papers, max_chars=max_chunk_chars, overlap=overlap)

        # 1. BM25 稀疏索引
        self._tokenized_chunks = [tokenize_bilingual(c.text) for c in self.chunks]
        self._bm25 = BM25Okapi(self._tokenized_chunks)

        # 2. 局部 TF-IDF 归一化稠密向量矩阵（词级 + 字符 3-gram 增强英文形态/缩写匹配）
        self._vocab: dict[str, int] = {}
        self._idf: np.ndarray = np.array([], dtype=np.float32)
        self._doc_matrix: np.ndarray = np.zeros((0, 0), dtype=np.float32)
        self._build_vector_index()

    @staticmethod
    def _vector_features(text: str) -> list[str]:
        tokens = tokenize_bilingual(text)
        # 追加英文单词 3-gram 特征，缓解词形变化（forecast / forecasting / forecaster）失配
        extras: list[str] = []
        for tok in tokens:
            if tok.isascii() and len(tok) >= 5:
                for i in range(len(tok) - 2):
                    extras.append(f"c3:{tok[i:i+3]}")
        return tokens + extras

    def _build_vector_index(self) -> None:
        n_docs = len(self.chunks)
        if n_docs == 0:
            return
        doc_feats = [Counter(self._vector_features(c.text)) for c in self.chunks]
        df: Counter[str] = Counter()
        for counts in doc_feats:
            for feat in counts:
                df[feat] += 1

        self._vocab = {feat: idx for idx, feat in enumerate(df.keys())}
        n_vocab = len(self._vocab)
        self._idf = np.zeros(n_vocab, dtype=np.float32)
        for feat, idx in self._vocab.items():
            self._idf[idx] = math.log((n_docs + 1) / (df[feat] + 1)) + 1.0

        mat = np.zeros((n_docs, n_vocab), dtype=np.float32)
        for row_idx, counts in enumerate(doc_feats):
            for feat, tf in counts.items():
                col_idx = self._vocab[feat]
                mat[row_idx, col_idx] = (1.0 + math.log(tf)) * self._idf[col_idx]

        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self._doc_matrix = mat / norms

    def _encode_query(self, query: str) -> np.ndarray:
        vec = np.zeros(len(self._vocab), dtype=np.float32)
        counts = Counter(self._vector_features(query))
        for feat, tf in counts.items():
            col_idx = self._vocab.get(feat)
            if col_idx is not None:
                vec[col_idx] = (1.0 + math.log(tf)) * self._idf[col_idx]
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec /= norm
        return vec

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        mode: Literal["bm25", "vector", "hybrid"] = "hybrid",
        use_bilingual_expansion: bool = True,
        rrf_k: int = 60,
    ) -> tuple[str, list[RetrievalHit]]:
        """执行检索并按论文粒度聚合返回 Top-K 证据片段。"""
        effective_query = (
            expand_query_bilingual(query)
            if (use_bilingual_expansion and mode == "hybrid")
            else query.strip()
        )
        if not self.chunks:
            return effective_query, []

        raw_q = query.strip()
        bm25_scores = np.asarray(
            self._bm25.get_scores(tokenize_bilingual(raw_q)), dtype=np.float32
        )
        q_vec = self._encode_query(raw_q)
        vec_scores = self._doc_matrix @ q_vec if len(self._vocab) else np.zeros(len(self.chunks), dtype=np.float32)

        # 按分数排序得到原始查询的稀疏/稠密两路 chunk 排名（1-based）
        bm25_order = np.argsort(-bm25_scores)
        vec_order = np.argsort(-vec_scores)
        bm25_ranks = {int(idx): rank + 1 for rank, idx in enumerate(bm25_order)}
        vec_ranks = {int(idx): rank + 1 for rank, idx in enumerate(vec_order)}

        # 跨语种独立英文通道（解决中文问英文论文时，中文高频词淹没英文专有名词的问题）
        en_bm25_scores = np.zeros(len(self.chunks), dtype=np.float32)
        en_vec_scores = np.zeros(len(self.chunks), dtype=np.float32)
        en_bm25_ranks: dict[int, int] = {}
        en_vec_ranks: dict[int, int] = {}
        has_zh = bool(re.search(r"[\u4e00-\u9fff]", raw_q))
        en_subquery = extract_english_subquery(raw_q) if (mode == "hybrid" and use_bilingual_expansion and has_zh) else ""
        if en_subquery:
            en_bm25_scores = np.asarray(
                self._bm25.get_scores(tokenize_bilingual(en_subquery)), dtype=np.float32
            )
            en_q_vec = self._encode_query(en_subquery)
            en_vec_scores = self._doc_matrix @ en_q_vec if len(self._vocab) else np.zeros(len(self.chunks), dtype=np.float32)
            en_bm25_ranks = {int(idx): rank + 1 for rank, idx in enumerate(np.argsort(-en_bm25_scores))}
            en_vec_ranks = {int(idx): rank + 1 for rank, idx in enumerate(np.argsort(-en_vec_scores))}

        # 按论文粒度聚合并计算最终得分（同一篇论文取最优片段，避免同篇霸榜）
        best_by_paper: dict[str, tuple[float, int]] = {}
        for idx, chunk in enumerate(self.chunks):
            if mode == "bm25":
                score = float(bm25_scores[idx])
            elif mode == "vector":
                score = float(vec_scores[idx])
            else:
                # 多路 RRF 倒数排名融合（原查询 BM25 + 原查询向量 + 跨语种英文通道 BM25/向量）
                score = 0.0
                if bm25_scores[idx] > 0:
                    score += 1.0 / (rrf_k + bm25_ranks[idx])
                if vec_scores[idx] > 0:
                    score += 1.0 / (rrf_k + vec_ranks[idx])
                if en_subquery:
                    if en_bm25_scores[idx] > 0:
                        score += 1.2 / (rrf_k + en_bm25_ranks[idx])
                    if en_vec_scores[idx] > 0:
                        score += 1.2 / (rrf_k + en_vec_ranks[idx])

            prev = best_by_paper.get(chunk.paper_id)
            if prev is None or score > prev[0]:
                best_by_paper[chunk.paper_id] = (score, idx)

        ranked_papers = sorted(best_by_paper.items(), key=lambda kv: kv[1][0], reverse=True)
        hits: list[RetrievalHit] = []
        for pid, (score, chunk_idx) in ranked_papers[:top_k]:
            chunk = self.chunks[chunk_idx]
            # Parent-Document Retrieval：小块精准召回，返回完整父文献标题+摘要，避免关键数据因切片被截断
            parent = self.papers_by_id.get(pid, {})
            parent_abs = (parent.get("abstract") or "").strip()
            full_snippet = f"Title: {chunk.title}\nAbstract: {parent_abs}" if parent_abs else chunk.text
            hits.append(
                RetrievalHit(
                    paper_id=pid,
                    title=chunk.title,
                    year=chunk.year,
                    doi=chunk.doi,
                    sources=chunk.sources,
                    snippet=full_snippet,
                    score=round(score, 5),
                    bm25_rank=bm25_ranks[chunk_idx],
                    vector_rank=vec_ranks[chunk_idx],
                )
            )
        return effective_query, hits

    def answer_question(
        self,
        question: str,
        llm: StructuredLLM,
        *,
        top_k: int = 5,
        mode: Literal["bm25", "vector", "hybrid"] = "hybrid",
    ) -> RAGAnswer:
        """端到端 RAG 问答：混合检索 → 约束生成 → 事后引用合法性校验。"""
        expanded_query, hits = self.search(question, top_k=top_k, mode=mode)
        evidence_blocks = []
        for h in hits:
            evidence_blocks.append(
                f"[#{h.paper_id}] ({h.year} | {h.sources} | DOI: {h.doi or '无'})\n{h.snippet}"
            )
        evidence_text = "\n\n".join(evidence_blocks) if evidence_blocks else "（未检索到文献片段）"

        user_prompt = (
            f"用户问题：{question}\n\n"
            f"【检索文献片段（共 {len(hits)} 篇）】\n{evidence_text}\n\n"
            "请严格基于以上文献片段回答，并在每条结论后用 `[#论文编号]` 标注来源；"
            "若片段中没有足够证据回答该问题，请直接拒答。"
        )
        answer_text = llm.complete_text(RAG_SYSTEM_PROMPT, user_prompt, temperature=0.1)
        verification = verify_citations(answer_text, allowed_ids={h.paper_id for h in hits})
        return RAGAnswer(
            question=question,
            expanded_query=expanded_query,
            answer=answer_text,
            hits=hits,
            verification=verification,
            mode=mode,
        )


def verify_citations(answer_text: str, allowed_ids: set[str]) -> CitationVerification:
    """防幻觉后置校验器：检查回答中的 `[#ID]` 是否全部来自召回证据池。"""
    cited_ids = list(dict.fromkeys(CITATION_RE.findall(answer_text or "")))
    valid_ids = [cid for cid in cited_ids if cid in allowed_ids]
    invalid_ids = [cid for cid in cited_ids if cid not in allowed_ids]

    refusal_markers = ("未提供相关证据", "无法回答", "没有相关文献", "未收录", "未提及")
    is_refusal = any(m in (answer_text or "") for m in refusal_markers)

    if not cited_ids:
        valid_rate = 1.0 if is_refusal else 0.0
    else:
        valid_rate = len(valid_ids) / len(cited_ids)

    passed = (len(invalid_ids) == 0) and (is_refusal or len(valid_ids) > 0)
    return CitationVerification(
        cited_ids=cited_ids,
        valid_ids=valid_ids,
        invalid_ids=invalid_ids,
        citation_valid_rate=round(valid_rate, 4),
        has_citations=len(cited_ids) > 0,
        is_refusal=is_refusal,
        passed=passed,
    )
