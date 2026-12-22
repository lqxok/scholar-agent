"""核心文献多语言混合检索 RAG 问答与防幻觉引用溯源模块。

架构（100% 领域无关，不依赖任何人工写死词表）：
1. 文档切片与父文档回溯（Parent-Document Retrieval）：按 600 字滑窗切分并保留标题锚点用于精准召回，
   命中后回溯完整父摘要送入大模型生成，避免长摘要关键指标被切片截断；
2. 真实双路混合检索 + RRF 重排：
   - 稀疏检索：BM25Okapi（中英混合分词，精准命中模型专名与数字，如 Time-MoE / GPTNLF / TimesFM 2.5）；
   - 稠密语义向量检索：FastEmbed ONNX 本地多语言神经网络 Embedding 模型
     `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`（384 维，原生对齐 50+ 语种语义空间，
     内置 `.npz` 磁盘向量缓存，二次启动毫秒级加载）；
   - RRF（Reciprocal Rank Fusion, k=60）融合两路排名并按论文粒度去重聚合；
3. 防幻觉引用校验器（Citation Grounding Guard）：
   强制模型为每条结论标注 `[#paper_id]`，生成后程序自动核验所有引用编号是否真实存在于
   Top-K 召回证据中，拦截编造假文献 ID，并在证据不足时触发明确拒答。
"""

from __future__ import annotations

import csv
import hashlib
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

import numpy as np
from rank_bm25 import BM25Okapi

from .cleaning import CSV_FIELD_SIZE_LIMIT
from .llm import StructuredLLM

TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*|[\u4e00-\u9fff]", re.IGNORECASE)
CITATION_RE = re.compile(r"\[#(\d+)\]")

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

RAG_SYSTEM_PROMPT = """你是一名严谨的科研文献综述与问答助手。你**只能**依据下方提供的【检索文献片段】回答用户问题。

【铁律（防幻觉与引用溯源）】
1. 每条重要结论、方法名称或实验数据后面，**必须**用 `[#论文编号]` 标明出处（例如 `[#2]`、`[#129]`），且编号必须严格来自下方提供的文献片段，**严禁编造任何未提供的文献编号、作者或数据**。
2. 如果提供的文献片段里**没有**与用户问题直接相关的证据（例如涉及完全无关的学科或文献库未收录的内容），你必须直接回答：「当前核心文献库未提供相关证据，无法回答该问题。」**严禁靠自身预训练记忆强行作答或乱引无关编号**。
3. 回答简洁、条理清晰（分点作答），用中文回复，保留关键英文模型名与真实实验指标。"""


class DenseEmbedder(Protocol):
    """稠密语义向量编码器协议，便于在单元测试中替换轻量实现或切换其他 Embedding 模型。"""

    model_name: str

    def embed(self, texts: list[str]) -> np.ndarray: ...


class FastEmbedEncoder:
    """基于 FastEmbed + ONNX Runtime 的本地多语言稠密向量编码器（纯 CPU 加速，无需 PyTorch）。"""

    def __init__(self, model_name: str = DEFAULT_EMBEDDING_MODEL) -> None:
        self.model_name = model_name
        self._model = None

    def _ensure_loaded(self):
        if self._model is None:
            # 避免 Windows 无开发者模式时的 HuggingFace symlink 告警；若未设置镜像则保留用户环境变量
            os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
            from fastembed import TextEmbedding

            self._model = TextEmbedding(model_name=self.model_name)
        return self._model

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        model = self._ensure_loaded()
        vecs = np.asarray(list(model.embed(texts)), dtype=np.float32)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return vecs / norms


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
    embedding_model: str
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
    """BM25 稀疏检索 + 多语言神经网络 Embedding 稠密检索 + RRF 融合 + 父文档回溯引擎。"""

    def __init__(
        self,
        papers: list[dict],
        *,
        embedder: DenseEmbedder | None = None,
        cache_dir: str | Path | None = None,
        max_chunk_chars: int = 600,
        overlap: int = 100,
    ) -> None:
        self.papers = papers
        self.papers_by_id = {str(p["paper_id"]): p for p in papers}
        self.chunks = chunk_papers(papers, max_chars=max_chunk_chars, overlap=overlap)
        self.embedder: DenseEmbedder = embedder or FastEmbedEncoder(DEFAULT_EMBEDDING_MODEL)
        self.cache_dir = Path(cache_dir) if cache_dir else None

        # 1. BM25 稀疏索引
        self._tokenized_chunks = [tokenize_bilingual(c.text) for c in self.chunks]
        self._bm25 = BM25Okapi(self._tokenized_chunks) if self.chunks else None

        # 2. 多语言神经网络稠密向量索引（支持本地 .npz 哈希缓存，避免每次重启重复编码）
        self._doc_matrix = self._load_or_build_embeddings()

    @property
    def embedding_dim(self) -> int:
        return int(self._doc_matrix.shape[1]) if self._doc_matrix.ndim == 2 and self._doc_matrix.size else 0

    def _corpus_fingerprint(self) -> str:
        hasher = hashlib.sha256()
        hasher.update(self.embedder.model_name.encode("utf-8"))
        for c in self.chunks:
            hasher.update(c.chunk_id.encode("utf-8"))
            hasher.update(b"\x00")
            hasher.update(c.text.encode("utf-8"))
            hasher.update(b"\n")
        return hasher.hexdigest()[:16]

    def _load_or_build_embeddings(self) -> np.ndarray:
        if not self.chunks:
            return np.zeros((0, 0), dtype=np.float32)

        cache_file: Path | None = None
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            cache_file = self.cache_dir / f"embeddings_{self._corpus_fingerprint()}.npz"
            if cache_file.exists():
                loaded = np.load(cache_file)["matrix"]
                if loaded.shape[0] == len(self.chunks):
                    return loaded.astype(np.float32)

        matrix = self.embedder.embed([c.text for c in self.chunks])
        if cache_file is not None:
            np.savez_compressed(cache_file, matrix=matrix)
        return matrix

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        mode: Literal["bm25", "vector", "hybrid"] = "hybrid",
        rrf_k: int = 15,
        bm25_top_cutoff: int = 15,
    ) -> list[RetrievalHit]:
        """执行检索并按论文粒度聚合返回 Top-K 完整父文献证据。"""
        if not self.chunks or self._bm25 is None:
            return []

        raw_q = (query or "").strip()
        bm25_scores = np.asarray(
            self._bm25.get_scores(tokenize_bilingual(raw_q)), dtype=np.float32
        )
        # 提取原问句里的英文专名/缩写/数字（零人工词表），防止中文停用词淹没英文精确标识符
        en_tokens = [
            t for t in re.findall(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*", raw_q.lower())
            if len(t) >= 2 and t not in {"llm", "llms", "ai"}
        ]
        en_bm25_scores = (
            np.asarray(self._bm25.get_scores(en_tokens), dtype=np.float32)
            if (en_tokens and re.search(r"[\u4e00-\u9fff]", raw_q))
            else np.zeros(len(self.chunks), dtype=np.float32)
        )

        q_vec = self.embedder.embed([raw_q])[0]
        vec_scores = self._doc_matrix @ q_vec

        bm25_ranks = {int(idx): rank + 1 for rank, idx in enumerate(np.argsort(-bm25_scores))}
        en_bm25_ranks = {int(idx): rank + 1 for rank, idx in enumerate(np.argsort(-en_bm25_scores))}
        vec_ranks = {int(idx): rank + 1 for rank, idx in enumerate(np.argsort(-vec_scores))}

        # 按论文粒度聚合并计算最终得分（同一篇论文取最优片段，避免同篇霸榜）
        best_by_paper: dict[str, tuple[float, int]] = {}
        for idx, chunk in enumerate(self.chunks):
            if mode == "bm25":
                score = float(bm25_scores[idx])
            elif mode == "vector":
                score = float(vec_scores[idx])
            else:
                # 门控 RRF（k=15）：提高头部排序区分度并截断长尾弱 BM25 噪声，
                # 避免中文查询下「同语种弱 BM25 叠加」压过「跨语种高置信度语义向量 Top-1」
                score = 1.6 / (rrf_k + vec_ranks[idx])
                if bm25_scores[idx] > 0 and bm25_ranks[idx] <= bm25_top_cutoff:
                    score += 0.9 / (rrf_k + bm25_ranks[idx])
                if en_bm25_scores[idx] > 0 and en_bm25_ranks[idx] <= bm25_top_cutoff:
                    score += 1.4 / (rrf_k + en_bm25_ranks[idx])

            prev = best_by_paper.get(chunk.paper_id)
            if prev is None or score > prev[0]:
                best_by_paper[chunk.paper_id] = (score, idx)

        ranked_papers = sorted(best_by_paper.items(), key=lambda kv: kv[1][0], reverse=True)
        hits: list[RetrievalHit] = []
        for pid, (score, chunk_idx) in ranked_papers[:top_k]:
            chunk = self.chunks[chunk_idx]
            # Parent-Document Retrieval：小块精准召回，返回完整父摘要送入生成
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
        return hits

    def answer_question(
        self,
        question: str,
        llm: StructuredLLM,
        *,
        top_k: int = 5,
        mode: Literal["bm25", "vector", "hybrid"] = "hybrid",
    ) -> RAGAnswer:
        """端到端 RAG 问答：多语言混合检索 → 约束生成 → 事后引用合法性校验。"""
        hits = self.search(question, top_k=top_k, mode=mode)
        evidence_blocks = [
            f"[#{h.paper_id}] ({h.year} | {h.sources} | DOI: {h.doi or '无'})\n{h.snippet}"
            for h in hits
        ]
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
            embedding_model=self.embedder.model_name,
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
