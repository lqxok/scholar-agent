"""免费开放学术检索接口封装（arXiv API + OpenAlex API，无需付费 Key）。"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import Protocol

import httpx

from .models import RawPaper

ARXIV_API_URL = "https://export.arxiv.org/api/query"
OPENALEX_API_URL = "https://api.openalex.org/works"
ATOM_NS = {
    "atom": "http://www.w3.org/2005/Atom",
    "opensearch": "http://a9.com/-/spec/opensearch/1.1/",
}


@dataclass
class SearchBatchResult:
    """单轮跨源检索返回结果。"""

    query: str
    total_hits: int
    source_hits: dict[str, int] = field(default_factory=dict)
    papers: list[RawPaper] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


class AcademicSearchProvider(Protocol):
    """检索源协议，方便在单测或离线演示中替换成 Fake 实现。"""

    def search(self, query: str, max_per_source: int = 15) -> SearchBatchResult: ...


def _reconstruct_openalex_abstract(inverted_index: dict[str, list[int]] | None) -> str:
    if not inverted_index:
        return ""
    pairs: list[tuple[int, str]] = []
    for word, positions in inverted_index.items():
        for pos in positions:
            pairs.append((pos, word))
    pairs.sort(key=lambda item: item[0])
    return " ".join(word for _, word in pairs)


def _to_arxiv_query(boolean_query: str) -> str:
    """将通用布尔检索式轻量转写为 arXiv `all:` 检索语法。"""
    q = (boolean_query or "").strip()
    if "all:" in q or "ti:" in q or "abs:" in q:
        return q
    # 把带引号短语转成 all:"..."
    q = re.sub(r'"([^"]+)"', r'all:"\1"', q)
    # 移除 arXiv 不支持的通配符 *
    q = q.replace("*", "")
    return q


def _to_openalex_query(boolean_query: str) -> str:
    """将布尔检索式简化为 OpenAlex `search` 参数可接受的语义查询串。"""
    q = (boolean_query or "").replace("*", "")
    q = re.sub(r"\b(AND|OR|NOT)\b", " ", q)
    q = re.sub(r'["()]', " ", q)
    q = re.sub(r"\s+", " ", q).strip()
    return q[:250]


def search_arxiv(query: str, max_results: int = 15, timeout: float = 20.0) -> tuple[int, list[RawPaper]]:
    """调用 arXiv 官方开放 API 检索预印本。"""
    arxiv_q = _to_arxiv_query(query)
    resp = httpx.get(
        ARXIV_API_URL,
        params={"search_query": arxiv_q, "start": 0, "max_results": max_results},
        timeout=timeout,
        follow_redirects=True,
    )
    resp.raise_for_status()
    root = ET.fromstring(resp.text)
    total_el = root.find("opensearch:totalResults", ATOM_NS)
    total_hits = int(total_el.text) if (total_el is not None and total_el.text) else 0

    papers: list[RawPaper] = []
    for idx, entry in enumerate(root.findall("atom:entry", ATOM_NS)):
        title = re.sub(r"\s+", " ", (entry.findtext("atom:title", "", ATOM_NS) or "")).strip()
        summary = re.sub(r"\s+", " ", (entry.findtext("atom:summary", "", ATOM_NS) or "")).strip()
        published = (entry.findtext("atom:published", "", ATOM_NS) or "")[:4]
        entry_id = (entry.findtext("atom:id", "", ATOM_NS) or "").strip()
        authors = "; ".join(
            (a.findtext("atom:name", "", ATOM_NS) or "").strip()
            for a in entry.findall("atom:author", ATOM_NS)
        )
        # 提取 arXiv ID 构造标准 DOI（若存在）
        doi = ""
        m = re.search(r"arxiv\.org/abs/(\d{4}\.\d{4,5})", entry_id)
        if m:
            doi = f"10.48550/arXiv.{m.group(1)}"

        if title:
            papers.append(
                RawPaper(
                    row_index=idx,
                    source="arXiv",
                    title=title,
                    authors=authors,
                    year=published,
                    doi=doi,
                    venue="arXiv",
                    abstract=summary,
                    url=entry_id,
                )
            )
    return total_hits, papers


def search_openalex(query: str, max_results: int = 15, timeout: float = 20.0) -> tuple[int, list[RawPaper]]:
    """调用 OpenAlex 官方开放 API 检索期刊/会议论文。"""
    oa_q = _to_openalex_query(query)
    resp = httpx.get(
        OPENALEX_API_URL,
        params={
            "search": oa_q,
            "per-page": max_results,
            "mailto": "scholar-agent@example.com",
        },
        timeout=timeout,
        follow_redirects=True,
    )
    resp.raise_for_status()
    payload = resp.json()
    total_hits = int(payload.get("meta", {}).get("count", 0))
    papers: list[RawPaper] = []

    for idx, work in enumerate(payload.get("results", [])):
        title = (work.get("display_name") or "").strip()
        if not title:
            continue
        year = str(work.get("publication_year") or "")
        doi = (work.get("doi") or "").strip()
        authors = "; ".join(
            (a.get("author") or {}).get("display_name", "")
            for a in work.get("authorships", [])[:8]
            if (a.get("author") or {}).get("display_name")
        )
        venue = ((work.get("primary_location") or {}).get("source") or {}).get("display_name", "") or ""
        abstract = _reconstruct_openalex_abstract(work.get("abstract_inverted_index"))
        url = (work.get("id") or "").strip()
        papers.append(
            RawPaper(
                row_index=idx,
                source="OpenAlex",
                title=title,
                authors=authors,
                year=year,
                doi=doi,
                venue=venue,
                abstract=abstract,
                url=url,
            )
        )
    return total_hits, papers


class LiveAcademicSearchProvider:
    """组合 arXiv + OpenAlex 的免费在线多源检索器。"""

    def __init__(self, sources: tuple[str, ...] = ("arXiv", "OpenAlex"), timeout: float = 20.0) -> None:
        self.sources = sources
        self.timeout = timeout

    def search(self, query: str, max_per_source: int = 15) -> SearchBatchResult:
        result = SearchBatchResult(query=query, total_hits=0)
        offset = 0
        for source in self.sources:
            try:
                if source == "arXiv":
                    hits, papers = search_arxiv(query, max_results=max_per_source, timeout=self.timeout)
                elif source == "OpenAlex":
                    hits, papers = search_openalex(query, max_results=max_per_source, timeout=self.timeout)
                else:
                    continue
                result.source_hits[source] = hits
                result.total_hits += hits
                for p in papers:
                    p.row_index = offset
                    offset += 1
                    result.papers.append(p)
            except Exception as exc:
                result.errors.append(f"{source}: {exc}")
        return result
