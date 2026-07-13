import os
import numpy as np
import requests
import xml.etree.ElementTree as ET
from rank_bm25 import BM25Okapi
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.schema import Document
from langchain.agents import tool

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

_bm25: BM25Okapi = None
_bm25_docs: list[Document] = []
_faiss_store: FAISS = None


# Build BM25 + FAISS indexes

def _build_indexes(docs: list[Document]):
    global _bm25, _bm25_docs, _faiss_store
    _bm25_docs = docs
    tokenized = [doc.page_content.lower().split() for doc in docs]
    _bm25 = BM25Okapi(tokenized)
    _faiss_store = FAISS.from_documents(docs, embeddings)


# RRF merging

def _rrf(rankings: list[list[str]], k: int = 60) -> dict[str, float]:
    scores = {}
    for ranked in rankings:
        for rank, doc_id in enumerate(ranked):
            scores[doc_id] = scores.get(doc_id, 0) + 1 / (k + rank + 1)
    return scores


# Fetch PubMed abstracts

def _fetch_pubmed_abstracts(query: str, max_results: int = 20) -> list[Document]:
    base = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"

    search = requests.get(f"{base}/esearch.fcgi", params={
        "db": "pubmed",
        "term": query,
        "retmax": max_results,
        "retmode": "json"
    }).json()

    ids = search.get("esearchresult", {}).get("idlist", [])
    if not ids:
        return []

    fetch = requests.get(f"{base}/efetch.fcgi", params={
        "db": "pubmed",
        "id": ",".join(ids),
        "retmode": "xml",
        "rettype": "abstract"
    })

    root = ET.fromstring(fetch.content)
    docs = []
    for article in root.findall(".//PubmedArticle"):
        title = article.findtext(".//ArticleTitle", default="")
        abstract = article.findtext(".//AbstractText", default="")
        journal = article.findtext(".//Journal/Title", default="")
        pmid = article.findtext(".//PMID", default="")
        if abstract:
            docs.append(Document(
                page_content=f"{title}\n{abstract}",
                metadata={"pmid": pmid, "journal": journal, "title": title}
            ))

    return docs


# Hybrid search

def _hybrid_search(query: str, top_k: int = 5) -> list[dict]:
    if _bm25 is None or _faiss_store is None:
        return []

    tokens = query.lower().split()
    bm25_scores = _bm25.get_scores(tokens)
    bm25_ranked = [str(i) for i in np.argsort(bm25_scores)[::-1][:top_k * 2]]

    faiss_results = _faiss_store.similarity_search_with_score(query, k=top_k * 2)
    faiss_ranked = []
    faiss_map = {}
    for doc, _ in faiss_results:
        doc_id = f"faiss_{hash(doc.page_content)}"
        faiss_ranked.append(doc_id)
        faiss_map[doc_id] = doc

    bm25_map = {str(i): _bm25_docs[i] for i in range(len(_bm25_docs))}

    merged = _rrf([bm25_ranked, faiss_ranked])
    sorted_ids = sorted(merged, key=merged.get, reverse=True)[:top_k]

    results = []
    seen = set()
    for doc_id in sorted_ids:
        doc = bm25_map.get(doc_id) or faiss_map.get(doc_id)
        if doc and doc.page_content not in seen:
            seen.add(doc.page_content)
            results.append({
                "content": doc.page_content,
                "metadata": doc.metadata,
                "score": merged[doc_id]
            })

    return results


# Tool

@tool
def search_pubmed(query: str) -> str:
    """
    Search medical literature using hybrid search combining BM25 keyword
    search and semantic vector search with RRF reranking. Use when the
    user asks about medical research, clinical studies, treatment protocols,
    or evidence-based medicine on a specific topic. Input should be the
    medical topic or clinical question.
    """
    docs = _fetch_pubmed_abstracts(query, max_results=20)
    if not docs:
        return "No medical literature found for this query."

    _build_indexes(docs)

    results = _hybrid_search(query, top_k=5)
    if not results:
        return "No relevant results found."

    formatted = []
    for i, r in enumerate(results, 1):
        title = r["metadata"].get("title", "")
        pmid = r["metadata"].get("pmid", "")
        journal = r["metadata"].get("journal", "")
        formatted.append(
            f"[{i}] {title}\n"
            f"Journal: {journal} | PMID: {pmid}\n"
            f"{r['content'][:300]}...\n"
        )

    return "\n".join(formatted)