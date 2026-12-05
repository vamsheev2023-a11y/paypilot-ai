"""Semantic retriever for SAP US Payroll documentation in ChromaDB."""

from __future__ import annotations

from typing import Any

from rag.embeddings import get_embedding_service
from rag.ingestion import get_chroma_collection, ingest_sample_knowledge_base

INSUFFICIENT_DOCS_MSG = (
    "I could not find sufficient supporting information in the indexed SAP documentation. "
    "Please provide the relevant SAP document or configuration details."
)


def retrieve_documents(
    query: str,
    top_k: int = 4,
    source_filter: str | None = None,
    min_score: float = 0.15,
    persist_dir: str | None = None,
    auto_seed: bool = True,
) -> list[dict[str, Any]]:
    """Retrieve relevant documentation passages with page and source citations."""
    collection = get_chroma_collection(persist_dir=persist_dir)
    if auto_seed and collection.count() == 0:
        ingest_sample_knowledge_base(persist_dir=persist_dir)

    total = collection.count()
    if total == 0:
        return []

    embedder = get_embedding_service()
    query_vec = embedder.embed_query(query)

    where = {"source": source_filter} if source_filter else None
    results = collection.query(
        query_embeddings=[query_vec],
        n_results=min(top_k, total),
        where=where,
        include=["documents", "metadatas", "distances"],
    )

    docs = (results.get("documents") or [[]])[0]
    metas = (results.get("metadatas") or [[]])[0]
    dists = (results.get("distances") or [[]])[0]

    passages: list[dict[str, Any]] = []
    for doc_text, meta, dist in zip(docs, metas, dists):
        similarity = max(0.0, 1.0 - float(dist))
        if similarity < min_score:
            continue
        meta = meta or {}
        passages.append(
            {
                "text": doc_text,
                "source": meta.get("source", "Unknown"),
                "page": meta.get("page", 1),
                "section": meta.get("section", "General"),
                "score": round(similarity, 3),
            }
        )

    return passages
