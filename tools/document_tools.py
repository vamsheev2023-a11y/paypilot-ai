"""Document retrieval helpers for SAP US Payroll knowledge tools."""

from __future__ import annotations

from typing import Any

from rag.retriever import INSUFFICIENT_DOCS_MSG, retrieve_documents


def query_sap_docs(query: str, top_k: int = 4, source_filter: str | None = None) -> dict[str, Any]:
    """Query ChromaDB for SAP US Payroll documentation and return structured citations."""
    passages = retrieve_documents(query=query, top_k=top_k, source_filter=source_filter)
    if not passages:
        return {
            "found": False,
            "message": INSUFFICIENT_DOCS_MSG,
            "passages": [],
            "citations": [],
        }

    citations = [f"{p['source']} (Page {p['page']}, Section: {p['section']})" for p in passages]
    return {
        "found": True,
        "message": f"Retrieved {len(passages)} relevant passage(s).",
        "passages": passages,
        "citations": citations,
    }
