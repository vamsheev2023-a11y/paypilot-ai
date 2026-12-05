"""Tests for PayPilot AI RAG pipeline (chunking, ingestion, retrieval, empty collection)."""

from __future__ import annotations

from pathlib import Path

from rag.chunking import chunk_pages, split_markdown_with_page_markers
from rag.ingestion import delete_document, ingest_sample_knowledge_base, list_indexed_documents
from rag.retriever import INSUFFICIENT_DOCS_MSG, retrieve_documents


def test_chunk_pages_preserves_metadata():
    pages = [{"page": 2, "text": "## U000 Schema\nU000 calls UBD0, UTX0, and UNN0."}]
    chunks = chunk_pages(pages, source_name="test.pdf", chunk_size=200, chunk_overlap=20)
    assert len(chunks) == 1
    assert chunks[0].source == "test.pdf"
    assert chunks[0].page == 2
    assert chunks[0].section == "U000 Schema"


def test_split_markdown_page_markers():
    text = "[Page 1]\nHello\n[Page 2]\nWorld"
    pages = split_markdown_with_page_markers(text)
    assert len(pages) == 2
    assert pages[0]["page"] == 1
    assert pages[1]["page"] == 2


def test_rag_ingest_retrieve_and_empty_collection(tmp_path: Path):
    chroma_dir = str(tmp_path / "chroma")
    # Empty collection without auto_seed returns []
    empty_res = retrieve_documents("U000 schema", persist_dir=chroma_dir, auto_seed=False)
    assert empty_res == []

    count = ingest_sample_knowledge_base(persist_dir=chroma_dir, force=True)
    assert count > 0

    docs = list_indexed_documents(persist_dir=chroma_dir)
    assert len(docs) == 1
    assert docs[0]["source"] == "sap_us_payroll_reference.md"

    hits = retrieve_documents("U000 schema UTX0 BSI", persist_dir=chroma_dir, auto_seed=False, min_score=0.0)
    assert len(hits) > 0
    assert hits[0]["source"] == "sap_us_payroll_reference.md"

    delete_document("sap_us_payroll_reference.md", persist_dir=chroma_dir)
    assert list_indexed_documents(persist_dir=chroma_dir) == []
    assert INSUFFICIENT_DOCS_MSG.startswith("I could not find sufficient")
