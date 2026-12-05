"""PDF and document ingestion pipeline into ChromaDB."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import chromadb

from rag.chunking import DocumentChunk, chunk_pages, split_markdown_with_page_markers
from rag.embeddings import get_embedding_service
from utils.config import BASE_DIR, load_config
from utils.logging_config import logger

COLLECTION_NAME = "sap_us_payroll_docs"


def get_chroma_collection(persist_dir: str | None = None):
    """Return or create the persistent ChromaDB collection."""
    cfg = load_config()
    target_dir = persist_dir or cfg.chroma_persist_dir
    Path(target_dir).mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=target_dir)
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def extract_pdf_pages(file_bytes: bytes) -> list[dict[str, Any]]:
    """Extract table-aware markdown/text per page from PDF bytes using PyMuPDF / pymupdf4llm."""
    import fitz

    doc = fitz.open(stream=file_bytes, filetype="pdf")
    pages: list[dict[str, Any]] = []
    try:
        try:
            import pymupdf4llm

            md_pages = pymupdf4llm.to_markdown(doc, page_chunks=True)
            for idx, page_obj in enumerate(md_pages, start=1):
                text = (page_obj.get("text") or "").strip()
                page_num = int(page_obj.get("metadata", {}).get("page", idx))
                if text:
                    pages.append({"page": page_num, "text": text})
        except Exception:
            for idx, page in enumerate(doc, start=1):
                text = page.get_text("text").strip()
                if text:
                    pages.append({"page": idx, "text": text})
    finally:
        doc.close()
    return pages


def index_chunks(
    chunks: list[DocumentChunk],
    persist_dir: str | None = None,
    replace_source: bool = True,
) -> int:
    """Embed and upsert DocumentChunks into ChromaDB."""
    if not chunks:
        return 0

    collection = get_chroma_collection(persist_dir=persist_dir)
    if replace_source:
        sources = {c.source for c in chunks}
        for src in sources:
            try:
                collection.delete(where={"source": src})
            except Exception:
                pass

    embedder = get_embedding_service()
    embeddings = embedder.embed_texts([c.text for c in chunks])

    collection.upsert(
        ids=[c.chunk_id for c in chunks],
        documents=[c.text for c in chunks],
        embeddings=embeddings,
        metadatas=[c.metadata for c in chunks],
    )
    logger.info("Indexed %d chunks into ChromaDB collection '%s'.", len(chunks), COLLECTION_NAME)
    return len(chunks)


def ingest_pdf_bytes(
    filename: str,
    file_bytes: bytes,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
    persist_dir: str | None = None,
) -> int:
    """Extract, chunk, and index an uploaded PDF document."""
    cfg = load_config()
    pages = extract_pdf_pages(file_bytes)
    chunks = chunk_pages(
        pages=pages,
        source_name=filename,
        chunk_size=chunk_size or cfg.chunk_size,
        chunk_overlap=chunk_overlap or cfg.chunk_overlap,
    )
    return index_chunks(chunks, persist_dir=persist_dir)


def ingest_sample_knowledge_base(persist_dir: str | None = None, force: bool = False) -> int:
    """Index the built-in SAP US Payroll reference guide if collection is empty (or force=True)."""
    collection = get_chroma_collection(persist_dir=persist_dir)
    if not force and collection.count() > 0:
        return 0

    ref_path = BASE_DIR / "data" / "sap_us_payroll_reference.md"
    if not ref_path.exists():
        return 0

    cfg = load_config()
    text = ref_path.read_text(encoding="utf-8")
    pages = split_markdown_with_page_markers(text)
    chunks = chunk_pages(
        pages=pages,
        source_name=ref_path.name,
        chunk_size=cfg.chunk_size,
        chunk_overlap=cfg.chunk_overlap,
    )
    return index_chunks(chunks, persist_dir=persist_dir)


def list_indexed_documents(persist_dir: str | None = None) -> list[dict[str, Any]]:
    """Return summary of indexed documents and chunk counts."""
    collection = get_chroma_collection(persist_dir=persist_dir)
    data = collection.get(include=["metadatas"])
    metadatas = data.get("metadatas") or []
    counts: dict[str, dict[str, Any]] = {}
    for meta in metadatas:
        if not meta:
            continue
        src = str(meta.get("source", "Unknown"))
        page = int(meta.get("page", 1))
        entry = counts.setdefault(src, {"source": src, "chunks": 0, "pages": set()})
        entry["chunks"] += 1
        entry["pages"].add(page)

    return [
        {"source": v["source"], "chunks": v["chunks"], "pages": len(v["pages"])}
        for v in sorted(counts.values(), key=lambda x: x["source"])
    ]


def delete_document(source_name: str, persist_dir: str | None = None) -> None:
    """Remove all chunks belonging to a specific source document."""
    collection = get_chroma_collection(persist_dir=persist_dir)
    collection.delete(where={"source": source_name})
    logger.info("Deleted document '%s' from ChromaDB.", source_name)
