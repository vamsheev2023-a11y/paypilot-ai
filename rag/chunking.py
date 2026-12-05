"""Section-aware and page-aware text chunking for SAP US Payroll documents."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any


@dataclass
class DocumentChunk:
    """A single indexed text chunk with provenance metadata."""

    chunk_id: str
    text: str
    source: str
    page: int
    section: str
    metadata: dict[str, Any]


_PAGE_MARKER_RE = re.compile(r"\[Page\s+(\d+)\]", re.IGNORECASE)
_HEADING_RE = re.compile(r"^(#{1,4}\s+.+)$", re.MULTILINE)


def chunk_pages(
    pages: list[dict[str, Any]],
    source_name: str,
    chunk_size: int = 800,
    chunk_overlap: int = 150,
) -> list[DocumentChunk]:
    """Split extracted pages into overlapping, section-aware chunks.

    Args:
        pages: List of dicts with keys `page` (int) and `text` (str).
        source_name: Filename or logical document title.
        chunk_size: Target maximum characters per chunk.
        chunk_overlap: Overlap characters between consecutive chunks in a section.
    """
    chunks: list[DocumentChunk] = []
    chunk_idx = 0
    current_section = "General"

    for page_item in pages:
        page_num = int(page_item.get("page", 1))
        raw_text = (page_item.get("text") or "").strip()
        if not raw_text:
            continue

        # Split by markdown headings when present to preserve section boundaries
        parts = _HEADING_RE.split(raw_text)
        sections: list[tuple[str, str]] = []
        buffer_heading = current_section

        for part in parts:
            stripped = part.strip()
            if not stripped:
                continue
            if _HEADING_RE.match(stripped):
                buffer_heading = stripped.lstrip("# ").strip()
                current_section = buffer_heading
            else:
                sections.append((buffer_heading, stripped))

        if not sections:
            sections = [(current_section, raw_text)]

        for sec_title, sec_text in sections:
            for piece in _split_with_overlap(sec_text, chunk_size, chunk_overlap):
                chunk_idx += 1
                full_text = f"[{sec_title}] {piece}" if sec_title else piece
                chunks.append(
                    DocumentChunk(
                        chunk_id=f"{source_name}::p{page_num}::c{chunk_idx}",
                        text=full_text,
                        source=source_name,
                        page=page_num,
                        section=sec_title,
                        metadata={
                            "source": source_name,
                            "page": page_num,
                            "section": sec_title,
                        },
                    )
                )

    return chunks


def split_markdown_with_page_markers(text: str) -> list[dict[str, Any]]:
    """Parse a markdown/text document containing `[Page N]` markers into page dicts."""
    matches = list(_PAGE_MARKER_RE.finditer(text))
    if not matches:
        return [{"page": 1, "text": text}]

    pages: list[dict[str, Any]] = []
    for idx, match in enumerate(matches):
        page_num = int(match.group(1))
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        body = text[start:end].strip()
        if body:
            pages.append({"page": page_num, "text": body})
    return pages or [{"page": 1, "text": text}]


def _split_with_overlap(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Split text on paragraph/sentence boundaries with configurable overlap."""
    if len(text) <= chunk_size:
        return [text]

    step = max(100, chunk_size - max(0, chunk_overlap))
    results: list[str] = []
    start = 0
    while start < len(text):
        end = min(len(text), start + chunk_size)
        if end < len(text):
            # Prefer breaking at newline or space
            nl = text.rfind("\n", start + step // 2, end)
            sp = text.rfind(" ", start + step // 2, end)
            cut = max(nl, sp)
            if cut > start:
                end = cut
        piece = text[start:end].strip()
        if piece:
            results.append(piece)
        if end >= len(text):
            break
        start = max(start + 1, end - chunk_overlap)
    return results
