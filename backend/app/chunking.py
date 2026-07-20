from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DocumentChunk:
    chunk_id: str
    text: str
    source: str
    section: str | None

    @property
    def metadata(self) -> dict[str, str | None]:
        return {
            "chunk_id": self.chunk_id,
            "source": self.source,
            "section": self.section,
        }


def load_markdown_documents(raw_dir: Path) -> dict[str, str]:
    documents: dict[str, str] = {}
    for path in sorted(raw_dir.glob("*.md")):
        documents[path.name] = path.read_text(encoding="utf-8")
    return documents


def chunk_documents(
    documents: dict[str, str],
    strategy: str = "section",
    chunk_size: int = 120,
    overlap: int = 25,
) -> list[DocumentChunk]:
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    chunks: list[DocumentChunk] = []
    for source, text in documents.items():
        if strategy == "fixed":
            chunks.extend(_chunk_text(source, None, _strip_markdown(text), chunk_size, overlap))
        elif strategy == "section":
            for section_title, section_text in _split_sections(text):
                chunks.extend(
                    _chunk_text(source, section_title, section_text, chunk_size, overlap)
                )
        else:
            raise ValueError(f"Unsupported chunking strategy: {strategy}")
    return chunks


def _split_sections(markdown: str) -> list[tuple[str | None, str]]:
    sections: list[tuple[str | None, list[str]]] = []
    current_title: str | None = None
    current_lines: list[str] = []

    for line in markdown.splitlines():
        heading = re.match(r"^(#{1,3})\s+(.+)$", line.strip())
        if heading:
            if current_lines:
                sections.append((current_title, current_lines))
            current_title = heading.group(2).strip()
            current_lines = []
            continue
        current_lines.append(line)

    if current_lines:
        sections.append((current_title, current_lines))

    cleaned: list[tuple[str | None, str]] = []
    for title, lines in sections:
        text = _strip_markdown("\n".join(lines))
        if text:
            cleaned.append((title, text))
    return cleaned


def _chunk_text(
    source: str,
    section: str | None,
    text: str,
    chunk_size: int,
    overlap: int,
) -> list[DocumentChunk]:
    words = text.split()
    if not words:
        return []

    chunks: list[DocumentChunk] = []
    start = 0
    chunk_number = 0
    step = chunk_size - overlap
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk_words = words[start:end]
        chunk_id = f"{source}:{section or 'document'}:{chunk_number}"
        chunks.append(
            DocumentChunk(
                chunk_id=chunk_id,
                text=" ".join(chunk_words),
                source=source,
                section=section,
            )
        )
        if end == len(words):
            break
        start += step
        chunk_number += 1
    return chunks


def _strip_markdown(text: str) -> str:
    text = re.sub(r"`([^`]+)`", r"\1", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"[*_>#-]+", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()
