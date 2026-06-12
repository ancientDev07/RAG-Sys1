"""
Preprocessor
Sits between DocumentLoader and TextChunker.

Two jobs
--------
1. CLEAN   — strip noise that wastes embedding capacity and corrupts chunks
             (page numbers, headers/footers, HTML tags, bad whitespace, junk chars)

2. STRUCTURE — convert cleaned text to consistent Markdown or JSON so the
               chunker splits at logical boundaries and the LLM can cite sections

Usage
-----
    from rag.preprocessor import Preprocessor

    pre = Preprocessor(output_format="markdown")   # or "json" or "plain"
    clean_docs = pre.process(raw_docs)
"""
from __future__ import annotations

import json
import logging
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

from rag.loader import Document

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────
# Cleaned document model
# ──────────────────────────────────────────────

@dataclass
class CleanDocument:
    """
    A Document after cleaning + structuring.
    Carries richer metadata for citation and filtering.
    """
    content: str                        # clean, structured text
    source: str
    title: str = ""                     # inferred from first heading or filename
    section: str = ""                   # top-level section heading (if found)
    page: Optional[int] = None
    format: str = "plain"               # "markdown" | "json" | "plain"
    metadata: dict = field(default_factory=dict)

    def to_document(self) -> Document:
        """Convert back to a plain Document for the chunker."""
        return Document(
            content=self.content,
            source=self.source,
            page=self.page,
            metadata={
                **self.metadata,
                "title": self.title,
                "section": self.section,
                "format": self.format,
            },
        )


# ──────────────────────────────────────────────
# Cleaning helpers
# ──────────────────────────────────────────────

# Patterns that contribute zero meaning to retrieval
_NOISE_PATTERNS: list[tuple[str, str]] = [
    # Page numbers:  "Page 3 of 12"  /  "- 3 -"  /  "3 | 12"
    (r"(?i)\bpage\s+\d+\s+of\s+\d+\b", ""),
    (r"(?m)^\s*[-–]\s*\d+\s*[-–]\s*$", ""),
    (r"(?m)^\s*\d+\s*\|\s*\d+\s*$", ""),
    (r"(?m)^\s*\d+\s*$", ""),           # lone page number on its own line

    # Common footer/header boilerplate
    (r"(?i)confidential|all rights reserved|proprietary", ""),
    (r"(?i)©\s*\d{4}.*?(?:\n|$)", ""),  # © 2023 Company Name
    (r"(?i)printed\s+on.*?(?:\n|$)", ""),

    # HTML / XML tags
    (r"<[^>]+>", " "),

    # Non-breaking spaces and other special whitespace
    (r"[\xa0\u200b\u200c\u200d\ufeff]", " "),

    # Horizontal dividers  ----  ====  ....
    (r"(?m)^[\-=_.]{3,}\s*$", ""),

    # Repeated punctuation noise: "...........", "- - - - -"
    (r"([.\-_])\1{3,}", ""),

    # Null bytes and other non-printable control chars (keep \n \t)
    (r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", ""),
]

_COMPILED_NOISE = [(re.compile(p), r) for p, r in _NOISE_PATTERNS]


def clean_text(text: str) -> str:
    """
    Apply all noise-removal patterns then normalise whitespace.
    """
    # 1. Unicode normalisation (NFC): fix accented chars, ligatures, etc.
    text = unicodedata.normalize("NFC", text)

    # 2. Remove noise patterns
    for pattern, replacement in _COMPILED_NOISE:
        text = pattern.sub(replacement, text)

    # 3. Collapse runs of spaces (but keep newlines)
    text = re.sub(r"[^\S\n]+", " ", text)

    # 4. Collapse more than 2 consecutive blank lines → single blank line
    text = re.sub(r"\n{3,}", "\n\n", text)

    # 5. Strip leading/trailing whitespace per line
    lines = [line.strip() for line in text.splitlines()]

    # 6. Remove duplicate adjacent lines (repeated headers/footers)
    deduped: list[str] = []
    for line in lines:
        if not deduped or line != deduped[-1]:
            deduped.append(line)

    return "\n".join(deduped).strip()

# ──────────────────────────────────────────────
# Structuring helpers
# ──────────────────────────────────────────────

def _infer_title(text: str, source: str) -> str:
    """Try to extract a title from the first meaningful line."""
    for line in text.splitlines():
        line = line.strip().lstrip("#").strip()
        if 5 < len(line) < 120 and not line.endswith(":"):
            return line
    return Path(source).stem.replace("_", " ").replace("-", " ").title()


def _infer_section(text: str) -> str:
    """Return the first Markdown heading found, or empty string."""
    for line in text.splitlines():
        if line.startswith("#"):
            return line.lstrip("#").strip()
    return ""


def to_markdown(text: str, title: str = "", source: str = "") -> str:
    """
    Convert plain-text content to structured Markdown.

    Rules applied
    -------------
    - All-caps short lines  → ## heading
    - Lines ending with ':'  → ### sub-heading
    - Lines starting with –/•/*/- → Markdown list items
    - Prepend a metadata comment block for LLM citation
    """
    lines = text.splitlines()
    md_lines: list[str] = []

    if source:
        md_lines.append(f"<!-- source: {Path(source).name} -->")
    if title:
        md_lines.append(f"# {title}")
        md_lines.append("")

    for line in lines:
        stripped = line.strip()
        if not stripped:
            md_lines.append("")
            continue

        # All-caps short line → section heading
        if stripped.isupper() and 3 < len(stripped) < 80:
            md_lines.append(f"\n## {stripped.title()}")
            continue

        # Line ending with ':' and short enough to be a sub-heading
        if stripped.endswith(":") and len(stripped) < 80:
            md_lines.append(f"\n### {stripped}")
            continue

        # Bullet normalisation: –, •, *, ▪ → -
        if re.match(r"^[–•▪\*]\s+", stripped):
            md_lines.append(re.sub(r"^[–•▪\*]\s+", "- ", stripped))
            continue

        md_lines.append(stripped)

    return "\n".join(md_lines).strip()


def to_json_structure(text: str, title: str = "", source: str = "") -> str:
    """
    Convert document text into a JSON string with sections as keys.
    Useful when documents are highly structured (reports, specs, FAQs).

    Output format
    -------------
    {
      "title": "...",
      "source": "...",
      "sections": [
        {"heading": "...", "content": "..."},
        ...
      ]
    }
    """
    sections: list[dict] = []
    current_heading = "Introduction"
    current_lines: list[str] = []

    heading_re = re.compile(r"^(#{1,3}|[A-Z][A-Z\s]{3,}[A-Z])\s*(.*)")

    for line in text.splitlines():
        stripped = line.strip()
        m = heading_re.match(stripped)
        if m and len(stripped) < 100:
            if current_lines:
                sections.append({
                    "heading": current_heading,
                    "content": " ".join(current_lines).strip(),
                })
            current_heading = m.group(2).strip() or stripped
            current_lines = []
        elif stripped:
            current_lines.append(stripped)

    if current_lines:
        sections.append({
            "heading": current_heading,
            "content": " ".join(current_lines).strip(),
        })

    doc = {
        "title": title,
        "source": Path(source).name if source else "",
        "sections": sections,
    }
    return json.dumps(doc, ensure_ascii=False, indent=2)


# ──────────────────────────────────────────────
# Public API
# ──────────────────────────────────────────────

class Preprocessor:
    """
    Clean and optionally structure a list of Document objects.

    Parameters
    ----------
    output_format : 'markdown' | 'json' | 'plain'
        'markdown' — converts to structured MD (best for most docs)
        'json'     — converts to JSON sections (best for reports/specs/FAQs)
        'plain'    — clean only, no structural conversion
    min_content_length : int
        Discard documents whose content is shorter than this after cleaning.
    """

    def __init__(
        self,
        output_format: str = "markdown",
        min_content_length: int = 100,
    ) -> None:
        if output_format not in ("markdown", "json", "plain"):
            raise ValueError("output_format must be 'markdown', 'json', or 'plain'")
        self.output_format = output_format
        self.min_content_length = min_content_length

    def process(self, documents: List[Document]) -> List[Document]:
        """
        Clean + structure a list of raw Document objects.

        Returns a list of Document objects (ready for the chunker).
        """
        results: List[Document] = []
        discarded = 0

        for doc in documents:
            clean_doc = self._process_one(doc)
            if clean_doc is None:
                discarded += 1
                continue
            results.append(clean_doc.to_document())

        logger.info(
            "Preprocessor: %d → %d documents (%d discarded as too short / empty)",
            len(documents), len(results), discarded,
        )
        return results

    def _process_one(self, doc: Document) -> Optional[CleanDocument]:
        # Step 1: Clean
        cleaned = clean_text(doc.content)

        if len(cleaned) < self.min_content_length:
            logger.debug("Discarding short document: %s (%d chars)", doc.source, len(cleaned))
            return None

        # Step 2: Infer title + section
        title = _infer_title(cleaned, doc.source)
        section = _infer_section(cleaned)

        # Step 3: Structure
        if self.output_format == "markdown":
            structured = to_markdown(cleaned, title=title, source=doc.source)
        elif self.output_format == "json":
            structured = to_json_structure(cleaned, title=title, source=doc.source)
        else:
            structured = cleaned

        return CleanDocument(
            content=structured,
            source=doc.source,
            title=title,
            section=section,
            page=doc.page,
            format=self.output_format,
            metadata=doc.metadata,
        )