"""
Document Loader
Reads files from a directory (or a list of paths) and returns
normalised Document objects ready for chunking.

Supported formats: .txt  .pdf  .docx  .md  .csv  .json
"""
from __future__ import annotations

import csv
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Generator, List, Optional

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────
# Data model
# ──────────────────────────────────────────────

@dataclass
class Document:
    """A single unit of text with provenance metadata."""
    content: str
    source: str                         # absolute file path
    page: Optional[int] = None          # page number (PDFs)
    metadata: dict = field(default_factory=dict)

    def __repr__(self) -> str:
        preview = self.content[:80].replace("\n", " ")
        return f"Document(source={Path(self.source).name!r}, preview={preview!r})"


# ──────────────────────────────────────────────
# Per-format loaders
# ──────────────────────────────────────────────

def _load_txt(path: Path) -> List[Document]:
    text = path.read_text(encoding="utf-8", errors="replace").strip()
    if not text:
        return []
    return [Document(content=text, source=str(path))]


def _load_md(path: Path) -> List[Document]:
    return _load_txt(path)


def _load_pdf(path: Path) -> List[Document]:
    try:
        import pypdf  # type: ignore
    except ImportError:
        raise ImportError("Install pypdf:  pip install pypdf")

    docs: List[Document] = []
    reader = pypdf.PdfReader(str(path))
    for i, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            docs.append(Document(content=text, source=str(path), page=i))
    return docs


def _load_docx(path: Path) -> List[Document]:
    try:
        from docx import Document as DocxDoc  # type: ignore
    except ImportError:
        raise ImportError("Install python-docx:  pip install python-docx")

    doc = DocxDoc(str(path))
    paragraphs = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
    text = "\n\n".join(paragraphs)
    if not text:
        return []
    return [Document(content=text, source=str(path))]


def _load_csv(path: Path) -> List[Document]:
    rows: List[str] = []
    with path.open(newline="", encoding="utf-8", errors="replace") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            rows.append("  |  ".join(f"{k}: {v}" for k, v in row.items()))
    if not rows:
        return []
    text = "\n".join(rows)
    return [Document(content=text, source=str(path), metadata={"format": "csv"})]


def _load_json(path: Path) -> List[Document]:
    data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    text = json.dumps(data, indent=2, ensure_ascii=False)
    return [Document(content=text, source=str(path), metadata={"format": "json"})]


_LOADERS = {
    ".txt":  _load_txt,
    ".md":   _load_md,
    ".pdf":  _load_pdf,
    ".docx": _load_docx,
    ".csv":  _load_csv,
    ".json": _load_json,
}


# ──────────────────────────────────────────────
# Public API
# ──────────────────────────────────────────────

class DocumentLoader:
    """
    Load documents from a directory or an explicit list of file paths.

    Parameters
    ----------
    supported_extensions : tuple
        File types to include (default: all supported types).
    recursive : bool
        Whether to walk sub-directories.
    """

    def __init__(
        self,
        supported_extensions: tuple = tuple(_LOADERS.keys()),
        recursive: bool = True,
    ) -> None:
        self.supported_extensions = supported_extensions
        self.recursive = recursive

    # ── directory ──────────────────────────────

    def load_directory(self, directory: str | Path) -> List[Document]:
        """
        Recursively (or not) load all supported files from *directory*.

        Returns a flat list of Document objects.
        """
        directory = Path(directory)
        if not directory.is_dir():
            raise NotADirectoryError(f"Not a directory: {directory}")

        all_docs: List[Document] = []
        glob_fn = directory.rglob if self.recursive else directory.glob
        for ext in self.supported_extensions:
            for path in glob_fn(f"*{ext}"):
                try:
                    docs = self._load_file(path)
                    all_docs.extend(docs)
                    logger.info("Loaded %d doc(s) from %s", len(docs), path.name)
                except Exception as exc:                     # noqa: BLE001
                    logger.warning("Skipping %s — %s", path.name, exc)

        logger.info("Total documents loaded: %d", len(all_docs))
        return all_docs

    # ── explicit paths ──────────────────────────

    def load_files(self, paths: List[str | Path]) -> List[Document]:
        """Load documents from an explicit list of file paths."""
        all_docs: List[Document] = []
        for p in paths:
            try:
                all_docs.extend(self._load_file(Path(p)))
            except Exception as exc:                         # noqa: BLE001
                logger.warning("Skipping %s — %s", p, exc)
        return all_docs

    # ── single file ─────────────────────────────

    def _load_file(self, path: Path) -> List[Document]:
        ext = path.suffix.lower()
        if ext not in _LOADERS:
            raise ValueError(f"Unsupported file type: {ext}")
        loader_fn = _LOADERS[ext]
        return loader_fn(path)

    # ── streaming (large directories) ───────────

    def stream_directory(self, directory: str | Path) -> Generator[Document, None, None]:
        """Memory-efficient generator version of load_directory."""
        directory = Path(directory)
        glob_fn = directory.rglob if self.recursive else directory.glob
        for ext in self.supported_extensions:
            for path in glob_fn(f"*{ext}"):
                try:
                    yield from self._load_file(path)
                except Exception as exc:                     # noqa: BLE001
                    logger.warning("Skipping %s — %s", path.name, exc)