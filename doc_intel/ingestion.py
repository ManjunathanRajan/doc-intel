"""PDF and text ingestion — extract raw text from documents."""
from __future__ import annotations
from pathlib import Path


def load_pdf(path: str | Path) -> tuple[str, int]:
    """Extract text from PDF. Returns (text, page_count)."""
    import pdfplumber
    pages = []
    with pdfplumber.open(str(path)) as pdf:
        page_count = len(pdf.pages)
        for page in pdf.pages:
            text = page.extract_text()
            if text:
                pages.append(text)
    return "\n\n".join(pages), page_count


def load_text(path: str | Path) -> tuple[str, int]:
    """Load plain text file."""
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    return text, 1


def load_document(path: str | Path) -> tuple[str, int]:
    """Auto-detect format and load. Returns (text, page_count)."""
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix == ".pdf":
        return load_pdf(p)
    if suffix in (".txt", ".md", ".csv"):
        return load_text(p)
    raise ValueError(f"Unsupported file type: {suffix}. Supported: .pdf .txt .md .csv")


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 100) -> list[str]:
    """Split text into overlapping chunks for RAG indexing."""
    if not text.strip():
        return []
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    for para in paragraphs:
        if current_len + len(para) > chunk_size and current:
            chunks.append("\n\n".join(current))
            # keep overlap: drop paragraphs from front until under overlap size
            while current and current_len > overlap:
                removed = current.pop(0)
                current_len -= len(removed)
        current.append(para)
        current_len += len(para)

    if current:
        chunks.append("\n\n".join(current))

    return chunks
