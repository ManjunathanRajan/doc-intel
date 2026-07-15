"""Main pipeline — orchestrates ingest → classify → extract → index."""
from __future__ import annotations
import uuid
from pathlib import Path
from doc_intel.ingestion import load_document, chunk_text
from doc_intel.extractors import classify, extract
from doc_intel.models import DocumentResult
from doc_intel import rag
from doc_intel.config import CHUNK_SIZE, CHUNK_OVERLAP


def process_document(
    path: str | Path,
    schema: dict | None = None,
    force_type: str | None = None,
    index: bool = True,
) -> DocumentResult:
    """Full pipeline: load → classify → extract → index.

    Args:
        path: Path to document (PDF, TXT, MD, CSV).
        schema: Optional field schema for generic extraction (dict of field: description).
        force_type: Skip classification and use this doc type directly.
        index: Whether to index chunks in Qdrant for RAG queries.
    """
    path = Path(path)
    doc_id = str(uuid.uuid4())[:8]

    # 1. Load
    text, page_count = load_document(path)

    # 2. Classify
    if force_type:
        doc_type = force_type
        classification_confidence = "high"
    else:
        classification = classify(text)
        doc_type = classification.doc_type
        classification_confidence = classification.confidence

    # 3. Extract
    extraction = extract(text, doc_type, schema=schema)

    # 4. Index for RAG
    if index:
        chunks = chunk_text(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP)
        rag.index_document(
            doc_id=doc_id,
            filename=path.name,
            doc_type=doc_type,
            chunks=chunks,
        )

    return DocumentResult(
        doc_id=doc_id,
        filename=path.name,
        doc_type=doc_type,
        classification_confidence=classification_confidence,
        extraction=extraction,
        page_count=page_count,
        char_count=len(text),
    )


def process_batch(
    paths: list[str | Path],
    schema: dict | None = None,
    force_type: str | None = None,
    index: bool = True,
) -> list[DocumentResult]:
    """Process multiple documents. Returns results in order; errors included as notes."""
    results = []
    for path in paths:
        try:
            result = process_document(path, schema=schema, force_type=force_type, index=index)
        except Exception as e:
            result = DocumentResult(
                doc_id="error",
                filename=str(Path(path).name),
                doc_type="generic",
                classification_confidence="low",
                extraction=__import__("doc_intel.models", fromlist=["GenericExtraction"]).GenericExtraction(),
                processing_note=f"Error: {e}",
            )
        results.append(result)
    return results
