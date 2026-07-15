"""FastAPI application — REST endpoints for document processing and querying."""
from __future__ import annotations
import json
import tempfile
from pathlib import Path
from fastapi import FastAPI, UploadFile, File, HTTPException, Query
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from doc_intel.pipeline import process_document, process_batch
from doc_intel.rag.query import answer
from doc_intel.config import validate

validate()

app = FastAPI(
    title="doc-intel",
    description="Enterprise document extraction pipeline — Claude API + Qdrant",
    version="1.0.0",
)


class QueryRequest(BaseModel):
    question: str
    top_k: int = 5
    doc_type: str | None = None


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/documents/extract")
async def extract_document(
    file: UploadFile = File(...),
    force_type: str | None = Query(None, description="contract|invoice|compliance_report|generic"),
    index: bool = Query(True, description="Index document chunks for RAG queries"),
):
    """Upload a document and extract structured data from it."""
    suffix = Path(file.filename).suffix.lower()
    if suffix not in (".pdf", ".txt", ".md", ".csv"):
        raise HTTPException(400, f"Unsupported file type: {suffix}")

    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name

    try:
        result = process_document(tmp_path, force_type=force_type, index=index)
        result.filename = file.filename
    except Exception as e:
        raise HTTPException(500, str(e))
    finally:
        Path(tmp_path).unlink(missing_ok=True)

    return result.model_dump()


@app.post("/documents/batch")
async def extract_batch(
    files: list[UploadFile] = File(...),
    force_type: str | None = Query(None),
    index: bool = Query(True),
):
    """Upload multiple documents and extract structured data from all of them."""
    tmp_paths = []
    try:
        for f in files:
            suffix = Path(f.filename).suffix.lower()
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
                tmp.write(await f.read())
                tmp_paths.append((tmp.name, f.filename))

        results = process_batch(
            [p for p, _ in tmp_paths],
            force_type=force_type,
            index=index,
        )
        for result, (_, original_name) in zip(results, tmp_paths):
            result.filename = original_name

    finally:
        for tmp_path, _ in tmp_paths:
            Path(tmp_path).unlink(missing_ok=True)

    return [r.model_dump() for r in results]


@app.post("/query")
def query_documents(req: QueryRequest):
    """Answer a question over all indexed documents using RAG."""
    try:
        result = answer(req.question, top_k=req.top_k, doc_type=req.doc_type)
    except Exception as e:
        raise HTTPException(500, str(e))
    return result
