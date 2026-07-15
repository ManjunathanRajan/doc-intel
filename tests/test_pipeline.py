"""Tests for models, ingestion, pipeline logic."""
from __future__ import annotations
import pytest
from doc_intel.models import (
    ContractExtraction, InvoiceExtraction,
    ComplianceExtraction, GenericExtraction,
    DocumentResult, ClassificationResult,
)
from doc_intel.ingestion import chunk_text


# ── model tests ───────────────────────────────────────────────────────────────

def test_contract_extraction_defaults():
    c = ContractExtraction()
    assert c.parties == []
    assert c.key_obligations == []
    assert c.flags == []


def test_invoice_extraction_defaults():
    inv = InvoiceExtraction()
    assert inv.currency == "USD"
    assert inv.line_items == []


def test_compliance_finding_severity_default():
    from doc_intel.models import ComplianceFinding
    f = ComplianceFinding(description="Missing access logs")
    assert f.severity == "medium"


def test_document_result_valid():
    result = DocumentResult(
        doc_id="abc123",
        filename="test.pdf",
        doc_type="invoice",
        classification_confidence="high",
        extraction=InvoiceExtraction(invoice_number="INV-001", total="$1,500"),
        page_count=2,
        char_count=3000,
    )
    assert result.doc_id == "abc123"
    assert result.extraction.invoice_number == "INV-001"


def test_classification_result_valid():
    r = ClassificationResult(doc_type="contract", confidence="high", reasoning="Contains party clauses")
    assert r.doc_type == "contract"


# ── ingestion tests ───────────────────────────────────────────────────────────

def test_chunk_text_basic():
    text = "\n\n".join([f"Paragraph {i} with some content." for i in range(20)])
    chunks = chunk_text(text, chunk_size=200, overlap=50)
    assert len(chunks) > 1
    for chunk in chunks:
        assert len(chunk) > 0


def test_chunk_text_empty():
    assert chunk_text("") == []
    assert chunk_text("   ") == []


def test_chunk_text_single_paragraph():
    text = "Just one paragraph here."
    chunks = chunk_text(text, chunk_size=500)
    assert len(chunks) == 1
    assert chunks[0] == text


def test_chunk_text_respects_size():
    long_para = "word " * 200
    text = long_para
    chunks = chunk_text(text, chunk_size=100, overlap=20)
    assert len(chunks) >= 1


# ── embed mock test ───────────────────────────────────────────────────────────

def test_embed_returns_correct_dim():
    from doc_intel.rag import _embed, EMBED_DIM
    from doc_intel.config import EMBED_DIM as DIM
    vecs = _embed(["hello world", "test document"])
    assert len(vecs) == 2
    assert len(vecs[0]) == DIM
    assert all(isinstance(v, float) for v in vecs[0])


def test_embed_deterministic():
    from doc_intel.rag import _embed
    v1 = _embed(["same text"])[0]
    v2 = _embed(["same text"])[0]
    assert v1 == v2


# ── pipeline tests (mocked Claude) ───────────────────────────────────────────

def test_process_document_mocked(tmp_path):
    """Pipeline runs end-to-end with mocked Claude calls."""
    from unittest.mock import patch, MagicMock
    import json

    doc = tmp_path / "invoice.txt"
    doc.write_text("INVOICE\nVendor: Acme Corp\nTotal: $500\nDate: 2026-01-15")

    classify_response = MagicMock()
    classify_response.content = [MagicMock(text=json.dumps({
        "doc_type": "invoice",
        "confidence": "high",
        "reasoning": "Contains invoice fields",
    }))]

    extract_response = MagicMock()
    extract_response.content = [MagicMock(text=json.dumps({
        "invoice_number": "INV-001",
        "invoice_date": "2026-01-15",
        "due_date": "",
        "vendor_name": "Acme Corp",
        "vendor_address": "",
        "bill_to": "",
        "line_items": [],
        "subtotal": "$500",
        "tax": "",
        "total": "$500",
        "currency": "USD",
        "payment_method": "",
        "confidence_scores": {"invoice_number": "high", "total": "high"},
    }))]

    with patch("doc_intel.extractors._client") as mock_client, \
         patch("doc_intel.rag.index_document", return_value=3):
        mock_client.messages.create.side_effect = [classify_response, extract_response]
        from doc_intel.pipeline import process_document
        result = process_document(doc, index=True)

    assert result.doc_type == "invoice"
    assert result.extraction.vendor_name == "Acme Corp"
    assert result.extraction.total == "$500"
    assert result.page_count == 1


def test_process_document_force_type(tmp_path):
    """force_type skips classification."""
    from unittest.mock import patch, MagicMock
    import json

    doc = tmp_path / "report.txt"
    doc.write_text("Compliance Report\nOrganization: TechCorp\nFindings: 3 issues found.")

    extract_response = MagicMock()
    extract_response.content = [MagicMock(text=json.dumps({
        "report_title": "Compliance Report",
        "report_date": "",
        "organization": "TechCorp",
        "auditor": "",
        "scope": "",
        "overall_rating": "",
        "findings": [{"finding_id": "F-001", "description": "3 issues found", "severity": "medium", "recommendation": ""}],
        "summary": "3 compliance issues identified.",
        "confidence_scores": {"organization": "high"},
    }))]

    with patch("doc_intel.extractors._client") as mock_client, \
         patch("doc_intel.rag.index_document", return_value=2):
        mock_client.messages.create.return_value = extract_response
        from doc_intel.pipeline import process_document
        result = process_document(doc, force_type="compliance_report", index=True)

    # classification was skipped — should only call extract once
    assert mock_client.messages.create.call_count == 1
    assert result.doc_type == "compliance_report"
