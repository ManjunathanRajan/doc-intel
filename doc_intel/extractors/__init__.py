"""Claude-powered extraction — classify + extract with confidence scores."""
from __future__ import annotations
import json
import anthropic
from doc_intel.config import ANTHROPIC_API_KEY, CLAUDE_MODEL
from doc_intel.models import (
    ClassificationResult, DocumentType,
    ContractExtraction, InvoiceExtraction,
    ComplianceExtraction, GenericExtraction,
)

_client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)

_CACHED_CLASSIFY_SYSTEM = [{"type": "text", "text": (
    "You are a document classification expert. Classify enterprise documents accurately. "
    "Return only valid JSON matching the requested schema."
), "cache_control": {"type": "ephemeral"}}]

_CACHED_EXTRACT_SYSTEM = [{"type": "text", "text": (
    "You are an enterprise document data extraction specialist. "
    "Extract structured data from documents with high accuracy. "
    "For each field, assess your confidence: high (clearly stated), "
    "medium (inferred or partially stated), low (guessed or absent). "
    "Return only valid JSON matching the requested schema. "
    "Use empty string for missing text fields, empty list for missing lists."
), "cache_control": {"type": "ephemeral"}}]


def classify(text: str) -> ClassificationResult:
    """Classify document type using Claude structured output."""
    prompt = (
        "Classify this document. Return JSON with exactly these fields:\n"
        '{"doc_type": "contract|invoice|compliance_report|generic", '
        '"confidence": "high|medium|low", "reasoning": "one sentence"}\n\n'
        f"Document (first 2000 chars):\n{text[:2000]}"
    )
    response = _client.messages.create(
        model=CLAUDE_MODEL,
        max_tokens=256,
        system=_CACHED_CLASSIFY_SYSTEM,
        messages=[{"role": "user", "content": prompt}],
    )
    text_out = response.content[0].text.strip()
    if text_out.startswith("```"):
        text_out = text_out.split("```")[1].lstrip("json").strip()
    data = json.loads(text_out)
    return ClassificationResult(**data)


def _extract_contract(text: str) -> ContractExtraction:
    prompt = (
        "Extract structured data from this contract. Return JSON with exactly these fields:\n"
        "{\n"
        '  "parties": [{"name": "", "role": "", "address": ""}],\n'
        '  "effective_date": "",\n'
        '  "expiry_date": "",\n'
        '  "contract_value": "",\n'
        '  "payment_terms": "",\n'
        '  "governing_law": "",\n'
        '  "termination_clause": "",\n'
        '  "key_obligations": [""],\n'
        '  "penalty_clauses": [""],\n'
        '  "confidence_scores": {"parties": "high|medium|low", "payment_terms": "high|medium|low", ...},\n'
        '  "flags": ["any unusual or high-risk clauses"]\n'
        "}\n\n"
        f"Contract text:\n{text[:6000]}"
    )
    response = _client.messages.create(
        model=CLAUDE_MODEL,
        max_tokens=2048,
        system=_CACHED_EXTRACT_SYSTEM,
        messages=[{"role": "user", "content": prompt}],
    )
    text_out = response.content[0].text.strip()
    if text_out.startswith("```"):
        text_out = text_out.split("```")[1].lstrip("json").strip()
    return ContractExtraction(**json.loads(text_out))


def _extract_invoice(text: str) -> InvoiceExtraction:
    prompt = (
        "Extract structured data from this invoice. Return JSON with exactly these fields:\n"
        "{\n"
        '  "invoice_number": "",\n'
        '  "invoice_date": "",\n'
        '  "due_date": "",\n'
        '  "vendor_name": "",\n'
        '  "vendor_address": "",\n'
        '  "bill_to": "",\n'
        '  "line_items": [{"description": "", "quantity": "", "unit_price": "", "total": ""}],\n'
        '  "subtotal": "",\n'
        '  "tax": "",\n'
        '  "total": "",\n'
        '  "currency": "USD",\n'
        '  "payment_method": "",\n'
        '  "confidence_scores": {"invoice_number": "high|medium|low", "total": "high|medium|low", ...}\n'
        "}\n\n"
        f"Invoice text:\n{text[:4000]}"
    )
    response = _client.messages.create(
        model=CLAUDE_MODEL,
        max_tokens=1024,
        system=_CACHED_EXTRACT_SYSTEM,
        messages=[{"role": "user", "content": prompt}],
    )
    text_out = response.content[0].text.strip()
    if text_out.startswith("```"):
        text_out = text_out.split("```")[1].lstrip("json").strip()
    return InvoiceExtraction(**json.loads(text_out))


def _extract_compliance(text: str) -> ComplianceExtraction:
    prompt = (
        "Extract structured data from this compliance report. Return JSON with exactly these fields:\n"
        "{\n"
        '  "report_title": "",\n'
        '  "report_date": "",\n'
        '  "organization": "",\n'
        '  "auditor": "",\n'
        '  "scope": "",\n'
        '  "overall_rating": "",\n'
        '  "findings": [{"finding_id": "", "description": "", "severity": "critical|high|medium|low|info", "recommendation": ""}],\n'
        '  "summary": "",\n'
        '  "confidence_scores": {"organization": "high|medium|low", "findings": "high|medium|low"}\n'
        "}\n\n"
        f"Report text:\n{text[:6000]}"
    )
    response = _client.messages.create(
        model=CLAUDE_MODEL,
        max_tokens=2048,
        system=_CACHED_EXTRACT_SYSTEM,
        messages=[{"role": "user", "content": prompt}],
    )
    text_out = response.content[0].text.strip()
    if text_out.startswith("```"):
        text_out = text_out.split("```")[1].lstrip("json").strip()
    return ComplianceExtraction(**json.loads(text_out))


def _extract_generic(text: str, schema: dict | None = None) -> GenericExtraction:
    schema_hint = ""
    if schema:
        schema_hint = f"Extract these specific fields: {json.dumps(schema)}\n\n"
    prompt = (
        f"{schema_hint}"
        "Extract all structured data from this document. Return JSON with exactly these fields:\n"
        '{"fields": {"field_name": "value", ...}, '
        '"confidence_scores": {"field_name": "high|medium|low", ...}, '
        '"raw_summary": "2-3 sentence summary of the document"}\n\n'
        f"Document text:\n{text[:5000]}"
    )
    response = _client.messages.create(
        model=CLAUDE_MODEL,
        max_tokens=1024,
        system=_CACHED_EXTRACT_SYSTEM,
        messages=[{"role": "user", "content": prompt}],
    )
    text_out = response.content[0].text.strip()
    if text_out.startswith("```"):
        text_out = text_out.split("```")[1].lstrip("json").strip()
    return GenericExtraction(**json.loads(text_out))


def extract(
    text: str,
    doc_type: DocumentType,
    schema: dict | None = None,
) -> ContractExtraction | InvoiceExtraction | ComplianceExtraction | GenericExtraction:
    """Route to the correct extractor based on doc_type."""
    if doc_type == "contract":
        return _extract_contract(text)
    if doc_type == "invoice":
        return _extract_invoice(text)
    if doc_type == "compliance_report":
        return _extract_compliance(text)
    return _extract_generic(text, schema)
