"""Core Pydantic models — extracted data, confidence scores, pipeline results."""
from __future__ import annotations
from typing import Any, Literal
from pydantic import BaseModel, Field
from datetime import date


# ── confidence wrapper ────────────────────────────────────────────────────────

class FieldWithConfidence(BaseModel):
    value: Any
    confidence: Literal["high", "medium", "low"]
    note: str = ""


# ── document classification ───────────────────────────────────────────────────

DocumentType = Literal["contract", "invoice", "compliance_report", "generic"]

class ClassificationResult(BaseModel):
    doc_type: DocumentType
    confidence: Literal["high", "medium", "low"]
    reasoning: str


# ── contract schema ───────────────────────────────────────────────────────────

class ContractParty(BaseModel):
    name: str
    role: str = ""
    address: str = ""

class ContractExtraction(BaseModel):
    parties: list[ContractParty] = Field(default_factory=list)
    effective_date: str = ""
    expiry_date: str = ""
    contract_value: str = ""
    payment_terms: str = ""
    governing_law: str = ""
    termination_clause: str = ""
    key_obligations: list[str] = Field(default_factory=list)
    penalty_clauses: list[str] = Field(default_factory=list)
    confidence_scores: dict[str, str] = Field(default_factory=dict)
    flags: list[str] = Field(default_factory=list, description="Risk flags or unusual clauses")


# ── invoice schema ────────────────────────────────────────────────────────────

class InvoiceLineItem(BaseModel):
    description: str
    quantity: str = ""
    unit_price: str = ""
    total: str = ""

class InvoiceExtraction(BaseModel):
    invoice_number: str = ""
    invoice_date: str = ""
    due_date: str = ""
    vendor_name: str = ""
    vendor_address: str = ""
    bill_to: str = ""
    line_items: list[InvoiceLineItem] = Field(default_factory=list)
    subtotal: str = ""
    tax: str = ""
    total: str = ""
    currency: str = "USD"
    payment_method: str = ""
    confidence_scores: dict[str, str] = Field(default_factory=dict)


# ── compliance report schema ──────────────────────────────────────────────────

class ComplianceFinding(BaseModel):
    finding_id: str = ""
    description: str
    severity: Literal["critical", "high", "medium", "low", "info"] = "medium"
    recommendation: str = ""

class ComplianceExtraction(BaseModel):
    report_title: str = ""
    report_date: str = ""
    organization: str = ""
    auditor: str = ""
    scope: str = ""
    overall_rating: str = ""
    findings: list[ComplianceFinding] = Field(default_factory=list)
    summary: str = ""
    confidence_scores: dict[str, str] = Field(default_factory=dict)


# ── generic schema (config-driven) ───────────────────────────────────────────

class GenericExtraction(BaseModel):
    fields: dict[str, Any] = Field(default_factory=dict)
    confidence_scores: dict[str, str] = Field(default_factory=dict)
    raw_summary: str = ""


# ── pipeline result ───────────────────────────────────────────────────────────

ExtractionResult = ContractExtraction | InvoiceExtraction | ComplianceExtraction | GenericExtraction

class DocumentResult(BaseModel):
    doc_id: str
    filename: str
    doc_type: DocumentType
    classification_confidence: str
    extraction: ExtractionResult
    page_count: int = 0
    char_count: int = 0
    processing_note: str = ""
