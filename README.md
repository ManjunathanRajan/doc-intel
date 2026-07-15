# doc-intel

**Enterprise document extraction pipeline — Claude API + Pydantic + Qdrant.**

Organizations have thousands of documents: contracts, invoices, compliance reports. Manually extracting structured data from them is expensive and error-prone. `doc-intel` automates it — classify, extract, validate, and query at scale.

---

## Architecture

```
Document (PDF/TXT/MD/CSV)
        │
        ▼
┌───────────────────┐
│    Ingestion      │  pdfplumber → raw text + page count
└────────┬──────────┘
         │
         ▼
┌───────────────────┐
│  Classification   │  Claude → contract | invoice | compliance_report | generic
└────────┬──────────┘
         │
         ▼
┌───────────────────┐
│   Extraction      │  Claude + Pydantic → typed structured output
│  (type-specific)  │  with per-field confidence scores
└────────┬──────────┘
         │
         ├──────────────────────────────┐
         ▼                              ▼
┌───────────────────┐        ┌─────────────────────┐
│  Qdrant Index     │        │  DocumentResult      │
│  (RAG chunks)     │        │  (JSON / API / CLI)  │
└───────────────────┘        └─────────────────────┘
         │
         ▼
┌───────────────────┐
│   RAG Query       │  Claude answers questions over all indexed docs
└───────────────────┘
```

---

## What makes this different

Most document extraction demos extract one document type. This pipeline handles the full enterprise surface:

- **4 document types** — contracts, invoices, compliance reports, and generic (config-driven)
- **Per-field confidence scoring** — `"payment_terms": "medium"` tells you what needs human review
- **Risk flags on contracts** — surfaces unusual clauses automatically
- **Batch processing** — designed for volume, not one-off extraction
- **RAG over extracted docs** — after ingestion, ask "show all contracts where penalty clause exists"
- **Prompt caching** — system prompts cached, reducing cost on repeated runs
- **Zero-framework** — raw Claude API + Pydantic. Every line is readable.

---

## Quickstart

```bash
git clone https://github.com/ManjunathanRajan/doc-intel.git
cd doc-intel

python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

pip install -r requirements.txt

cp .env.example .env
# Add your ANTHROPIC_API_KEY

# Start Qdrant (Docker)
docker run -p 6333:6333 qdrant/qdrant
```

**Extract a document:**

```bash
python main.py extract sample_docs/sample_contract.txt
python main.py extract sample_docs/sample_invoice.txt
python main.py extract path/to/report.pdf --type compliance_report
```

**Batch process a folder:**

```bash
python main.py extract contracts/*.pdf invoices/*.pdf
```

**Query across all indexed docs:**

```bash
python main.py query "Which contracts have penalty clauses?"
python main.py query "What is the total amount on invoice INV-2026-00847?"
python main.py query "List all critical findings from compliance reports"
```

**Start the API:**

```bash
python main.py serve
# → http://localhost:8000/docs
```

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Health check |
| `POST` | `/documents/extract` | Upload single document, get structured extraction |
| `POST` | `/documents/batch` | Upload multiple documents |
| `POST` | `/query` | Answer a question over all indexed documents |

---

## Supported Document Types

| Type | Extracted Fields |
|---|---|
| **Contract** | Parties, dates, value, payment terms, governing law, termination, obligations, penalty clauses, risk flags |
| **Invoice** | Invoice number, dates, vendor, line items, subtotal, tax, total, payment method |
| **Compliance Report** | Title, organization, auditor, scope, findings with severity, recommendations |
| **Generic** | Any fields — config-driven via `--schema` or API payload |

---

## Stack

| Layer | Choice | Why |
|---|---|---|
| LLM | Claude API (raw) | Structured outputs, no framework overhead |
| Schema | Pydantic v2 | Validated extraction, typed results |
| Vector DB | Qdrant | Semantic search over extracted docs |
| PDF | pdfplumber | Reliable text extraction |
| API | FastAPI | Auto-docs, async-ready |
| CLI | Typer + Rich | Clean terminal output |
| Caching | `cache_control: ephemeral` | System prompts cached across runs |

---

## Project Structure

```
doc-intel/
├── doc_intel/
│   ├── models/          # Pydantic schemas (contract, invoice, compliance, generic)
│   ├── extractors/      # Claude classification + type-specific extraction
│   ├── rag/             # Qdrant indexing + semantic search + RAG query
│   ├── api/             # FastAPI endpoints
│   ├── ingestion.py     # PDF/text loading + chunking
│   ├── pipeline.py      # Orchestrator: load → classify → extract → index
│   └── config.py        # Config + validation
├── tests/
│   └── test_pipeline.py
├── sample_docs/         # Sample contract and invoice for testing
├── main.py              # CLI entry point
└── requirements.txt
```

---

## Tests

```bash
pytest
```

13 tests: models, chunking, embedding, pipeline (mocked Claude calls).

---

## Why this project

FDEs encounter this use case constantly: "We have 50,000 procurement contracts — can you extract payment terms and flag the risky ones?" This pipeline answers that question in production.
