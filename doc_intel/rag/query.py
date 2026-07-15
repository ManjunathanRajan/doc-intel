"""RAG query — answer questions over indexed documents using Claude."""
from __future__ import annotations
import anthropic
from doc_intel.config import ANTHROPIC_API_KEY, CLAUDE_MODEL
from doc_intel.rag import search

_client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)

_CACHED_QA_SYSTEM = [{"type": "text", "text": (
    "You are a document intelligence assistant. Answer questions based strictly "
    "on the provided document excerpts. If the answer is not in the excerpts, "
    "say so clearly. Always cite which document the information came from."
), "cache_control": {"type": "ephemeral"}}]


def answer(question: str, top_k: int = 5, doc_type: str | None = None) -> dict:
    """Retrieve relevant chunks and answer the question using Claude."""
    chunks = search(question, top_k=top_k, doc_type=doc_type)

    if not chunks:
        return {
            "answer": "No relevant documents found in the index.",
            "sources": [],
            "chunks_used": 0,
        }

    context = "\n\n---\n\n".join(
        f"[{c['filename']} | {c['doc_type']}]\n{c['text']}" for c in chunks
    )

    response = _client.messages.create(
        model=CLAUDE_MODEL,
        max_tokens=1024,
        system=_CACHED_QA_SYSTEM,
        messages=[{
            "role": "user",
            "content": f"Context from documents:\n\n{context}\n\nQuestion: {question}",
        }],
    )

    sources = list({c["filename"] for c in chunks})
    return {
        "answer": response.content[0].text,
        "sources": sources,
        "chunks_used": len(chunks),
    }
