#!/usr/bin/env python3
"""CLI entry point for doc-intel."""
import json
from pathlib import Path
import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich import box

app = typer.Typer(help="doc-intel — Enterprise document extraction pipeline")
console = Console()


@app.command()
def extract(
    files: list[Path] = typer.Argument(..., help="Document files to process (PDF, TXT, MD, CSV)"),
    force_type: str = typer.Option("", "--type", "-t", help="Force doc type: contract|invoice|compliance_report|generic"),
    no_index: bool = typer.Option(False, "--no-index", help="Skip Qdrant indexing"),
    output: bool = typer.Option(False, "--output", "-o", help="Save results as JSON"),
):
    """Extract structured data from one or more documents."""
    from doc_intel.config import validate
    from doc_intel.pipeline import process_batch

    try:
        validate()
    except RuntimeError as e:
        console.print(f"[red]Config error:[/red] {e}")
        raise typer.Exit(1)

    for f in files:
        if not f.exists():
            console.print(f"[red]File not found:[/red] {f}")
            raise typer.Exit(1)

    console.print(f"\n[bold cyan]Processing {len(files)} document(s)...[/bold cyan]\n")

    results = process_batch(
        files,
        force_type=force_type or None,
        index=not no_index,
    )

    for result in results:
        _render_result(result)

    if output:
        out_path = Path("extraction_results.json")
        out_path.write_text(
            json.dumps([r.model_dump() for r in results], indent=2, default=str),
            encoding="utf-8",
        )
        console.print(f"\n[green]Results saved:[/green] {out_path}")


@app.command()
def query(
    question: str = typer.Argument(..., help="Question to answer from indexed documents"),
    top_k: int = typer.Option(5, "--top-k", "-k", help="Number of chunks to retrieve"),
    doc_type: str = typer.Option("", "--type", "-t", help="Filter by document type"),
):
    """Ask a question over all indexed documents."""
    from doc_intel.rag.query import answer as rag_answer

    console.print(f"\n[bold cyan]Searching indexed documents...[/bold cyan]\n")

    result = rag_answer(question, top_k=top_k, doc_type=doc_type or None)

    console.print(Panel(result["answer"], title="Answer", border_style="cyan"))
    if result["sources"]:
        console.print(f"\n[dim]Sources: {', '.join(result['sources'])}[/dim]")
        console.print(f"[dim]Chunks used: {result['chunks_used']}[/dim]")


@app.command()
def serve(
    host: str = typer.Option("0.0.0.0", help="Host to bind"),
    port: int = typer.Option(8000, help="Port to bind"),
):
    """Start the FastAPI server."""
    import uvicorn
    console.print(f"\n[bold cyan]Starting doc-intel API on {host}:{port}[/bold cyan]")
    console.print(f"[dim]Docs at http://{host}:{port}/docs[/dim]\n")
    uvicorn.run("doc_intel.api:app", host=host, port=port, reload=False)


def _render_result(result) -> None:
    from rich.syntax import Syntax

    status_color = "green" if result.processing_note == "" else "red"
    title = f"[{status_color}]{result.filename}[/{status_color}] — {result.doc_type} ({result.classification_confidence} confidence)"

    if result.processing_note:
        console.print(Panel(f"[red]{result.processing_note}[/red]", title=title, border_style="red"))
        return

    extraction_json = json.dumps(result.extraction.model_dump(), indent=2, default=str)
    console.print(Panel(
        Syntax(extraction_json, "json", theme="monokai", word_wrap=True),
        title=title,
        border_style="blue",
    ))
    console.print(f"[dim]  doc_id: {result.doc_id} | pages: {result.page_count} | chars: {result.char_count}[/dim]\n")


if __name__ == "__main__":
    app()
