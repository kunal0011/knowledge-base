#!/usr/bin/env python3
"""
Semantic Search CLI using Google EmbeddingGemma-2.
Searches the indexed knowledge base using cosine similarity.
Supports both single-query CLI invocation and interactive prompt mode.
"""

import sys
import json
import argparse
from pathlib import Path
from typing import List, Dict, Any

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.prompt import Prompt

console = Console()

MODEL_NAME = "google/embeddinggemma-2"
EMBEDDINGS_DIR = Path(".embeddings")
INDEX_FILE = EMBEDDINGS_DIR / "embeddings.npy"
METADATA_FILE = EMBEDDINGS_DIR / "metadata.json"

class SemanticSearcher:
    def __init__(self, model_name: str = MODEL_NAME):
        if not INDEX_FILE.exists() or not METADATA_FILE.exists():
            console.print("[red]Error: Index not found. Please run `python index_knowledge_base.py` first.[/red]")
            sys.exit(1)

        console.print("[dim]Loading index and metadata...[/dim]")
        self.embeddings = np.load(INDEX_FILE)
        with open(METADATA_FILE, "r", encoding="utf-8") as f:
            self.metadata = json.load(f)

        device = "mps" if torch.backends.mps.is_available() else "cpu"
        console.print(f"[dim]Loading model [bold]{model_name}[/bold] on [bold]{device.upper()}[/bold]...[/dim]")
        self.model = SentenceTransformer(model_name, device=device)
        console.print(f"[green]✔ Ready! Indexed [bold]{len(self.metadata)}[/bold] chunks across the knowledge base.[/green]\n")

    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        # Compute normalized query embedding
        query_embedding = self.model.encode(
            query,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True
        )

        # Dot product of normalized vectors equals cosine similarity
        scores = np.dot(self.embeddings, query_embedding)
        
        # Rank by descending similarity
        top_indices = np.argsort(-scores)[:top_k]
        
        results = []
        for rank, idx in enumerate(top_indices, start=1):
            meta = self.metadata[idx]
            results.append({
                "rank": rank,
                "score": float(scores[idx]),
                "file_path": meta["file_path"],
                "section": meta["section"],
                "line_start": meta["line_start"],
                "line_end": meta["line_end"],
                "preview": meta.get("preview", ""),
                "content": meta.get("content", "")
            })
        return results

    def display_results(self, query: str, results: List[Dict[str, Any]]):
        console.rule(f"[bold cyan]Search Results for: \"{query}\"[/bold cyan]")
        
        for res in results:
            score_pct = res["score"] * 100
            score_color = "bright_green" if score_pct >= 75 else "yellow" if score_pct >= 60 else "white"
            
            abs_path = (Path(".").resolve() / res["file_path"]).as_posix()
            file_link = f"file://{abs_path}#L{res['line_start']}"
            
            header = (
                f"[bold magenta]#{res['rank']}[/bold magenta] "
                f"[{score_color} bold]{score_pct:.1f}% Match[/{score_color} bold] | "
                f"[bold blue]{res['file_path']}[/bold blue]:[cyan]{res['line_start']}[/cyan]"
            )
            
            body = (
                f"[dim]Section:[/dim] [italic]{res['section']}[/italic]\n"
                f"[dim]Link:[/dim] [underline blue]{file_link}[/underline blue]\n\n"
                f"{res['content'][:450]}..."
            )
            
            console.print(Panel(body, title=header, title_align="left", border_style="dim"))
        console.print()

def main():
    parser = argparse.ArgumentParser(description="Semantic search across knowledge base using Google EmbeddingGemma-2")
    parser.add_argument("query", nargs="*", help="Search query (optional, enters interactive mode if omitted)")
    parser.add_argument("-k", "--top-k", type=int, default=5, help="Number of results to return (default: 5)")
    args = parser.parse_args()

    searcher = SemanticSearcher()

    if args.query:
        query_text = " ".join(args.query)
        results = searcher.search(query_text, top_k=args.top_k)
        searcher.display_results(query_text, results)
    else:
        console.print("[bold yellow]Interactive Semantic Search Mode[/bold yellow] (Type 'exit' or 'q' to quit)\n")
        while True:
            try:
                query = Prompt.ask("[bold green]Query[/bold green]").strip()
                if not query:
                    continue
                if query.lower() in ["exit", "q", "quit"]:
                    console.print("[dim]Goodbye![/dim]")
                    break
                results = searcher.search(query, top_k=args.top_k)
                searcher.display_results(query, results)
            except (KeyboardInterrupt, EOFError):
                console.print("\n[dim]Goodbye![/dim]")
                break

if __name__ == "__main__":
    main()
