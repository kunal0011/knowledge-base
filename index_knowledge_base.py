#!/usr/bin/env python3
"""
Production Knowledge Base Indexer using Google EmbeddingGemma-2.
Extracts sections from Markdown (.md) and Python (.py) files,
generates 768-d normalized embeddings with Apple Silicon MPS acceleration,
and periodically saves checkpoints so indexing can resume or be searched immediately.
"""

import os
import re
import sys
import json
import time
import argparse
from pathlib import Path
from typing import List, Dict, Any

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from rich.console import Console

console = Console()

MODEL_NAME = "google/embeddinggemma-2"
EMBEDDINGS_DIR = Path(".embeddings")
INDEX_FILE = EMBEDDINGS_DIR / "embeddings.npy"
METADATA_FILE = EMBEDDINGS_DIR / "metadata.json"

EXCLUDE_DIRS = {
    ".git", ".idea", ".venv", "venv", "env", "__pycache__",
    ".obsidian", ".embeddings", ".trash", "node_modules"
}

EXCLUDE_FILES = {"index_knowledge_base.py", "search.py"}

def is_excluded(path: Path) -> bool:
    if path.name in EXCLUDE_FILES:
        return True
    for part in path.parts:
        if part in EXCLUDE_DIRS or part.startswith("."):
            return True
    return False

def chunk_markdown(file_path: Path, content: str) -> List[Dict[str, Any]]:
    """Splits markdown file into logical sections by headers and length."""
    lines = content.splitlines()
    chunks = []
    
    current_headers = []
    current_lines = []
    start_line = 1
    
    header_regex = re.compile(r"^(#{1,6})\s+(.+)$")
    
    def flush_chunk(lines_to_flush, s_line, e_line, headers):
        text = "\n".join(lines_to_flush).strip()
        if not text:
            return
        
        words = text.split()
        if len(words) > 450:
            sub_window_size = 350
            overlap = 50
            idx = 0
            while idx < len(words):
                sub_words = words[idx : idx + sub_window_size]
                sub_text = " ".join(sub_words)
                header_context = " > ".join(headers) if headers else file_path.stem
                contextual_text = f"File: {file_path}\nSection: {header_context}\n\n{sub_text}"
                chunks.append({
                    "file_path": str(file_path),
                    "section": header_context,
                    "line_start": s_line,
                    "line_end": e_line,
                    "text": contextual_text,
                    "raw_text": sub_text,
                })
                idx += (sub_window_size - overlap)
        else:
            header_context = " > ".join(headers) if headers else file_path.stem
            contextual_text = f"File: {file_path}\nSection: {header_context}\n\n{text}"
            chunks.append({
                "file_path": str(file_path),
                "section": header_context,
                "line_start": s_line,
                "line_end": e_line,
                "text": contextual_text,
                "raw_text": text,
            })

    for line_num, line in enumerate(lines, start=1):
        m = header_regex.match(line)
        if m:
            level = len(m.group(1))
            title = m.group(2).strip()
            
            if current_lines:
                flush_chunk(current_lines, start_line, line_num - 1, current_headers)
                current_lines = []
                start_line = line_num
            
            if level <= len(current_headers):
                current_headers = current_headers[:level - 1]
            current_headers.append(title)
        
        current_lines.append(line)
        
        if len("\n".join(current_lines).split()) >= 400:
            flush_chunk(current_lines, start_line, line_num, current_headers)
            current_lines = []
            start_line = line_num + 1

    if current_lines:
        flush_chunk(current_lines, start_line, len(lines), current_headers)

    return chunks

def chunk_code(file_path: Path, content: str) -> List[Dict[str, Any]]:
    """Splits python files into logical class/function chunks."""
    lines = content.splitlines()
    chunks = []
    current_lines = []
    start_line = 1
    current_symbol = "Module Level"
    
    def flush(lines_to_flush, s_line, e_line, symbol):
        text = "\n".join(lines_to_flush).strip()
        if not text:
            return
        contextual_text = f"File: {file_path}\nScope: {symbol}\n\n```python\n{text}\n```"
        chunks.append({
            "file_path": str(file_path),
            "section": symbol,
            "line_start": s_line,
            "line_end": e_line,
            "text": contextual_text,
            "raw_text": text,
        })

    for line_num, line in enumerate(lines, start=1):
        if line.startswith("def ") or line.startswith("class ") or line.startswith("async def "):
            if current_lines:
                flush(current_lines, start_line, line_num - 1, current_symbol)
                current_lines = []
                start_line = line_num
            current_symbol = line.split("(")[0].strip()
        
        current_lines.append(line)
        if len(current_lines) >= 70:
            flush(current_lines, start_line, line_num, current_symbol)
            current_lines = []
            start_line = line_num + 1

    if current_lines:
        flush(current_lines, start_line, len(lines), current_symbol)

    return chunks

def collect_all_chunks(root_dir: Path) -> List[Dict[str, Any]]:
    all_chunks = []
    valid_files = []
    
    for root, dirs, files in os.walk(root_dir):
        dirs[:] = [d for d in dirs if not is_excluded(Path(root) / d)]
        
        for file in files:
            path = Path(root) / file
            if is_excluded(path):
                continue
            if path.suffix.lower() in [".md", ".py"]:
                valid_files.append(path)

    # Sort files deterministically
    valid_files.sort(key=lambda p: str(p))
    console.print(f"[bold green]Discovered {len(valid_files)} documents to index.[/bold green]")
    
    for file_path in valid_files:
        try:
            rel_path = file_path.relative_to(root_dir)
            content = file_path.read_text(encoding="utf-8", errors="ignore")
            if not content.strip():
                continue
            if file_path.suffix.lower() == ".md":
                chunks = chunk_markdown(rel_path, content)
            elif file_path.suffix.lower() == ".py":
                chunks = chunk_code(rel_path, content)
            else:
                continue
            all_chunks.extend(chunks)
        except Exception as e:
            console.print(f"[yellow]Warning: Could not process {file_path}: {e}[/yellow]")

    return all_chunks

def save_index(embeddings: np.ndarray, metadata: List[Dict[str, Any]]):
    EMBEDDINGS_DIR.mkdir(parents=True, exist_ok=True)
    temp_index = EMBEDDINGS_DIR / "embeddings.tmp.npy"
    temp_meta = EMBEDDINGS_DIR / "metadata.tmp.json"
    
    np.save(temp_index, embeddings)
    with open(temp_meta, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
        
    temp_index.replace(INDEX_FILE)
    temp_meta.replace(METADATA_FILE)

def main():
    parser = argparse.ArgumentParser(description="Index knowledge base using google/embeddinggemma-2")
    parser.add_argument("--batch-size", type=int, default=32, help="Embedding batch size (default: 32)")
    parser.add_argument("--checkpoint-every", type=int, default=1000, help="Save checkpoint every N chunks (default: 1000)")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of chunks to index (for quick testing)")
    parser.add_argument("--no-resume", action="store_true", help="Do not resume from existing checkpoint")
    args = parser.parse_args()

    start_time = time.time()
    console.rule("[bold cyan]Knowledge Base Embedding Pipeline (google/embeddinggemma-2)[/bold cyan]")
    
    root_dir = Path(".").resolve()
    chunks = collect_all_chunks(root_dir)
    if args.limit:
        chunks = chunks[:args.limit]
    total_chunks = len(chunks)
    console.print(f"[cyan]Targeting [bold]{total_chunks}[/bold] chunks across knowledge base.[/cyan]")

    if not chunks:
        console.print("[red]No chunks found to embed.[/red]")
        return

    # Check for existing progress
    existing_embs = None
    existing_meta = []
    start_idx = 0
    
    if not args.no_resume and INDEX_FILE.exists() and METADATA_FILE.exists():
        try:
            loaded_embs = np.load(INDEX_FILE)
            with open(METADATA_FILE, "r", encoding="utf-8") as f:
                loaded_meta = json.load(f)
            
            if len(loaded_embs) == len(loaded_meta) and len(loaded_embs) <= total_chunks:
                start_idx = len(loaded_embs)
                existing_embs = list(loaded_embs)
                existing_meta = loaded_meta
                console.print(f"[yellow]Resuming from checkpoint: already indexed {start_idx}/{total_chunks} chunks.[/yellow]")
        except Exception as e:
            console.print(f"[yellow]Could not resume checkpoint ({e}), starting fresh.[/yellow]")
            start_idx = 0
            existing_embs = None
            existing_meta = []

    if start_idx >= total_chunks:
        console.print("[bold green]✔ All chunks are already indexed! Index is up to date.[/bold green]")
        return

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    console.print(f"[bold]Loading model [magenta]{MODEL_NAME}[/magenta] on [yellow]{device.upper()}[/yellow]...[/bold]")
    
    model = SentenceTransformer(MODEL_NAME, device=device)
    model.max_seq_length = 512
    
    all_embeddings_list = existing_embs if existing_embs is not None else []
    all_metadata_list = existing_meta

    console.print(f"[bold]Encoding remaining {total_chunks - start_idx} chunks (batch size = {args.batch_size})...[/bold]")
    
    step_batch = args.batch_size
    last_checkpoint_time = time.time()
    
    for i in range(start_idx, total_chunks, step_batch):
        batch_chunks = chunks[i : i + step_batch]
        batch_texts = [c["text"] for c in batch_chunks]
        
        batch_embs = model.encode(
            batch_texts,
            batch_size=len(batch_texts),
            show_progress_bar=False,
            normalize_embeddings=True,
            convert_to_numpy=True
        )
        
        all_embeddings_list.extend(batch_embs)
        
        for local_idx, c in enumerate(batch_chunks):
            chunk_global_id = i + local_idx
            all_metadata_list.append({
                "id": chunk_global_id,
                "file_path": c["file_path"],
                "section": c["section"],
                "line_start": c["line_start"],
                "line_end": c["line_end"],
                "preview": c["raw_text"][:300].replace("\n", " "),
                "content": c["raw_text"]
            })
            
        current_count = len(all_embeddings_list)
        
        # Periodic MPS cache clearing to prevent memory fragmentation
        if torch.backends.mps.is_available() and (current_count % 500 < step_batch):
            torch.mps.empty_cache()
            
        # Checkpoint periodically or at completion
        if (current_count % args.checkpoint_every < step_batch) or (current_count == total_chunks):
            arr = np.array(all_embeddings_list, dtype=np.float32)
            save_index(arr, all_metadata_list)
            elapsed = time.time() - start_time
            speed = (current_count - start_idx) / max(1, (time.time() - last_checkpoint_time + elapsed))
            pct = (current_count / total_chunks) * 100
            console.print(f"  [cyan]Saved checkpoint:[/cyan] {current_count}/{total_chunks} ({pct:.1f}%) | Index size: {arr.nbytes / (1024*1024):.1f} MB")

    final_arr = np.array(all_embeddings_list, dtype=np.float32)
    save_index(final_arr, all_metadata_list)
    
    total_time = time.time() - start_time
    console.print(f"\n[bold green]✔ Successfully completed indexing in {total_time:.1f}s![/bold green]")
    console.print(f"  - Total chunks: [bold]{len(all_metadata_list)}[/bold]")
    console.print(f"  - Embeddings: [blue]{INDEX_FILE}[/blue] ({os.path.getsize(INDEX_FILE) / (1024*1024):.2f} MB)")
    console.print(f"  - Metadata:   [blue]{METADATA_FILE}[/blue] ({os.path.getsize(METADATA_FILE) / (1024*1024):.2f} MB)")

if __name__ == "__main__":
    main()
