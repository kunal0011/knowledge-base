# Local Open-Weight Tools Quickstart Guide: Gemma, EmbeddingGemma, Qwen-Coder & olmOCR

This runbook provides complete, copy-pasteable instructions for launching and integrating the top open-weight models tested and verified on your **Apple M4 Pro (24 GB Unified Memory)** workstation.

---

## ⚡ Verified Local Performance Summary

| Model Role | Model Identifier | Engine / Backend | Memory Footprint | Observed Speed (M4 Pro) | Primary Command |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Reasoning & Chat** | `gpt-oss-20b (MXFP4 / Q4)` | `llama.cpp` (Metal GPU) | **~11.2 GB** | **~35–50 t/s** (3.6B active) | `llama-cli -hf ggml-org/gpt-oss-20b-GGUF -ngl 99` |
| **Code Generation** | `Qwen2.5-Coder-7B-Instruct (Q4_K_M)` | `llama.cpp` (Metal GPU) | **~4.7 GB** | **164.6 prompt t/s \| 45.9 gen t/s** | `llama-cli -hf bartowski/Qwen2.5-Coder-7B-Instruct-GGUF:Q4_K_M -ngl 99` |
| **Lightweight Chat** | `gemma-2-2b-it (Q4_K_M)` | `llama.cpp` (Metal GPU) | **~1.6 GB** | **72.8 prompt t/s \| 98.4 gen t/s** | `llama-cli -hf bartowski/gemma-2-2b-it-GGUF:Q4_K_M -ngl 99` |
| **Dense Embeddings** | `google/embeddinggemma-2` | PyTorch MPS / `llama-server` | **~1.49 GB** | **~22 chunks / second** | `.venv/bin/python search.py` / `llama-server --embeddings` |
| **Agentic Coding CLI** | `Claude Code + Qwen2.5-Coder` | Ollama / LiteLLM Proxy | **~4.7 GB – 9.0 GB** | **Native Messages API** | `ollama launch claude --model qwen2.5-coder:7b` |
| **Document OCR** | `olmOCR / olmOCR 2` (AllenAI) | Python `.venv` (`olmocr`) | Pipeline VLM | Linearizes PDF to Markdown | `.venv/bin/olmocr <workspace> --markdown --pdfs <file.pdf>` |

---

## 1. How to Run `Gemma 2` with `llama.cpp`

### A. Interactive Terminal Chat
Launch an instant terminal chat session using your Apple Silicon GPU:

```bash
llama-cli -hf bartowski/gemma-2-2b-it-GGUF:Q4_K_M -ngl 99 -c 8192
```

### B. Launch an OpenAI-Compatible API Server
Start a background server listening at `http://localhost:8080/v1`:

```bash
llama-server \
  -hf bartowski/gemma-2-2b-it-GGUF:Q4_K_M \
  --port 8080 \
  --host 0.0.0.0 \
  -ngl 99 \
  -c 8192
```

Test it with `curl`:
```bash
curl http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [{"role": "user", "content": "Explain vector quantization in simple terms."}],
    "temperature": 0.7
  }'
```

---

## 2. How to Run `EmbeddingGemma-2` with `llama.cpp` & Python

### A. Run as an OpenAI-Compatible Embeddings Server (`llama-server`)
`llama-server` includes dedicated support for embeddings:

```bash
llama-server \
  --embeddings \
  -hf ggml-org/embeddinggemma-2-GGUF:BF16 \
  --port 8081 \
  --host 0.0.0.0 \
  -ngl 99 \
  -c 8192
```

Generate embeddings via HTTP:
```bash
curl http://localhost:8081/v1/embeddings \
  -H "Content-Type: application/json" \
  -d '{
    "input": ["Deep dive into Raft consensus and log compaction"],
    "model": "embeddinggemma-2"
  }'
```

### B. Run Natively in Python (as in your Knowledge Base Semantic Search)
```python
import torch
from sentence_transformers import SentenceTransformer

# Automatically utilizes Metal Performance Shaders (MPS)
model = SentenceTransformer("google/embeddinggemma-2", device="mps")
model.max_seq_length = 512

embeddings = model.encode(
    ["First technical document chunk", "Second chunk"],
    normalize_embeddings=True
)
print("Embedding Shape:", embeddings.shape) # (2, 768)
```

---

## 3. How to Run `Qwen2.5-Coder-7B` with `llama.cpp`

### A. Interactive Terminal Coding Assistant
Engage in interactive pair programming, refactoring, or algorithmic problem-solving directly from your terminal:

```bash
llama-cli -hf bartowski/Qwen2.5-Coder-7B-Instruct-GGUF:Q4_K_M -ngl 99 -c 16384
```

### B. Start a Dedicated Coding Server for IDE Extensions (Cursor, VS Code, Continue)
Start a persistent coding server supporting up to 16k context:

```bash
llama-server \
  -hf bartowski/Qwen2.5-Coder-7B-Instruct-GGUF:Q4_K_M \
  --port 8000 \
  --host 0.0.0.0 \
  -ngl 99 \
  -c 16384 \
  --flash-attn
```

#### Connecting to VS Code / Cursor (Using `Continue` extension)
Add the following to your `~/.continue/config.json`:
```json
{
  "models": [
    {
      "title": "Local Qwen2.5-Coder 7B",
      "provider": "openai",
      "model": "qwen2.5-coder-7b",
      "apiBase": "http://localhost:8000/v1",
      "apiKey": "dummy"
    }
  ]
}
```

---

## 4. Document OCR & PDF-to-Markdown with `olmOCR`

`olmOCR` (Allen Institute for AI) converts complex multi-column PDFs, academic research papers, textbooks, and documentation into clean, properly-ordered Markdown with LaTeX equations and tables.

### A. How olmOCR Operates
Unlike lightweight models that can hallucinate or repeat characters on graphical cover pages, `olmOCR` combines:
1. **High-Resolution Page Rendering** (preserving font geometry).
2. **Document Anchoring** (extracting underlying digital text hints to anchor vision inference).
3. **RLVR-Trained VLM** (enforcing valid Markdown tables and LaTeX formulas).

### B. High-Volume Batch PDF-to-Markdown with `olmOCR`
```bash
# 1. Create a local workspace folder for output
mkdir -p ./ocr_output

# 2. Run the olmOCR pipeline on a PDF file
.venv/bin/olmocr ./ocr_output --markdown --pdfs /path/to/document.pdf
```
*Results are automatically formatted as standard GitHub Markdown inside `./ocr_output/markdown/`.*

### C. Run with a Vision Inference Server (vLLM / llama-server)
If coordinating multiple workers or running high-throughput batch conversion:
```bash
.venv/bin/olmocr ./ocr_output \
  --server http://localhost:8000/v1 \
  --markdown \
  --pdfs ./documents/*.pdf
```



---

## 5. End-to-End Pipeline: Document OCR $\to$ Code Generation

Here is an automated Python script that demonstrates how to take an architecture spec or diagram, extract the technical text using OCR, and feed it into `Qwen2.5-Coder` to generate production code:

```python
#!/usr/bin/env python3
"""
Pipeline: Document OCR -> Qwen2.5-Coder Implementation
"""
import requests
import json

# 1. Assume extracted markdown text from olmOCR:
extracted_spec = """
# System Specification: Ring Buffer Cache
Implement a thread-safe circular ring buffer with a fixed capacity of 1024 slots.
Requirements:
1. Non-blocking enqueue that drops oldest item on overflow.
2. Thread-safe dequeue using condition variables.
3. Lock-free atomic size tracking.
"""

# 2. Query Local Qwen2.5-Coder Server (running on port 8000)
coder_url = "http://localhost:8000/v1/chat/completions"
payload = {
    "model": "qwen2.5-coder",
    "messages": [
        {"role": "system", "content": "You are a principal systems programmer. Implement the requested spec in robust Python 3 with complete type annotations."},
        {"role": "user", "content": f"Implement this specification:\n\n{extracted_spec}"}
    ],
    "temperature": 0.2,
    "max_tokens": 1024
}

try:
    response = requests.post(coder_url, json=payload, timeout=60)
    result = response.json()
    print("=== Generated Code from OCR Spec ===\n")
    print(result["choices"][0]["message"]["content"])
except Exception as e:
    print(f"Server not running on port 8000. Start it with:\nllama-server -hf bartowski/Qwen2.5-Coder-7B-Instruct-GGUF:Q4_K_M --port 8000 -ngl 99")
```

---

## 6. How to Run `gpt-oss-20b` (OpenAI Open-Weight MoE Reasoning Model)

`gpt-oss-20b` is OpenAI's 21B Mixture-of-Experts model. Because only **~3.6B parameters are active per token**, it generates tokens at high speeds on the Apple M4 Pro GPU while delivering the reasoning depth of a 21B parameter model. It fits with **~10 GB of memory headroom** remaining in your 24 GB RAM.

### A. Interactive Terminal Chat
```bash
# Uses the official ggml-org GGUF with all layers offloaded to Metal GPU
llama-cli -hf ggml-org/gpt-oss-20b-GGUF -ngl 99 -c 8192
```

*Or using the Unsloth Q4_K_M quantization:*
```bash
llama-cli -hf unsloth/gpt-oss-20b-GGUF:Q4_K_M -ngl 99 -c 8192
```

### B. Launch as an OpenAI-Compatible API Server
Start a persistent background server listening at `http://localhost:8000/v1`:

```bash
llama-server \
  -hf ggml-org/gpt-oss-20b-GGUF \
  --port 8000 \
  --host 0.0.0.0 \
  -ngl 99 \
  -c 8192 \
  --flash-attn
```

### C. Query via Python (OpenAI SDK)
```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="not-needed")

response = client.chat.completions.create(
    model="gpt-oss-20b",
    messages=[
        {"role": "system", "content": "You are an expert AI systems architect."},
        {"role": "user", "content": "Explain how Mixture-of-Experts (MoE) routing works and why it reduces active compute per token."}
    ],
    temperature=0.6,
    max_tokens=512
)

print(response.choices[0].message.content)
```

---

## 7. How to Use Local `Qwen-Coder` with `Claude Code` (`claude` CLI)

Anthropic's official terminal agent **Claude Code** (`@anthropic-ai/claude-code`, executable via `claude`) can be driven completely locally using your open-weight `Qwen2.5-Coder` model.

### Understanding the Protocol Difference
* **Claude Code Expectation:** Claude Code natively speaks the Anthropic **Messages API** (`POST /v1/messages`) with strict schemas for tool-calling (`tool_use`, `tool_result`), system prompts, and multi-turn message arrays.
* **Standard Local Server Default:** Most local runners (`llama-server`) natively serve the OpenAI **Chat Completions API** (`POST /v1/chat/completions`).

To bridge this, you have two production options:

---

### Option A: Native Ollama Integration (Recommended & Pre-configured)
Ollama (v0.14+) natively exposes an Anthropic Messages-compatible endpoint at `http://localhost:11434/v1/messages`.

#### 1. Ensure Ollama is running
```bash
# Check status or start background daemon
brew services start ollama
# Or run interactively in a separate terminal:
ollama serve
```

#### 2. Model Registration
Your local `Qwen2.5-Coder-7B-Instruct-Q4_K_M.gguf` has been directly imported into Ollama with a **32k context window**:
```bash
# Verify it is listed:
ollama list
# Output: qwen2.5-coder:7b (4.7 GB)
```

*(Optional: If you want to pull a larger model like 14B for deeper agentic reasoning: `ollama pull qwen2.5-coder:14b`)*.

#### 3. Method 1: The One-Command Ollama Launcher
Ollama includes built-in launcher bindings for Claude Code:
```bash
ollama launch claude --model qwen2.5-coder:7b
```

#### 4. Method 2: Standard Environment Variables (`claude` CLI)
Alternatively, export the Anthropic redirect variables in your terminal session:
```bash
# Point Claude Code to local Ollama
export ANTHROPIC_BASE_URL="http://localhost:11434"
export ANTHROPIC_AUTH_TOKEN="ollama"

# Set context window boundary to match your local model (e.g. 32k)
export CLAUDE_CODE_MAX_CONTEXT_TOKENS=32768

# Launch Claude Code
claude --model qwen2.5-coder:7b
```

---

### Option B: `llama.cpp` (`llama-server`) + LiteLLM Translation Proxy
If you prefer running raw `llama.cpp` binaries for maximal Metal GPU tuning (`-ngl 99`, `--flash-attn`):

#### 1. Start `llama-server` on port 8000
```bash
llama-server \
  -m ~/.cache/huggingface/hub/models--bartowski--Qwen2.5-Coder-7B-Instruct-GGUF/snapshots/1f629da0c8bed16b9e50cee91c70693650e66c35/Qwen2.5-Coder-7B-Instruct-Q4_K_M.gguf \
  --port 8000 \
  -ngl 99 \
  -c 32768 \
  --flash-attn
```

#### 2. Start `LiteLLM` Proxy (translates Anthropic `/v1/messages` -> OpenAI `/v1/chat/completions`)
```bash
# Start proxy translating port 4000 (Anthropic) to port 8000 (llama-server)
litellm \
  --model openai/qwen2.5-coder \
  --api_base http://localhost:8000/v1 \
  --port 4000
```

#### 3. Launch Claude Code via LiteLLM
```bash
export ANTHROPIC_BASE_URL="http://localhost:4000"
export ANTHROPIC_API_KEY="sk-dummy"
export CLAUDE_CODE_MAX_CONTEXT_TOKENS=32768

claude --model openai/qwen2.5-coder
```

---

### ⚠️ Essential Best Practices for Local Agentic Coding

1. **Context Window Boundary (`CLAUDE_CODE_MAX_CONTEXT_TOKENS`):**
   Claude Code transmits complete tool definitions (Bash, Edit, Glob, Grep) and repo system instructions that consume several thousand tokens before your first prompt. Always declare:
   ```bash
   export CLAUDE_CODE_MAX_CONTEXT_TOKENS=32768
   ```
   This prevents Claude Code from assuming a 200k context window and hitting out-of-context crashes.

2. **Model Sizing for Agentic Loops:**
   * **7B (`qwen2.5-coder:7b`, ~4.7 GB):** Great for code explanations, function authoring, and single-file fixes.
   * **14B (`qwen2.5-coder:14b`, ~9.0 GB):** Recommended sweet spot for Apple M4 Pro (24 GB RAM). Provides significantly better instruction-following and tool-call schema stability during multi-turn agentic task loops.
