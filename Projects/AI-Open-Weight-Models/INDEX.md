# Master Guide to Open-Weight AI Models: Architectures, Sizing & Universal Execution Handbook

Welcome to the definitive engineering guide for **Open-Weight AI Models**. This directory provides comprehensive architectural analyses, benchmark comparisons, memory sizing equations, and production-tested recipes for running open-weight models locally on Apple Silicon and in enterprise GPU clusters.

---

## 🧭 Taxonomy & Directory Navigation

Each domain is explored with dedicated architectural breakdowns, parameter variations, benchmark matrices, and runnable implementations:

```
Projects/AI-Open-Weight-Models/
├── INDEX.md                 # Master Architecture, Sizing & Universal Execution Guide
├── datasets/                # LLM Training Datasets (Pretraining, Mid-Training, SFT, DPO, Verifiable RL)
├── embedding.md             # Dense, Sparse & Multimodal Embeddings (Gemma, BGE, Nomic, GTE, Jina)
├── text-to-text.md          # Generative LLMs & Reasoning Models (Qwen 3, Llama 4, DeepSeek-R1/V3, Gemma 3)
├── ocr.md                   # Vision-Language & Document OCR (olmOCR, MinerU, GOT-OCR 2.0, Surya, Qwen2.5-VL)
├── agentic.md               # Function Calling, MCP, Constrained Decoding & ReAct Agents
├── decision-api.md          # Non-Autoregressive Decision Models & Fast Routers (Laya, ModernBERT, RouteLLM)
└── local-tools-quickstart.md # Apple Silicon Local Tooling & Server Recipes
```

| Module | Core Focus | Top Open Models / Artifacts | Primary Target |
| :--- | :--- | :--- | :--- |
| [**`datasets/`**](datasets/README.md) | Pretraining, SFT, DPO & Verifiable RL Corpora | `FineWeb-Edu`, `DCLM`, `Tulu-3`, `SmolTalk`, `OpenR1-Math`, `SWE-smith` | End-to-End LLM Training & Alignment |
| [**`embedding.md`**](embedding.md) | Dense Vector Search, MRL, Multimodal Vector Spaces | `embeddinggemma-2`, `bge-m3`, `nomic-embed-v1.5`, `gte-Qwen2-7B` | Semantic Search, Vector DBs, Hybrid RAG |
| [**`text-to-text.md`**](text-to-text.md) | Autoregressive LLMs, MoE & Test-Time Reasoning | `Qwen3-235B/32B`, `Llama-4-Scout/Maverick`, `DeepSeek-R1/V3`, `Gemma-3` | Deep Reasoning, Chat, Analysis, Drafting |
| [**`ocr.md`**](ocr.md) | Document Understanding, LaTeX Math & Table Extraction | `olmOCR 2`, `MinerU`, `GOT-OCR 2.0`, `Surya/Marker`, `Qwen2.5-VL` | PDF to Clean Markdown, Invoices, Paper Parsing |
| [**`agentic.md`**](agentic.md) | Function Calling, MCP, Structured Output & ReAct | `Qwen2.5-Coder-32B`, `Qwen3-32B`, `Llama-3.3-70B`, `Functionary-v3.1` | Autonomous Coding Agents, Workflow Runners |
| [**`decision-api.md`**](decision-api.md) | Non-Autoregressive "System 1" Fast Decision APIs | `convaiinnovations/laya`, `ModernBERT-large`, `RouteLLM`, `Prompt-Guard` | Sub-30ms Routing, Moderation, Zero-Hallucination Triage |
| [**`local-tools-quickstart.md`**](local-tools-quickstart.md) | Apple Silicon Local Engines & Tooling | `llama.cpp`, `MLX`, `Ollama`, `vLLM` | Zero-Cloud Local Inference & Prototyping |

---

## 🧮 Hardware Sizing & Memory Anatomy Formula

Before launching any model, calculate exact RAM / VRAM requirements to prevent Out-Of-Memory (OOM) crashes:

$$
\text{Total Memory} = \text{Model Weights (Total Params)} + \text{KV Cache} + \text{Activation Overhead}
$$

> **MoE Sizing Rule:** For Mixture-of-Experts models (e.g., `DeepSeek-V3`, `Qwen3-235B-A22B`, `Llama-4-Scout`), **VRAM capacity** scales with **Total Params** (every expert must sit in memory), while **compute/latency** scales with **Active Params**!

### 1. Model Weights by Precision
* **16-bit (FP16 / BF16):** $\text{Params} \times 2.0\text{ bytes}$ (e.g., $7\text{B} \approx 14\text{ GB}$)
* **8-bit (Q8_0 / FP8):** $\text{Params} \times 1.0\text{ bytes}$ (e.g., $70\text{B} \approx 70\text{ GB}$)
* **4-bit (Q4_K_M / AWQ):** $\text{Params} \times 0.55\text{ to } 0.60\text{ bytes}$ (e.g., $70\text{B} \approx 42\text{ GB}$)

### 2. KV Cache Memory (GQA vs. DeepSeek MLA)
For standard Grouped-Query Attention (GQA):

$$
\text{KV Cache (Bytes)} = 2 \times \text{Layers} \times \text{KV\_Heads} \times \text{Head\_Dim} \times \text{Context\_Tokens} \times \text{BytesPerPrecision} \times \text{Batch\_Size}
$$

For **Multi-Head Latent Attention (MLA)** (`DeepSeek-V3` / `R1`), the factor $2 \times \text{KV\_Heads} \times \text{Head\_Dim}$ shrinks to a single compressed latent vector $d_c + d_{\text{rope}} = 512 + 64 = 576$ scalars per layer (cutting KV RAM by **>93%**!).

* *Example:* Llama 3.1 8B at 128k context consumes **~6.5 GB** just for the KV cache in FP16! Use **`Q8_0` KV cache quantization** (`-ctk q8_0 -ctv q8_0` in `llama.cpp`) to cut this in half.

### 3. Apple Silicon Unified Memory Cheat Sheet (M-Series Macs)

| Mac Memory Tier | Maximum Model Size (GGUF Q4_K_M) | Recommended Models |
| :--- | :--- | :--- |
| **16 GB RAM** | Models up to **9B** parameters | `Gemma-2-9B`, `Llama-3.1-8B`, `DeepSeek-R1-Distill-7B`, `Qwen-2.5-7B` |
| **24 GB RAM** *(e.g. M4 Pro)* | Models up to **14B – 27B** parameters | `DeepSeek-R1-Distill-14B`, `Gemma-2-27B` (Q4), `Qwen2.5-Coder-14B` |
| **32 GB – 36 GB RAM** | Models up to **32B** parameters | `Qwen2.5-32B-Instruct`, `DeepSeek-R1-Distill-32B`, `Codestral-22B` |
| **64 GB – 128 GB RAM** | Models up to **70B – 120B** parameters | `Llama-3.3-70B-Instruct` (Q4/Q8), `Mistral-Large-2 (123B)` (Q3/Q4) |

---

## 🚀 Universal Execution Handbook: How to Run Any Model

### Engine 1: `llama.cpp` (`llama-cli` & `llama-server`)
**Best for:** Local macOS execution on Apple Silicon GPU via Metal, edge devices, zero-dependency C++ performance.

#### A. Interactive CLI Chat (Direct Hugging Face Download)
```bash
# General Chat with Gemma 2
llama-cli -hf bartowski/gemma-2-2b-it-GGUF:Q4_K_M -ngl 99 -c 8192

# Deep Reasoning with DeepSeek-R1 Distill 14B
llama-cli -hf bartowski/DeepSeek-R1-Distill-Qwen-14B-GGUF:Q4_K_M -ngl 99 -c 16384

# Coding & Terminal Assistant with Qwen 2.5 Coder
llama-cli -hf bartowski/Qwen2.5-Coder-14B-Instruct-GGUF:Q4_K_M -ngl 99 -c 16384
```

#### B. High-Speed Local OpenAI-Compatible Server
```bash
# Starts an API server at http://localhost:8080/v1
llama-server \
  -hf bartowski/Llama-3.3-70B-Instruct-GGUF:Q4_K_M \
  --port 8080 \
  --host 0.0.0.0 \
  -ngl 99 \
  -c 16384 \
  --flash-attn \
  --cont-batching
```

---

### Engine 2: Hugging Face `sentence-transformers` & `transformers`
**Best for:** Python pipelines, embeddings, custom PyTorch models, and multimodal document processing.

#### A. Dense Embedding Generation (Apple MPS / CUDA)
```python
import torch
from sentence_transformers import SentenceTransformer

device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
model = SentenceTransformer("google/embeddinggemma-2", device=device)
model.max_seq_length = 512

texts = ["Distributed consensus using Paxos and Raft algorithms."]
embeddings = model.encode(texts, normalize_embeddings=True)
print("Vector Shape:", embeddings.shape)
```

#### B. Generative Streaming Inference
```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextStreamer

model_id = "google/gemma-2-2b-it"
device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")

tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map=device)

streamer = TextStreamer(tokenizer, skip_prompt=True)
inputs = tokenizer("Describe FlashAttention-2 in 3 bullets:\n", return_tensors="pt").to(device)
_ = model.generate(**inputs, streamer=streamer, max_new_tokens=256)
```

---

### Engine 3: `vLLM` & `SGLang` (Enterprise High-Throughput Serving)
**Best for:** High-concurrency production deployments on Linux/NVIDIA servers.

```bash
# Install vLLM
pip install vllm

# Launch vLLM server with PagedAttention and Tensor Parallelism
vllm serve Qwen/Qwen2.5-72B-Instruct \
  --tensor-parallel-size 4 \
  --max-model-len 32768 \
  --port 8000 \
  --gpu-memory-utilization 0.95 \
  --enable-chunked-prefill
```

---

### Engine 4: Non-Autoregressive Decision APIs (`laya-client` / ONNX)
**Best for:** Sub-30ms classification, routing, and intent branching without format hallucinations.

```python
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

model_id = "convaiinnovations/laya"
device = "mps" if torch.backends.mps.is_available() else "cpu"

tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForSequenceClassification.from_pretrained(model_id).to(device)

context = "User account has been flagged for 5 consecutive failed logins from different countries."
question = "Select appropriate security action:"
options = ["Ignore", "Send MFA Challenge", "Lock Account Immediately"]

inputs = tokenizer(f"{context}\n\n{question}\n{options}", return_tensors="pt").to(device)
with torch.no_grad():
    probs = torch.softmax(model(**inputs).logits, dim=-1)[0].cpu().numpy()

for opt, p in zip(options, probs):
    print(f"{opt}: {p*100:.1f}%")
```

---

## 📊 Benchmark Reference Index

* **Reasoning & Math:** [DeepSeek-R1 Paper](https://arxiv.org/abs/2501.12948) (AIME, MATH-500, Codeforces)
* **Function Calling:** [Berkeley Function Calling Benchmark (BFCL)](https://gorilla.cs.berkeley.edu/leaderboard.html)
* **Text & Code Embeddings:** [Massive Text Embedding Benchmark (MTEB) Leaderboard](https://huggingface.co/spaces/mteb/leaderboard)
* **Document Parsing & OCR:** [OmniDocBench Leaderboard](https://github.com/opendatalab/OmniDocBench)
* **Inference Arena:** [LMSYS Chatbot Arena Leaderboard](https://chat.lmsys.org/)
