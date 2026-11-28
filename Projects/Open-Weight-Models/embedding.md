# Dense & Multimodal Open-Weight Embedding Models

Dense vector embeddings form the foundation of Modern Information Retrieval, Semantic Search, and Retrieval-Augmented Generation (RAG). This guide details the state-of-the-art open-weight embedding models, their underlying architectures, parameter scales, disk footprints, Matryoshka support, and step-by-step execution recipes.

---

## 1. Master Comparison & Benchmark Matrix

| Model Identifier | Primary Developer | Architecture / Backbone | Parameters | Raw Weights (BF16) | GGUF Quant (Q8 / Q4) | Output Dims (MRL) | Max Context | MTEB Avg / Retrieval |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`google/embeddinggemma-2`** | Google DeepMind | Gemma-2 (Text+Vision+Audio) | 740M | 1.49 GB | ~850MB / ~480MB | 768 (128, 256, 512) | 8,192 | 68.4 / 58.2 |
| **`google/embeddinggemma-300m`** | Google DeepMind | Bidirectional Gemma | 300M | 620 MB | ~350MB / ~210MB | 768 (128, 256, 512) | 8,192 | 65.1 / 55.4 |
| **`BAAI/bge-m3`** | BAAI | XLM-RoBERTa (Dense+Sparse+Multi) | 568M | 1.14 GB | ~610MB / ~360MB | 1,024 | 8,192 | 67.8 / 56.9 |
| **`BAAI/bge-en-icl`** | BAAI | Llama-based In-Context Embedder | 7.1B | 14.2 GB | ~7.8GB / ~4.5GB | 4,096 | 32,768 | 71.4 / 62.1 |
| **`BAAI/bge-large-en-v1.5`** | BAAI | BERT-large | 335M | 670 MB | ~360MB / ~220MB | 1,024 | 512 | 64.2 / 54.3 |
| **`nomic-ai/nomic-embed-text-v1.5`** | Nomic AI | NomicBERT (Rotary, SwiGLU) | 137M | 275 MB | ~150MB / ~95MB | 768 (64 to 768) | 8,192 | 62.3 / 52.8 |
| **`Alibaba-NLP/gte-Qwen2-7B-instruct`** | Alibaba | Qwen-2 7B Dense | 7.07B | 14.1 GB | ~7.6GB / ~4.4GB | 3,584 | 32,768 | 72.8 / 63.5 |
| **`Alibaba-NLP/gte-multilingual-base`** | Alibaba | Modern RoBERTa (ALiBi) | 305M | 610 MB | ~330MB / ~200MB | 768 | 8,192 | 66.5 / 55.8 |
| **`jinaai/jina-embeddings-v3`** | Jina AI | XLM-RoBERTa + 5 LoRA Adapters | 570M | 1.15 GB | ~620MB / ~370MB | 1,024 (32 to 1024) | 8,192 | 68.6 / 59.1 |
| **`Snowflake/snowflake-arctic-embed-m-v1.5`** | Snowflake | RoBERTa-based | 109M | 218 MB | ~120MB / ~75MB | 768 (256 to 768) | 512 | 62.9 / 53.4 |
| **`Salesforce/SFR-Embedding-2_R`** | Salesforce | Mistral-7B Base | 7.11B | 14.2 GB | ~7.8GB / ~4.5GB | 4,096 | 32,768 | 72.1 / 62.9 |

---

## 2. Deep Dive: Top Open-Weight Embedding Models

### 1. Google EmbeddingGemma Family
* **Developers:** Google DeepMind
* **Models:**
  * `google/embeddinggemma-2` (~740M params, multimodal)
  * `google/embeddinggemma-300m` (~300M params, text-only)
* **Architecture:**
  * Built using a bidirectional attention adaptation of the Gemma-2 architecture.
  * In `embeddinggemma-2`, the model integrates a 270M text backbone with modular 170M vision and 300M audio encoders into a shared 768-dimensional space.
  * Employs Per-Layer Embeddings (PLE) and projection heads trained with contrastive learning.
* **Matryoshka Representation Learning (MRL):**
  * Natively trained to preserve semantic ranking when truncating vectors from 768 down to 512, 256, or 128 dimensions. Truncating to 256 dimensions retains ~98% of the retrieval accuracy while slashing storage and search compute by 66%.
* **Strengths:** Multimodal vector alignment, native code and technical text comprehension, low memory footprint.
* **Caveats:** Use BF16 or FP32 precision. Standard FP16 can yield `NaN` values due to Gemma-2 attention scaling.

### 2. BAAI BGE (Beijing Academy of Artificial Intelligence) Family
* **Key Models:**
  * `BAAI/bge-m3`: The "multi-lingual (100+ languages), multi-functional, multi-granularity" powerhouse.
  * `BAAI/bge-en-icl`: In-context learning embedding model that prepends task descriptions and few-shot pairs.
  * `BAAI/bge-large-en-v1.5`: The classic standard for English sentence similarity.
* **Hybrid Search Advantage in `bge-m3`:**
  * Computes three representations in a single pass:
    1. **Dense Vectors** (1024-d semantic embedding).
    2. **Sparse Vectors** (Lexical weights mimicking BM25 token relevance).
    3. **Multi-Vector ColBERT representations** (Token-level interaction matrix).
* **Reranker Companion:** Pair with `BAAI/bge-reranker-v2-m3` (cross-encoder) for a two-stage retrieval pipeline.

### 3. Nomic Embed (`nomic-embed-text-v1.5` & `v2-moe`)
* **Developer:** Nomic AI
* **Key Innovations:**
  * Full data transparency: Open training data, open weights, open code.
  * Rotary Positional Embeddings (RoPE) supporting full 8,192 token contexts.
  * Matryoshka support from 64 dimensions to 768 dimensions.
  * Highly optimized inference speed: Only 137M parameters, encoding thousands of sentences per second on modern CPUs.

### 4. Alibaba GTE & Qwen2-GTE
* **Key Models:**
  * `Alibaba-NLP/gte-Qwen2-7B-instruct` (State of the art on large-scale MTEB leaderboard).
  * `Alibaba-NLP/gte-Qwen2-1.5B-instruct` (Ideal balance of speed and 32k context).
* **Architecture:**
  * Fine-tuned from Qwen-2 foundation models using bidirectional attention masking.
  * Instruction-aware: Allows task-specific prefixing (e.g., `"Instruct: Given a financial question, retrieve relevant corporate balance sheet sections\nQuery: ..."`).

### 5. Jina Embeddings v3 (`jinaai/jina-embeddings-v3`)
* **Developer:** Jina AI
* **Key Innovations:**
  * 570M parameter multilingual encoder with **task-specific LoRA adapters** baked directly into the model:
    * `retrieval.query`: Generates asymmetric query vectors for search.
    * `retrieval.passage`: Generates asymmetric document passage vectors.
    * `separation`: For clustering and topic modeling.
    * `classification`: For linear classifiers.
    * `text-matching`: For symmetric STS (semantic textual similarity).
  * Flexible dimensionality from 32 to 1024.

---

## 3. How to Run Open-Weight Embedding Models

### Method A: Python with `sentence-transformers` (Recommended for Local Workflows)

```python
import torch
from sentence_transformers import SentenceTransformer

# 1. Load model with Apple Silicon Metal (MPS) or CUDA
device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
model = SentenceTransformer("google/embeddinggemma-2", device=device)

# 2. Configure maximum sequence length (prevent OOM on long texts)
model.max_seq_length = 512

# 3. Documents and Queries
documents = [
    "Pipeline parallelism partitions layers across GPUs to avoid memory overflow.",
    "Tensor parallelism splits weight matrices across multiple devices within a node.",
    "Data parallelism replicates model weights and shards batch samples using AllReduce."
]
query = "How to split layers across different accelerators?"

# 4. Generate normalized embeddings (L2 normalization enables fast dot product)
doc_embeddings = model.encode(documents, normalize_embeddings=True, convert_to_numpy=True)
query_embedding = model.encode(query, normalize_embeddings=True, convert_to_numpy=True)

# 5. Compute cosine similarities via dot product
scores = doc_embeddings @ query_embedding
for doc, score in zip(documents, scores):
    print(f"[{score*100:.1f}%] {doc}")
```

### Method B: Low-Latency Embedding Server with `llama.cpp` (`llama-server`)

Run an OpenAI-compatible `/v1/embeddings` HTTP endpoint using GGUF quantization:

```bash
# 1. Start the server using a GGUF checkpoint from Hugging Face
llama-server \
  -hf ggml-org/embeddinggemma-2-GGUF:BF16 \
  --embeddings \
  --port 8080 \
  -ngl 99 \
  -c 8192

# 2. Query the server using standard curl or OpenAI client
curl http://localhost:8080/v1/embeddings \
  -H "Content-Type: application/json" \
  -d '{
    "input": ["Deep dive into ZeRO stage 3 memory offloading"],
    "model": "embeddinggemma-2"
  }'
```

### Method C: Matryoshka Truncation (Saving 70% Storage & Compute)

```python
import numpy as np
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("google/embeddinggemma-2")

text = "Large language model memory anatomy and FLOP calculations."
full_embedding = model.encode(text) # Shape (768,)

# Truncate to 256 dimensions
truncated = full_embedding[:256]

# Crucial step: Re-normalize after truncation!
truncated_normalized = truncated / np.linalg.norm(truncated)
print("Truncated vector shape:", truncated_normalized.shape)
```
