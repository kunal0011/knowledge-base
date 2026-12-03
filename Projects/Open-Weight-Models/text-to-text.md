# Text-to-Text & Reasoning Open-Weight LLMs

Open-weight Large Language Models (LLMs) now rival proprietary frontier models across general reasoning, coding, mathematical problem-solving, and conversational intelligence. This reference provides an exhaustive architectural and deployment breakdown of the premier open-weight generative model families.

---

## 1. Master Model Comparison & Sizing Matrix

| Model Identifier | Developer | Architecture | Total Params | Active Params | Raw BF16 Size | GGUF Q4_K_M | Context Window | Key Strengths |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`DeepSeek-R1` / `R1-0528`** | DeepSeek | MoE (MLA + DeepSeekMoE) | 671B | 37B | ~670 GB (FP8) | ~390 GB | 128k | Frontier-level chain-of-thought reasoning, math & code |
| **`DeepSeek-V3` / `V3.1`** | DeepSeek | MoE (MLA + DeepSeekMoE) | 671B | 37B | ~670 GB (FP8) | ~390 GB | 128k | General reasoning, world knowledge, speed-to-compute ratio |
| **`Qwen3-235B-A22B`** | Alibaba Cloud | MoE (Hybrid Thinking) | 235B | 22B | ~470 GB | ~135 GB | 128k | Hybrid `/think` & `/no_think` toggle; SOTA open-weight MoE |
| **`Qwen3-32B` / `QwQ-32B`** | Alibaba Cloud | Dense Transformer (GQA) | 32.8B | 32.8B | ~65 GB | **~20.0 GB** | 128k | Flagship 32B reasoning & agentic tool-use model |
| **`Llama-4-Maverick`** | Meta AI | MoE (128 Experts, Multimodal) | 400B | 17B | ~800 GB | ~230 GB | 1M | Native vision-text MoE; beats GPT-4o at 17B active cost |
| **`Llama-4-Scout`** | Meta AI | MoE (16 Experts, iRoPE) | 109B | 17B | ~218 GB | ~64 GB | **10M** | Interleaved RoPE + NoPE for extreme 10M-token context |
| **`Gemma-3-27B-it`** | Google DeepMind | Dense (5:1 Local:Global + Vision) | 27.4B | 27.4B | ~55 GB | **~16.8 GB** | 128k | Native multimodal, 128K context; fits 24GB–32GB GPUs/Macs |
| **`Gemma-3-12B-it` / `4B-it`** | Google DeepMind | Dense (5:1 Local:Global + Vision) | 12B / 4B | 12B / 4B | ~24 / 8 GB | **~7.5 / 2.6 GB** | 128k | Compact multimodal 128K models for laptops & edge |
| **`DeepSeek-R1-Distill-Qwen-32B`** | DeepSeek / Qwen | Dense Transformer | 32.5B | 32.5B | ~65 GB | **~19.8 GB** | 128k | Fits in 24GB-32GB Macs; crushes AIME & MATH benchmarks |
| **`DeepSeek-R1-Distill-Qwen-14B`** | DeepSeek / Qwen | Dense Transformer | 14.7B | 14.7B | ~29.5 GB | **~9.1 GB** | 128k | High-density reasoning on single consumer GPU / Mac |
| **`DeepSeek-R1-Distill-Qwen-7B`** | DeepSeek / Qwen | Dense Transformer | 7.6B | 7.6B | ~15.2 GB | **~4.7 GB** | 128k | Ultra-fast local reasoning engine (<5 GB RAM) |
| **`Llama-3.3-70B-Instruct`** | Meta AI | Dense Transformer (GQA) | 70.6B | 70.6B | ~141 GB | **~43.2 GB** | 128k | Benchmark leader in 70B class; matches 3.1 405B quality |
| **`Llama-3.1-8B-Instruct`** | Meta AI | Dense Transformer (GQA) | 8.03B | 8.03B | ~16.1 GB | **~4.9 GB** | 128k | Lightweight gold standard for local agents and RAG |
| **`Llama-3.1-405B-Instruct`** | Meta AI | Dense Transformer (GQA) | 405B | 405B | ~810 GB | ~230 GB | 128k | Open research frontier model for synthetic data & distillation |
| **`Llama-3.2-3B-Instruct`** | Meta AI | Dense Transformer (GQA) | 3.21B | 3.21B | ~6.4 GB | **~2.0 GB** | 128k | Mobile & edge deployment, ultra-fast latency |
| **`Qwen2.5-72B-Instruct`** | Alibaba Cloud | Dense Transformer (GQA) | 72.7B | 72.7B | ~145 GB | **~44.5 GB** | 128k | Comprehensive coding, multilingual, and tool execution |
| **`Qwen2.5-32B-Instruct`** | Alibaba Cloud | Dense Transformer (GQA) | 32.5B | 32.5B | ~65 GB | **~19.8 GB** | 128k | Best accuracy-to-memory trade-off for 24-32GB machines |
| **`Qwen2.5-Coder-32B-Instruct`** | Alibaba Cloud | Dense Coding Specialist | 32.5B | 32.5B | ~65 GB | **~19.8 GB** | 128k | Matches GPT-4o on HumanEval, SWE-bench, and repo coding |
| **`Gemma-2-27B-it`** | Google DeepMind | Dense (Sliding + Global) | 27.2B | 27.2B | ~54.4 GB | **~16.5 GB** | 8k | Compact enterprise reasoning; fits within 24GB Unified RAM |
| **`Gemma-2-9B-it`** | Google DeepMind | Dense (Sliding + Global) | 9.24B | 9.24B | ~18.5 GB | **~5.8 GB** | 8k | Outperforms most 13B-20B models on MMLU and reasoning |
| **`Gemma-2-2B-it`** | Google DeepMind | Dense (Sliding + Global) | 2.61B | 2.61B | ~5.2 GB | **~1.6 GB** | 8k | Runs at ~100 tokens/sec on Apple M-series chips |
| **`Mistral-Large-2 (123B)`** | Mistral AI | Dense Transformer | 123B | 123B | ~246 GB | ~75 GB | 128k | Multilingual flagship, 80+ coding languages, advanced JSON |
| **`Mistral-NeMo-12B-Instruct`** | Mistral / NVIDIA | Dense (Tekken Tokenizer) | 12.2B | 12.2B | ~24.4 GB | **~7.5 GB** | 128k | High-efficiency 128k context with multi-lingual compression |
| **`Phi-4 (14B)`** | Microsoft | Dense (Synthetic Pretrained) | 14.7B | 14.7B | ~29.4 GB | **~9.1 GB** | 16k | SOTA mathematical reasoning and academic benchmark leader |

---

## 2. In-Depth Architectural Profiles

### 1. DeepSeek-R1 & DeepSeek-V3
* **Multi-Head Latent Attention (MLA):** Compresses the Key-Value (KV) cache into low-dimensional latent vectors ($d_c = 512$), reducing KV cache VRAM footprint by up to **93.3%** compared to standard Multi-Head Attention (MHA). This allows serving massive batch sizes and long contexts with minimal VRAM.
* **DeepSeekMoE Architecture:** Fine-grained expert routing with 256 routed experts and 1 shared expert (8 routed experts activated per token). Total parameters: 671B; Active parameters: 37B.
* **Reasoning via Large-Scale RL (R1):** DeepSeek-R1 pioneered pure Reinforcement Learning (RL) cold starts without supervised fine-tuning (SFT), discovering natural chain-of-thought verification, reflection, and test-time search loops autonomously.
* **Distilled Small Models:** DeepSeek distilled R1's reasoning patterns directly into dense Qwen and Llama backbones (1.5B, 7B, 8B, 14B, 32B, 70B), creating small, local reasoning models that can run locally on laptops while scoring >90% on MATH-500.

### 2. Meta Llama 3.3 & Llama 3.1 Family
* **Llama 3.3 70B:** Delivers the intelligence and capabilities of the original 405B flagship in a 70B parameter footprint through advanced post-training distillation, online RLHF, and DPO.
* **Grouped-Query Attention (GQA):** Employs 8 KV heads with 64 Query heads ($8\times$ ratio), maintaining high inference throughput while sustaining 128,000-token context windows.
* **Tiktoken 128k Vocabulary:** Efficient tokenization across English, code, and non-English scripts, drastically lowering token counts per paragraph compared to older 32k tokenizers.

### 3. Alibaba Qwen 2.5 Family
* **Density Range:** Spans from 0.5B to 72B parameters, sharing the exact same tokenizer and post-training data curation.
* **Qwen 2.5-Coder:** Specifically trained on 5.5 trillion tokens of code, repository git histories, synthetic code reasoning, and multi-file debugging datasets. The 32B variant rivaling Claude 3.5 Sonnet on SWE-bench Verified.
* **Multilingual Depth:** Highly optimized support for 29+ languages across Europe, East Asia, and the Middle East.

### 4. Google Gemma 2 Family
* **Alternating Attention Architecture:** Interleaves **Local Sliding Window Attention** (window size: 4,096) with **Global Full Attention** every alternate layer. This cuts attention KV compute in half while preserving global document coherence.
* **Logit Soft-Capping:** Applies $\text{soft\_cap} \times \tanh(\text{logits} / \text{soft\_cap})$ to attention logits (cap: 50.0) and final output projection (cap: 30.0). Prevents gradient explosion and logit drift during extreme long-context generation.
* **Post-Norm & Pre-Norm Hybrid:** Utilizes RMSNorm before and after transformer blocks for numerical stability.

### 5. Microsoft Phi-4 (14B)
* **Synthetic Data Curation:** Trained predominantly on meticulously synthesized academic textbooks, step-by-step mathematical proofs, and verified programming exercises.
* **Efficiency:** Achieves scores competitive with 70B parameter models on STEM and coding benchmarks while requiring only ~9 GB of RAM in 4-bit quantization.

---

## 3. How to Run Open-Weight LLMs

### Method A: High-Performance CLI & Server with `llama.cpp`

`llama.cpp` compiles natively with Apple Silicon Metal acceleration, enabling zero-copy unified memory execution.

#### 1. Interactive Terminal Chat (Instant Run from Hugging Face)
```bash
# Run Gemma 2 2B (blazing fast, ~100 tokens/sec)
llama-cli -hf bartowski/gemma-2-2b-it-GGUF:Q4_K_M -ngl 99 -c 8192

# Run DeepSeek-R1 Distill Qwen 14B Reasoning Model
llama-cli -hf bartowski/DeepSeek-R1-Distill-Qwen-14B-GGUF:Q4_K_M -ngl 99 -c 16384

# Run Qwen 2.5-Coder 32B (on a 24GB or 32GB Mac)
llama-cli -hf bartowski/Qwen2.5-Coder-32B-Instruct-GGUF:Q4_K_M -ngl 99 -c 8192
```

#### 2. Launching an OpenAI-Compatible API Server
```bash
llama-server \
  -hf bartowski/Llama-3.3-70B-Instruct-GGUF:Q4_K_M \
  --port 8000 \
  --host 0.0.0.0 \
  -ngl 99 \
  -c 32768 \
  --flash-attn
```

---

### Method B: Python Streaming with Hugging Face `transformers`

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextStreamer

model_id = "google/gemma-2-2b-it"

# Device selection: Apple Silicon Metal (mps) or NVIDIA (cuda)
device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")

tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    torch_dtype=torch.bfloat16,
    device_map=device
)

messages = [
    {"role": "system", "content": "You are an expert distributed systems engineer."},
    {"role": "user", "content": "Explain how Raft prevents split-brain during network partitions."}
]

prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer(prompt, return_tensors="pt").to(device)

streamer = TextStreamer(tokenizer, skip_prompt=True)
_ = model.generate(
    **inputs,
    streamer=streamer,
    max_new_tokens=512,
    temperature=0.6,
    top_p=0.95
)
```

---

### Method C: Production Batch Serving with `vLLM`

For multi-user, high-throughput enterprise deployments on Linux/NVIDIA servers:

```bash
# Install vLLM
pip install vllm

# Serve Qwen 2.5 72B with Tensor Parallelism across 4 GPUs
vllm serve Qwen/Qwen2.5-72B-Instruct \
  --tensor-parallel-size 4 \
  --max-model-len 32768 \
  --port 8000 \
  --gpu-memory-utilization 0.92 \
  --enable-chunked-prefill
```

### Method D: Quantization & Inference Acceleration Playbook
| Format / Engine | Best Use Case | Trade-Offs |
| :--- | :--- | :--- |
| **`GGUF` (`Q4_K_M`, `Q5_K_M`, `IQ4_XS`)** | Apple Silicon Metal / CPU+GPU hybrid (`llama.cpp`, `Ollama`) | `Q4_K_M` keeps critical attention/output layers at 6-bit; near-lossless |
| **`AWQ` / `GPTQ` (4-bit)** | High-throughput NVIDIA GPU serving (`vLLM`, `SGLang`) | Marlin kernel gives $3\times$ decode speedup over FP16 |
| **`FP8` (E4M3)** | NVIDIA H100 / B200 Hopper/Blackwell Tensor Cores | $2\times$ throughput with virtually zero perplexity degradation |
| **`SGLang` RadixAttention** | Multi-turn agents & shared system prompts | Reuses KV cache prefix trees automatically across requests |
| **Speculative Decoding (`EAGLE-2/3`)** | Low-batch interactive latency | Draft head predicts 3–5 tokens verified in 1 parallel forward pass ($2\text{--}3\times$ speedup) |
