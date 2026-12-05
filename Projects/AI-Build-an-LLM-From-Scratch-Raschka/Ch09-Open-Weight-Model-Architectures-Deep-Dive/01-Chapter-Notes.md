# Chapter 9: Open-Weight Model Architectures — Complete Deep Dive

| Field | Details |
|---|---|
| **Module** | [Build an LLM From Scratch — Module Index](../README.md) |
| **Book Chapters** | *Ahead of AI: The Big LLM Architecture Comparison* |
| **Prerequisites** | [Chapter 8: Reasoning LLMs & GRPO](../Ch08-Reasoning-LLMs-GRPO-and-Big-Architecture-Comparison/01-Chapter-Notes.md), [Open-Weight Models Catalog](../../AI-Open-Weight-Models/README.md) |
| **Companion Lab** | [ch09_open_weight_archs.py](ch09_open_weight_archs.py) |
| **Solved Numericals** | [02-Solved-Numericals.md](02-Solved-Numericals.md) |
| **Key Concepts** | GPT-2/3, Llama 3/4 (iRoPE), DeepSeek-V3/R1/V3.2 (MLA + DSA), Gemma 3 (5:1 SWA), OLMo 2 (Post-LN + QK-Norm), Qwen 3, Mixtral |

---

## 1. Chapter Overview & Visual Architecture

Every frontier open-weight LLM builds on the same Transformer core, yet each lab optimizes a different bottleneck: KV-cache memory, active-to-total parameter ratio, or multi-trillion-token training stability. This capstone chapter maps every design choice from Chapters 1–8 onto concrete production architectures—GPT-2/3, Llama 3/4, DeepSeek-V3/R1/V3.2, Gemma 3, OLMo 2, Qwen 3, and Mixtral.

```mermaid
flowchart TB
    CORE["Transformer Backbone"] --> KV["KV-Cache Bottleneck"]
    CORE --> CAP["Capacity vs. FLOPs"]
    CORE --> STAB["Training Stability"]
    KV -->|"GQA + iRoPE"| LLAMA["Llama 3 and Llama 4"]
    KV -->|"MLA + DSA"| DS["DeepSeek-V3 / R1 / V3.2"]
    KV -->|"5:1 SWA + Global"| GEM["Gemma 3"]
    CAP -->|"Fine-Grained + Shared MoE"| DS
    CAP -->|"Alternating Coarse MoE"| LLAMA
    CAP -->|"Top-2 of 8 MoE"| MIX["Mixtral 8x7B"]
    STAB -->|"Post-LN + QK-Norm"| OLMO["OLMo 2"]
    STAB -->|"Pre-RMSNorm + QK-Norm"| QWEN["Qwen 3"]
```

---

## 2. Beginner Intuition ("Why This Exists")

Every modern open-weight LLM shares the same Transformer backbone, yet each frontier lab makes **different bets** on the hardest bottlenecks in AI:
- **KV-Cache Memory Bottleneck:** DeepSeek bets on **MLA** (compress KV into a tiny latent); Gemma 3 bets on **5:1 Sliding Window Attention**; Llama/Qwen bet on **GQA**.
- **Capacity vs. Inference FLOPs:** DeepSeek-V3 and Llama 4 bet on **Sparse MoE** (in opposite styles: fine-grained + shared experts vs. fewer larger alternating experts!).
- **Training Stability at Scale:** OLMo 2 bets on **Post-LN RMSNorm + QK-Norm**; Gemma 2/3 bet on **Double Sandwich RMSNorm + Logit Soft-Capping**.

---

## 3. Core Mathematics & Architecture-by-Architecture Breakdown

### 3.1 The Baseline: GPT-2 / GPT-3

```text
x -> LayerNorm -> MHA (Causal) -> + -> LayerNorm -> MLP (GELU, 4d) -> +
```

- **Specs:** Learned Absolute PE ($C=1024$–$2048$), MHA ($H_{kv} = H_q$), Post/Pre-LayerNorm with biases, GELU FFN, Weight-tied embeddings.
- **Bottleneck:** Huge KV-cache ($H_{kv}=H_q$), learned PE cannot extrapolate, GELU FFN lacks gating.

### 3.2 Meta Llama 3 & Llama 4 (Maverick / Scout)

- **Llama 3 (Dense 8B / 70B / 405B):**
  - **Pre-RMSNorm**, **GQA** ($H_q=32, H_{kv}=8$), **SwiGLU** FFN, **RoPE** with high base $\theta = 500{,}000$ for $128\text{k}$ context, $128\text{k}$ BPE vocab.
- **Llama 4 (Maverick 400B total / 17B active; Scout 109B total / 17B active):**
  - **Alternating Dense & MoE Layers:** Instead of making every layer MoE, Llama 4 alternates dense SwiGLU layers and MoE layers (with **fewer, larger experts** + 1 shared expert, e.g. 16 or 128 routed experts with $k=1$ active + 1 shared).
  - **iRoPE (Interleaved RoPE + NoPE):** Alternates RoPE layers with **No-Positional-Encoding (NoPE)** layers + temperature scaling to generalize to $10\text{M}$ context (Scout)!

### 3.3 DeepSeek-V3 / R1 / V3.2 (The Efficiency Pioneer)

```text
x -> RMSNorm -> MLA (compressed c_KV + decoupled RoPE) -> + -> RMSNorm -> DeepSeekMoE (Shared + Top-8/256 Fine-Grained, Aux-Loss-Free) -> +
```

- **Multi-Head Latent Attention (MLA):** Compresses KV into $d_c = 512$ latent vector $\mathbf{c}_t^{KV} \in \mathbb{R}^{d_c}$ + $d_r = 64$ decoupled RoPE key, shrinking KV-cache by $> 90\%$ vs. MHA while absorbing $\mathbf{W}^{UK}, \mathbf{W}^{UV}$ into $\mathbf{W}^Q, \mathbf{W}^O$ at inference.
- **Fine-Grained + Shared MoE (671B total / 37B active):** Splits FFNs into $256$ small routed experts ($k=8$ active) + $1$ always-active Shared Expert, with **Auxiliary-Loss-Free dynamic bias** $b_i$ for load balancing.
- **Multi-Token Prediction (MTP):** Predicts $t+1$ and $t+2$ during pretraining for denser gradients + free speculative decoding at inference.
- **DeepSeek-V3.2 Sparse Attention (DSA):** Adds a fast **Lightning Indexer** to select only the top-$k$ most relevant past tokens in $128\text{k}+$ contexts.

### 3.4 Google Gemma 2 & Gemma 3 (Memory-Frugal Multilingual)

- **5:1 Sliding Window Attention (SWA) Interleaving:** Five local layers (small window $W = 1024$ tokens) for every **1 global** full-context layer ($128\text{k}$). Cuts KV-cache memory by **$> 5\times$** with virtually zero long-context loss!
- **Double Sandwich RMSNorm:** Applies RMSNorm **both before AND after** Attention and FFN sublayers inside the residual block for ultra-smooth gradient norms.
- **QK-Norm + Soft-Capping:** Normalizes $\mathbf{Q}, \mathbf{K}$ and caps attention/output logits via:

$$
\text{logits}_{\text{capped}} = c \cdot \tanh\!\left(\frac{\text{logits}}{c}\right).
$$

- **256k SentencePiece Vocab:** Huge vocabulary improves multilingual compression (fewer tokens per sentence).

### 3.5 AllenAI OLMo 2 (Open-Science Stability)

- **Post-LN RMSNorm (Inside Residual):** Places RMSNorm *after* Attention and FFN (`x + Norm(Attn(x))`), which initially sounds unstable — **rescued by pairing with QK-Norm** (`Norm(Q) @ Norm(K).T`)!
- **Why?** Raschka notes OLMo 2 showed that Post-LN + QK-Norm eliminates loss spikes during multi-trillion-token training while keeping weights cleaner than standard Pre-LN.

### 3.6 Alibaba Qwen 2.5 & Qwen 3 (Dense & MoE)

- **Qwen3 Dense (0.6B–32B) & MoE (30B-A3B, 235B-A22B):**
  - Combines **GQA + QK-Norm + SwiGLU + RoPE** ($\text{base}=10^6$), drops QKV biases in Qwen3 (unlike Qwen2.5 which kept QKV biases for length extrapolation).
  - **Unified Thinking / Non-Thinking Mode:** Single model trained to switch smoothly between `<think>...</think>` reasoning traces and fast direct replies!

### 3.7 Mistral 7B & Mixtral 8x7B / 8x22B

- **Mixtral 8x7B (46.7B total / 12.9B active):** Classic **coarse-grained MoE** with $E = 8$ full-sized SwiGLU experts per layer, Top-2 routing, shared GQA Attention, and Auxiliary Load-Balancing Loss.

### 3.8 Master Comparison Matrix

| Model | Attention | KV Compression | FFN / MoE | Norm & Stability | Standout Trick |
|---|---|---|---|---|---|
| **GPT-2** | MHA | None ($1\times$) | Dense GELU | Pre-LN + bias | Weight-tied embeddings |
| **Llama 3** | GQA | $4\times$–$8\times$ | Dense SwiGLU | Pre-RMSNorm | $\theta = 500\text{k}$ RoPE |
| **Llama 4** | GQA + iRoPE | $4\times$–$8\times$ | Alternating Dense / Coarse MoE | Pre-RMSNorm + QK-Norm | NoPE layers for 10M ctx |
| **DeepSeek-V3/V3.2** | MLA (+ DSA) | $>14\times$ | Fine-grained MoE + Shared | Pre-RMSNorm + Aux-Free | Matrix absorption + MTP |
| **Gemma 3** | 5:1 SWA + Global | $>5\times$ | Dense GeGLU | Double Sandwich RMSNorm + QK-Norm | 256k vocab + Logit cap |
| **OLMo 2** | MHA / GQA | $1\times$–$4\times$ | Dense SwiGLU | **Post-LN RMSNorm + QK-Norm** | Extreme training stability |
| **Qwen 3** | GQA | $4\times$–$8\times$ | Dense & Fine MoE | Pre-RMSNorm + QK-Norm | Unified Think/Non-Think |
| **Mixtral 8x7B** | GQA + SWA | $4\times$ | Coarse Top-2/8 MoE | Pre-RMSNorm + Aux Loss | Classic sparse MoE |

### 3.9 Step-by-Step "Trivial" Details Explained

1. **Why does Gemma 3's 5:1 SWA-to-Global ratio save $> 5\times$ KV-cache without breaking long-context reasoning?**
   In $L = 30$ layers, $25$ local layers only cache the last $W = 1024$ tokens (capped memory, independent of $T = 128\text{k}$!), while $5$ global layers cache the full $128\text{k}$ context. Because local layers stack $5$ deep between every global layer, local features propagate $5 \times 1024 = 5120$ tokens before hitting a global aggregator!
2. **Why does DeepSeek-V3 use *Fine-Grained* MoE ($256$ small experts, $k=8$) instead of Mixtral's *Coarse* MoE ($8$ large experts, $k=2$)?**
   Combinatorial specialization! Choosing $2$ out of $8$ gives only $\binom{8}{2} = 28$ expert combinations per token. Choosing $8$ out of $256$ gives $\binom{256}{8} \approx 4.4 \times 10^{14}$ combinations — allowing far finer specialization at the exact same active parameter count!
3. **Why does QK-Norm work so well with Post-LN in OLMo 2?**
   Without QK-Norm, Post-LN can amplify attention logit variance in deep layers, causing sudden loss spikes. Normalizing $\mathbf{Q}$ and $\mathbf{K}$ per head bounds the maximum dot-product magnitude before softmax, taming Post-LN completely!

---

## 4. Algorithms, Failure Modes & Edge Cases

### Failure Modes & Edge Cases

- **SWA Window Truncation on Global Retrieval:** Pure sliding-window models lose exact recall beyond $L \times W$ tokens unless interleaved with global attention layers (like Gemma 3's 5:1 ratio).
- **MoE Expert Imbalance at Deployment:** Even with balanced training, domain-shifted inference batches (e.g., 100% Python code) can overload a few experts on specific GPUs, creating All-to-All straggler bottlenecks.
- **Logit Soft-Capping vs. FlashAttention Kernels:** Non-linear `tanh` soft-capping on attention logits requires custom fused kernels; standard FlashAttention-2 implementations must be patched or replaced with FlexAttention/custom Triton kernels.
- **Large-Vocab Softmax Bottleneck:** Vocabularies like Gemma 3's $256\text{k}$ make the final $\mathbf{h}\mathbf{E}_{\text{tok}}^\top$ projection a major fraction of memory bandwidth and compute for small models ($1\text{B}$–$4\text{B}$).

---

## 5. Lab & Companion Walkthrough

- **Companion Python Lab ([ch09_open_weight_archs.py](ch09_open_weight_archs.py)):** Computes Gemma 3's 5:1 SWA KV-cache savings at $64\text{k}$ context ($5.565\times$ reduction), compares combinatorial expert capacity between Mixtral ($\binom{8}{2}=28$) and DeepSeek-V3 ($\binom{256}{8}$), and verifies QK-Norm's bounded dot-product effect.
- **Solved Numericals ([02-Solved-Numericals.md](02-Solved-Numericals.md)):** Walks through the Gemma 3 KV-cache slot calculation and MoE combinatorial capacity math.

---

## 6. Summary, Key Takeaways & Navigation

- **KV-cache compression defines modern serving:** MLA (DeepSeek), 5:1 SWA (Gemma 3), and GQA (Llama/Qwen) are three distinct engineering solutions to the same memory-bandwidth wall.
- **Fine-grained + shared MoE dominates frontier scaling:** Splitting FFNs into many small routed experts plus always-active shared experts yields orders of magnitude more specialization combinations per FLOP.
- **QK-Norm is the universal stabilizer:** Normalizing $\mathbf{Q}$ and $\mathbf{K}$ per head tames attention logit growth across Pre-LN, Post-LN (OLMo 2), and Double-Sandwich (Gemma 3) architectures.

← [Previous: Ch 8 — Reasoning LLMs & GRPO](../Ch08-Reasoning-LLMs-GRPO-and-Big-Architecture-Comparison/01-Chapter-Notes.md) | [Module Index](../README.md) | Module Complete →
