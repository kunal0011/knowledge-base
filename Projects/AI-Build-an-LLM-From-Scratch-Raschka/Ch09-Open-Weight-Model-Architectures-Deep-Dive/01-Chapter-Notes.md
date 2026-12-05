# Chapter 9: Open-Weight Model Architectures — Complete Deep Dive
*(Synthesizing Sebastian Raschka's **Ahead of AI: The Big LLM Architecture Comparison** across Llama 3/4, DeepSeek-V3/R1/V3.2, Gemma 3, OLMo 2, Qwen3, and Mixtral)*

## 1. Beginner Intuition: Every Open-Weight Model Is a Different Engineering Bet
Every modern open-weight LLM shares the same Transformer backbone, yet each frontier lab makes **different bets** on the hardest bottlenecks in AI:
- **KV-Cache Memory Bottleneck:** DeepSeek bets on **MLA** (compress KV into a tiny latent); Gemma 3 bets on **5:1 Sliding Window Attention**; Llama/Qwen bet on **GQA**.
- **Capacity vs. Inference FLOPs:** DeepSeek-V3 and Llama 4 bet on **Sparse MoE** (in opposite styles: fine-grained + shared experts vs. fewer larger alternating experts!).
- **Training Stability at Scale:** OLMo 2 bets on **Post-LN RMSNorm + QK-Norm**; Gemma 2/3 bet on **Double Sandwich RMSNorm + Logit Soft-Capping**.

---

## 2. Architecture-by-Architecture Breakdown

### 2.1 The Baseline: GPT-2 / GPT-3
```text
x -> LayerNorm -> MHA (Causal) -> + -> LayerNorm -> MLP (GELU, 4d) -> +
```
- **Specs:** Learned Absolute PE ($C=1024$–$2048$), MHA ($H_{kv} = H_q$), Post/Pre-LayerNorm with biases, GELU FFN, Weight-tied embeddings.
- **Bottleneck:** Huge KV-cache ($H_{kv}=H_q$), learned PE cannot extrapolate, GELU FFN lacks gating.

### 2.2 Meta Llama 3 & Llama 4 (Maverick / Scout)
- **Llama 3 (Dense 8B / 70B / 405B):**
  - **Pre-RMSNorm**, **GQA** ($H_q=32, H_{kv}=8$), **SwiGLU** FFN, **RoPE** with high base $\theta = 500{,}000$ for $128\text{k}$ context, $128\text{k}$ BPE vocab.
- **Llama 4 (Maverick 400B total / 17B active; Scout 109B total / 17B active):**
  - **Alternating Dense & MoE Layers:** Instead of making every layer MoE, Llama 4 alternates dense SwiGLU layers and MoE layers (with **fewer, larger experts** + 1 shared expert, e.g. 16 or 128 routed experts with $k=1$ active + 1 shared).
  - **iRoPE (Interleaved RoPE + NoPE):** Alternates RoPE layers with **No-Positional-Encoding (NoPE)** layers + temperature scaling to generalize to $10\text{M}$ context (Scout)!

### 2.3 DeepSeek-V3 / R1 / V3.2 (The Efficiency Pioneer)
```text
x -> RMSNorm -> MLA (compressed c_KV + decoupled RoPE) -> + -> RMSNorm -> DeepSeekMoE (Shared + Top-8/256 Fine-Grained, Aux-Loss-Free) -> +
```
- **Multi-Head Latent Attention (MLA):** Compresses KV into $d_c = 512$ latent vector + $d_r = 64$ decoupled RoPE key, shrinking KV-cache by $> 90\%$ vs. MHA while absorbing $\mathbf{W}^{UK}, \mathbf{W}^{UV}$ into $\mathbf{W}^Q, \mathbf{W}^O$ at inference.
- **Fine-Grained + Shared MoE (671B total / 37B active):** Splits FFNs into $256$ small routed experts ($k=8$ active) + $1$ always-active Shared Expert, with **Auxiliary-Loss-Free dynamic bias** $b_i$ for load balancing.
- **Multi-Token Prediction (MTP):** Predicts $t+1$ and $t+2$ during pretraining for denser gradients + free speculative decoding at inference.
- **DeepSeek-V3.2 Sparse Attention (DSA):** Adds a fast **Lightning Indexer** to select only the top-$k$ most relevant past tokens in $128\text{k}+$ contexts.

### 2.4 Google Gemma 2 & Gemma 3 (Memory-Frugal Multilingual)
- **5:1 Sliding Window Attention (SWA) Interleaving:** Five local layers (small window $W = 1024$ tokens) for every **1 global** full-context layer ($128\text{k}$). Cuts KV-cache memory by **$> 5\times$** with virtually zero long-context loss!
- **Double Sandwich RMSNorm:** Applies RMSNorm **both before AND after** Attention and FFN sublayers inside the residual block for ultra-smooth gradient norms.
- **QK-Norm + Soft-Capping:** Normalizes $\mathbf{Q}, \mathbf{K}$ and caps attention/output logits via $c \cdot \tanh(\text{logits}/c)$ to prevent numerical spikes.
- **256k SentencePiece Vocab:** Huge vocabulary improves multilingual compression (fewer tokens per sentence).

### 2.5 AllenAI OLMo 2 (Open-Science Stability)
- **Post-LN RMSNorm (Inside Residual):** Places RMSNorm *after* Attention and FFN (`x + Norm(Attn(x))`), which initially sounds unstable — **rescued by pairing with QK-Norm** (`Norm(Q) @ Norm(K).T`)!
- **Why?** Raschka notes OLMo 2 showed that Post-LN + QK-Norm eliminates loss spikes during multi-trillion-token training while keeping weights cleaner than standard Pre-LN.

### 2.6 Alibaba Qwen 2.5 & Qwen 3 (Dense & MoE)
- **Qwen3 Dense (0.6B–32B) & MoE (30B-A3B, 235B-A22B):**
  - Combines **GQA + QK-Norm + SwiGLU + RoPE** ($\text{base}=10^6$), drops QKV biases in Qwen3 (unlike Qwen2.5 which kept QKV biases for length extrapolation).
  - **Unified Thinking / Non-Thinking Mode:** Single model trained to switch smoothly between `<think>...</think>` reasoning traces and fast direct replies!

### 2.7 Mistral 7B & Mixtral 8x7B / 8x22B
- **Mixtral 8x7B (46.7B total / 12.9B active):** Classic **coarse-grained MoE** with $E = 8$ full-sized SwiGLU experts per layer, Top-2 routing, shared GQA Attention, and Auxiliary Load-Balancing Loss.

---

## 3. Master Comparison Matrix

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

---

## 4. Step-by-Step "Trivial" Details Explained
1. **Why does Gemma 3's 5:1 SWA-to-Global ratio save $> 5\times$ KV-cache without breaking long-context reasoning?**
   In $L = 30$ layers, $25$ local layers only cache the last $W = 1024$ tokens (capped memory, independent of $T = 128\text{k}$!), while $5$ global layers cache the full $128\text{k}$ context. Because local layers stack $5$ deep between every global layer, local features propagate $5 \times 1024 = 5120$ tokens before hitting a global aggregator!
2. **Why does DeepSeek-V3 use *Fine-Grained* MoE ($256$ small experts, $k=8$) instead of Mixtral's *Coarse* MoE ($8$ large experts, $k=2$)?**
   Combinatorial specialization! Choosing $2$ out of $8$ gives only $\binom{8}{2} = 28$ expert combinations per token. Choosing $8$ out of $256$ gives $\binom{256}{8} \approx 4.4 \times 10^{14}$ combinations — allowing far finer specialization at the exact same active parameter count!
3. **Why does QK-Norm work so well with Post-LN in OLMo 2?**
   Without QK-Norm, Post-LN can amplify attention logit variance in deep layers, causing sudden loss spikes. Normalizing $\mathbf{Q}$ and $\mathbf{K}$ per head bounds the maximum dot-product magnitude before softmax, taming Post-LN completely!
