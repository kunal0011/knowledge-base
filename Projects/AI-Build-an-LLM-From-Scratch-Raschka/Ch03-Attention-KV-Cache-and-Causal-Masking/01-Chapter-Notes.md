# Chapter 3: All Attention Variants, KV-Cache, FlashAttention & MLA (Deep Dive)

| Field | Details |
|---|---|
| **Module** | [Build an LLM From Scratch — Module Index](../README.md) |
| **Book Chapters** | Ch 3 (*Build a Large Language Model (From Scratch)*) |
| **Prerequisites** | [Chapters 1–2: Tokenization & PEs](../Ch01-02-Tokenization-BPE-and-Embeddings/01-Chapter-Notes.md), [Linear Algebra — Gilbert Strang](../../AI-Linear-Algebra-Gilbert-Strang/README.md) |
| **Companion Lab** | [ch03_attention_kv.py](ch03_attention_kv.py) |
| **Solved Numericals** | [02-Solved-Numericals.md](02-Solved-Numericals.md) |
| **Key Concepts** | Causal/Cross-Attention, MHA/MQA/GQA/MLA, Matrix Absorption, Sliding Window & Sinks, FlashAttention, PagedAttention, Linear Attention |

---

## 1. Chapter Overview & Visual Architecture

Attention is the sequence-mixing engine of a Transformer, allowing every token to dynamically gather context from relevant prior tokens. This chapter unifies attention along three axes—masking structure, KV-cache compression (MHA to MQA/GQA/MLA), and hardware-aware execution (FlashAttention, PagedAttention, Linear Attention)—leading directly into the full Transformer block in [Chapter 4](../Ch04-GPT-Architecture-LayerNorm-and-GELU/01-Chapter-Notes.md).

```mermaid
flowchart LR
    X["Hidden States X (B, T, d)"] --> QKV["Project Q, K, V"]
    QKV --> ARCH{"KV Sharing Strategy"}
    ARCH -->|"H_kv = H_q"| MHA["MHA (Full Cache)"]
    ARCH -->|"1 < H_kv < H_q"| GQA["GQA (Grouped Cache)"]
    ARCH -->|"c_KV in R^{d_c}"| MLA["MLA (Latent + Matrix Absorption)"]
    MHA --> KERNEL["FlashAttention / PagedAttention"]
    GQA --> KERNEL
    MLA --> KERNEL
    KERNEL --> OUT["Output Projection W_O (B, T, d)"]
```

---

## 2. Beginner Intuition ("Why This Exists")

Attention is the **routing mechanism** of a Transformer. Over the past 7 years, attention has evolved along three axes:
1. **Who can talk to whom (Masking):** Bidirectional (BERT), Causal (GPT), Cross-Attention (Encoder-Decoder / Multimodal), Sliding Window (Mistral).
2. **How much KV memory we store (Head Sharing & Compression):** MHA $\to$ MQA $\to$ GQA $\to$ **MLA (Multi-Head Latent Attention)**.
3. **How fast we compute it on hardware:** Standard $O(T^2)$ HBM attention $\to$ **FlashAttention** ($O(T)$ HBM via online softmax) $\to$ **Linear Attention** ($O(T)$ FLOPs).

---

## 3. Core Mathematics & Derivations

### 3.1 Structural Variants: Self, Causal & Cross-Attention

Given $\mathbf{Q} \in \mathbb{R}^{B \times H_q \times T_q \times d_h}$, $\mathbf{K}, \mathbf{V} \in \mathbb{R}^{B \times H_{kv} \times T_k \times d_h}$:

$$
\text{Attn}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) = \text{softmax}\!\left(\frac{\mathbf{Q}\mathbf{K}^\top}{\sqrt{d_h}} + \mathbf{M}\right)\mathbf{V} \in \mathbb{R}^{B \times H_q \times T_q \times d_h}.
$$

| Variant | $\mathbf{Q}$ source | $\mathbf{K}, \mathbf{V}$ source | Mask $\mathbf{M}$ | Used In |
|---|---|---|---|---|
| **Bidirectional Self-Attention** | $\mathbf{X}$ | $\mathbf{X}$ | None (or padding only) | BERT, ViT, Diffusion DiT |
| **Causal Self-Attention** | $\mathbf{X}$ | $\mathbf{X}$ | Upper-triangular $-\infty$ | GPT, Llama, Claude, Qwen |
| **Cross-Attention** | Decoder $\mathbf{X}_{\text{dec}}$ | Encoder $\mathbf{H}_{\text{enc}}$ | None (decoder sees all encoder tokens) | T5, Whisper, Stable Diffusion, Flamingo |

### 3.2 Memory-Efficiency Variants: MHA vs. MQA vs. GQA vs. MLA

Let $H_q$ be query heads, $d_h$ head dim, and $L$ layers.
1. **Multi-Head Attention (MHA — GPT-2/3):** $H_{kv} = H_q$. Every query head has its own $\mathbf{K}, \mathbf{V}$.
   - KV-cache per token per layer: $2 H_q d_h$ elements.
2. **Multi-Query Attention (MQA — Shazeer 2019, PaLM, Falcon):** $H_{kv} = 1$. **All** $H_q$ query heads share a **single** $\mathbf{K}$ and $\mathbf{V}$ head!
   - KV-cache shrinks by $H_q\times$, but can slightly hurt quality/training stability.
3. **Grouped-Query Attention (GQA — Ainslie et al., Llama-3, Qwen, Mistral):** $1 < H_{kv} < H_q$. Divide $H_q$ query heads into $H_{kv}$ groups (e.g. $32$ Q-heads, $8$ KV-heads $\implies 4$ Q-heads share 1 KV-head).
   - Best quality-speed sweet spot for standard Transformers ($4\times$–$8\times$ smaller KV-cache than MHA).
4. **Multi-Head Latent Attention (MLA — DeepSeek-V2 / V3):**
   Instead of caching full $\mathbf{K}, \mathbf{V} \in \mathbb{R}^{H_q d_h}$, project $\mathbf{h}_t \in \mathbb{R}^d$ down via $\mathbf{W}^{DKV} \in \mathbb{R}^{d \times d_c}$ to a **single tiny compressed latent vector** $\mathbf{c}_t^{KV} = \mathbf{h}_t \mathbf{W}^{DKV} \in \mathbb{R}^{d_c}$ (e.g. $d_c = 512 \ll H_q d_h = 16{,}384$)!

$$
\mathbf{K}^C = \mathbf{c}_t^{KV}\mathbf{W}^{UK}, \qquad \mathbf{V}^C = \mathbf{c}_t^{KV}\mathbf{W}^{UV}.
$$

   **Key trick (Matrix Absorption):** Because $\mathbf{q}_t (\mathbf{c}_j^{KV} \mathbf{W}^{UK})^\top = (\mathbf{q}_t (\mathbf{W}^{UK})^\top) (\mathbf{c}_j^{KV})^\top$, at inference time we **absorb** $\mathbf{W}^{UK} \in \mathbb{R}^{d_c \times H_q d_h}$ into $\mathbf{W}^Q$ (and $\mathbf{W}^{UV}$ into $\mathbf{W}^O$), so we **only cache $\mathbf{c}_t^{KV}$** (plus a tiny decoupled RoPE key $\mathbf{k}_t^R \in \mathbb{R}^{d_r}$)!

### 3.3 Long-Context & Hardware Variants

#### Sliding Window Attention (SWA — Longformer, Mistral) & Attention Sinks

Each token attends only to the previous $W$ tokens ($i - W < j \le i$).
- **Receptive Field:** Across $L$ layers, information still travels $L \times W$ tokens!
- **Attention Sinks (StreamingLLM):** Keeping the first $4$ initial tokens (`[BOS]` + early tokens) permanently in the KV-cache alongside the sliding window prevents perplexity collapse during infinite streaming, because softmax forces heads to dump unused attention mass onto early "sink" tokens!

#### FlashAttention (Online Softmax) & PagedAttention

- **FlashAttention:** Never writes the $T \times T$ score matrix to HBM; computes exact attention tile-by-tile in SRAM using online softmax ($m_{\text{new}}, \ell_{\text{new}}$), cutting HBM IO from $O(T^2)$ to $O(T^2 d_h / M_{\text{SRAM}})$.
- **PagedAttention (vLLM):** Stores KV-cache in non-contiguous fixed-size **virtual memory pages** (blocks of $16$ tokens), eliminating internal memory fragmentation and enabling copy-on-write prefix sharing across requests.

#### Linear Attention ($O(T)$ Complexity)

Standard softmax attention computes $\text{softmax}(\mathbf{Q}\mathbf{K}^\top)\mathbf{V}$ in $O(T^2 d)$ because $\exp(\mathbf{q}_i^\top \mathbf{k}_j)$ cannot be factored. Replacing $\exp(\mathbf{q}^\top \mathbf{k})$ with a kernel $\phi(\mathbf{q})^\top \phi(\mathbf{k})$ lets us **re-associate** the matrix product:

$$
\big(\phi(\mathbf{Q}) \phi(\mathbf{K})^\top\big)\mathbf{V} = \phi(\mathbf{Q}) \Big(\underbrace{\phi(\mathbf{K})^\top \mathbf{V}}_{d \times d \text{ state!}}\Big).
$$

Compute drops from $O(T^2 d)$ to $O(T d^2)$ (linear in $T$), and causal inference becomes an $O(1)$-memory RNN state update $\mathbf{S}_t = \mathbf{S}_{t-1} + \phi(\mathbf{k}_t)\mathbf{v}_t^\top$!

### 3.4 Step-by-Step "Trivial" Details Explained

1. **Why can't MLA absorb $\mathbf{W}^{UK}$ directly if RoPE is applied to $\mathbf{K}^C$?**
   Because RoPE inserts a position-dependent rotation matrix $\mathbf{R}_j$ between $\mathbf{q}_t$ and $\mathbf{k}_j$: $\mathbf{q}_t^\top \mathbf{R}_t^\top \mathbf{R}_j (\mathbf{W}^{UK} \mathbf{c}_j^{KV})$. You cannot pre-multiply $\mathbf{W}^{UK}$ into $\mathbf{W}^Q$ across $\mathbf{R}_{j-t}$! DeepSeek-V2 solves this with **Decoupled RoPE**: keep the main compressed $\mathbf{c}_j^{KV}$ RoPE-free (absorbable!) and concatenate a tiny separate $64$-dim RoPE key $\mathbf{k}_j^R$.
2. **Why does Linear Attention become an RNN at inference?**
   At step $t$, numerator is $\phi(\mathbf{q}_t)^\top \mathbf{S}_t$ where $\mathbf{S}_t = \sum_{j=1}^t \phi(\mathbf{k}_j)\mathbf{v}_j^\top = \mathbf{S}_{t-1} + \phi(\mathbf{k}_t)\mathbf{v}_t^\top$. The KV-cache shrinks from $O(T)$ to a fixed-size $d \times d$ matrix $\mathbf{S}_t$!
3. **Why does Softmax Attention still beat Linear Attention on exact recall ("copying")?**
   A fixed-size $d \times d$ state $\mathbf{S}_t$ can only store at most $d$ orthogonal key-value associations without interference, whereas full softmax KV-cache keeps an explicit lossless slot per past token.

---

## 4. Algorithms, Failure Modes & Edge Cases

### Online Softmax (FlashAttention Core Loop)

For a query block $\mathbf{Q}_i$ iterating over key/value tiles $(\mathbf{K}_j, \mathbf{V}_j)$ in SRAM:
1. Compute tile scores $\mathbf{S}_{ij} = \mathbf{Q}_i \mathbf{K}_j^\top / \sqrt{d_h}$ and row max $m_{ij} = \text{rowmax}(\mathbf{S}_{ij})$.
2. Update running max $m_{\text{new}} = \max(m_{\text{old}}, m_{ij})$ and rescale running normalizer $\ell_{\text{new}} = e^{m_{\text{old}} - m_{\text{new}}}\ell_{\text{old}} + \sum e^{\mathbf{S}_{ij} - m_{\text{new}}}$.
3. Rescale accumulator $\mathbf{O}_i \leftarrow \text{diag}(e^{m_{\text{old}} - m_{\text{new}}})\mathbf{O}_i + e^{\mathbf{S}_{ij} - m_{\text{new}}}\mathbf{V}_j$, then divide $\mathbf{O}_i$ by $\ell_{\text{final}}$ once at the end.

### Failure Modes & Edge Cases

- **All-Masked Rows Produce `NaN` in Softmax:** If a padding mask or causal mask sets an entire row to $-\infty$, $\text{softmax}(-\infty) = \frac{0}{0} = \text{NaN}$. Always ensure at least the diagonal or `[BOS]` token is unmasked.
- **Softmax Overflow Without Max-Subtraction:** Computing $\exp(x_i)$ directly in `fp16` overflows for $x_i > 11.09$. Online softmax and standard softmax must subtract the row maximum first.
- **Attention Sink Collapse in Streaming:** Evicting token $0$ (`[BOS]`) in a naive sliding-window cache removes the sink where heads dump unused probability mass, causing immediate perplexity spikes.
- **KV-Cache Bandwidth Bottleneck at Decode:** Autoregressive decoding ($T_q = 1$) is memory-bandwidth bound, not compute bound; MHA exhausts HBM bandwidth $4\times$–$14\times$ sooner than GQA or MLA.

---

## 5. Lab & Companion Walkthrough

- **Companion Python Lab ([ch03_attention_kv.py](ch03_attention_kv.py)):** Computes exact KV-cache sizes (in MiB) across MHA, GQA-8, MQA, and MLA; verifies numerical equivalence between standard MLA up-projection and absorbed-matrix inference; and tests causal Linear Attention equivalence between quadratic and $O(T)$ RNN state updates.
- **Solved Numericals ([02-Solved-Numericals.md](02-Solved-Numericals.md)):** Walks through KV-cache byte math for $L=32, H_q=32, d_h=128, T=4096$ and explicit matrix-absorption shape checks.

---

## 6. Summary, Key Takeaways & Navigation

- **GQA and MLA solve the KV-cache wall:** GQA shares KV heads across query groups ($4\times$–$8\times$ savings), while MLA projects KV into a low-rank latent $\mathbf{c}_t^{KV}$ and absorbs $\mathbf{W}^{UK}$ into $\mathbf{W}^Q$ ($>14\times$ savings).
- **FlashAttention is exact, not approximate:** Online softmax computes identical outputs to standard attention while avoiding $O(T^2)$ HBM materialization.
- **Softmax vs. Linear trade-off:** Softmax retains lossless per-token recall in $O(T)$ memory; linear attention compresses history into a $d \times d$ state at $O(1)$ memory per step.

← [Previous: Ch 1–2 — Tokenization & PEs](../Ch01-02-Tokenization-BPE-and-Embeddings/01-Chapter-Notes.md) | [Module Index](../README.md) | [Next: Ch 4 — GPT Architecture, SwiGLU & MoE](../Ch04-GPT-Architecture-LayerNorm-and-GELU/01-Chapter-Notes.md) →
