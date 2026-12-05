# Chapter 3: All Attention Variants, KV-Cache, FlashAttention & MLA (Deep Dive)

## 1. Beginner Intuition
Attention is the **routing mechanism** of a Transformer. Over the past 7 years, attention has evolved along three axes:
1. **Who can talk to whom (Masking):** Bidirectional (BERT), Causal (GPT), Cross-Attention (Encoder-Decoder / Multimodal), Sliding Window (Mistral).
2. **How much KV memory we store (Head Sharing & Compression):** MHA $\to$ MQA $\to$ GQA $\to$ **MLA (Multi-Head Latent Attention)**.
3. **How fast we compute it on hardware:** Standard $O(T^2)$ HBM attention $\to$ **FlashAttention** ($O(T)$ HBM via online softmax) $\to$ **Linear Attention** ($O(T)$ FLOPs).

---

## 2. Structural Variants: Self, Causal & Cross-Attention
| Variant | $\mathbf{Q}$ source | $\mathbf{K}, \mathbf{V}$ source | Mask | Used In |
|---|---|---|---|---|
| **Bidirectional Self-Attention** | $\mathbf{X}$ | $\mathbf{X}$ | None (or padding only) | BERT, ViT, Diffusion DiT |
| **Causal Self-Attention** | $\mathbf{X}$ | $\mathbf{X}$ | Upper-triangular $-\infty$ | GPT, Llama, Claude, Qwen |
| **Cross-Attention** | Decoder $\mathbf{X}_{\text{dec}}$ | Encoder $\mathbf{H}_{\text{enc}}$ | None (decoder sees all encoder tokens) | T5, Whisper, Stable Diffusion, Flamingo |

---

## 3. Memory-Efficiency Variants: MHA vs. MQA vs. GQA vs. MLA

Let $H_q$ be query heads, $d_h$ head dim, and $L$ layers.
1. **Multi-Head Attention (MHA — GPT-2/3):** $H_{kv} = H_q$. Every query head has its own $\mathbf{K}, \mathbf{V}$.
   - KV-cache per token per layer: $2 H_q d_h$ elements.
2. **Multi-Query Attention (MQA — Shazeer 2019, PaLM, Falcon):** $H_{kv} = 1$. **All** $H_q$ query heads share a **single** $\mathbf{K}$ and $\mathbf{V}$ head!
   - KV-cache shrinks by $H_q\times$, but can slightly hurt quality/training stability.
3. **Grouped-Query Attention (GQA — Ainslie et al., Llama-3, Qwen, Mistral):** $1 < H_{kv} < H_q$. Divide $H_q$ query heads into $H_{kv}$ groups (e.g. $32$ Q-heads, $8$ KV-heads $\implies 4$ Q-heads share 1 KV-head).
   - Best quality-speed sweet spot for standard Transformers ($4\times$–$8\times$ smaller KV-cache than MHA).
4. **Multi-Head Latent Attention (MLA — DeepSeek-V2 / V3):**
   Instead of caching full $\mathbf{K}, \mathbf{V} \in \mathbb{R}^{H_q d_h}$, project $\mathbf{h}_t$ down to a **single tiny compressed latent vector** $\mathbf{c}_t^{KV} = \mathbf{W}^{DKV}\mathbf{h}_t \in \mathbb{R}^{d_c}$ (e.g. $d_c = 512 \ll H_q d_h = 16{,}384$)!
   $$\mathbf{K}^C = \mathbf{c}_t^{KV}\mathbf{W}^{UK}, \qquad \mathbf{V}^C = \mathbf{c}_t^{KV}\mathbf{W}^{UV}.$$
   **Key trick (Matrix Absorption):** Because $\mathbf{q}_t (\mathbf{c}_j^{KV} \mathbf{W}^{UK})^\top = (\mathbf{q}_t (\mathbf{W}^{UK})^\top) (\mathbf{c}_j^{KV})^\top$, at inference time we **absorb** $\mathbf{W}^{UK}$ into $\mathbf{W}^Q$ (and $\mathbf{W}^{UV}$ into $\mathbf{W}^O$), so we **only cache $\mathbf{c}_t^{KV}$** (plus a tiny decoupled RoPE key $\mathbf{k}_t^R \in \mathbb{R}^{d_r}$)!

---

## 4. Long-Context & Hardware Variants

### 4.1 Sliding Window Attention (SWA — Longformer, Mistral) & Attention Sinks
Each token attends only to the previous $W$ tokens ($i - W < j \le i$).
- **Receptive Field:** Across $L$ layers, information still travels $L \times W$ tokens!
- **Attention Sinks (StreamingLLM):** Keeping the first $4$ initial tokens (`[BOS]` + early tokens) permanently in the KV-cache alongside the sliding window prevents perplexity collapse during infinite streaming, because softmax forces heads to dump unused attention mass onto early "sink" tokens!

### 4.2 FlashAttention (Online Softmax) & PagedAttention
- **FlashAttention:** Never writes the $T \times T$ score matrix to HBM; computes exact attention tile-by-tile in SRAM using online softmax ($m_{\text{new}}, \ell_{\text{new}}$), cutting HBM IO from $O(T^2)$ to $O(T^2 d_h / M_{\text{SRAM}})$.
- **PagedAttention (vLLM):** Stores KV-cache in non-contiguous fixed-size **virtual memory pages** (blocks of $16$ tokens), eliminating internal memory fragmentation and enabling copy-on-write prefix sharing across requests.

### 4.3 Linear Attention ($O(T)$ Complexity)
Standard softmax attention computes $\text{softmax}(\mathbf{Q}\mathbf{K}^\top)\mathbf{V}$ in $O(T^2 d)$ because $\exp(\mathbf{q}_i^\top \mathbf{k}_j)$ cannot be factored. Replacing $\exp(\mathbf{q}^\top \mathbf{k})$ with a kernel $\phi(\mathbf{q})^\top \phi(\mathbf{k})$ lets us **re-associate** the matrix product:
$$\big(\phi(\mathbf{Q}) \phi(\mathbf{K})^\top\big)\mathbf{V} = \phi(\mathbf{Q}) \Big(\underbrace{\phi(\mathbf{K})^\top \mathbf{V}}_{d \times d \text{ state!}}\Big).$$
Compute drops from $O(T^2 d)$ to $O(T d^2)$ (linear in $T$), and causal inference becomes an $O(1)$-memory RNN state update $\mathbf{S}_t = \mathbf{S}_{t-1} + \phi(\mathbf{k}_t)\mathbf{v}_t^\top$!

---

## 5. Step-by-Step "Trivial" Details Explained
1. **Why can't MLA absorb $\mathbf{W}^{UK}$ directly if RoPE is applied to $\mathbf{K}^C$?**
   Because RoPE inserts a position-dependent rotation matrix $\mathbf{R}_j$ between $\mathbf{q}_t$ and $\mathbf{k}_j$: $\mathbf{q}_t^\top \mathbf{R}_t^\top \mathbf{R}_j (\mathbf{W}^{UK} \mathbf{c}_j^{KV})$. You cannot pre-multiply $\mathbf{W}^{UK}$ into $\mathbf{W}^Q$ across $\mathbf{R}_{j-t}$! DeepSeek-V2 solves this with **Decoupled RoPE**: keep the main compressed $\mathbf{c}_j^{KV}$ RoPE-free (absorbable!) and concatenate a tiny separate $64$-dim RoPE key $\mathbf{k}_j^R$.
2. **Why does Linear Attention become an RNN at inference?**
   At step $t$, numerator is $\phi(\mathbf{q}_t)^\top \mathbf{S}_t$ where $\mathbf{S}_t = \sum_{j=1}^t \phi(\mathbf{k}_j)\mathbf{v}_j^\top = \mathbf{S}_{t-1} + \phi(\mathbf{k}_t)\mathbf{v}_t^\top$. The KV-cache shrinks from $O(T)$ to a fixed-size $d \times d$ matrix $\mathbf{S}_t$!
3. **Why does Softmax Attention still beat Linear Attention on exact recall ("copying")?**
   A fixed-size $d \times d$ state $\mathbf{S}_t$ can only store at most $d$ orthogonal key-value associations without interference, whereas full softmax KV-cache keeps an explicit lossless slot per past token.
