# Chapter 4: GPT Architecture, Norms, SwiGLU & Mixture of Experts (MoE) (Deep Dive)

| Field | Details |
|---|---|
| **Module** | [Build an LLM From Scratch — Module Index](../README.md) |
| **Book Chapters** | Ch 4 (*Build a Large Language Model (From Scratch)*) |
| **Prerequisites** | [Chapter 3: Attention & KV-Cache](../Ch03-Attention-KV-Cache-and-Causal-Masking/01-Chapter-Notes.md), [Deep Learning — Goodfellow et al.](../../AI-Deep-Learning-Goodfellow-Bengio-Courville/README.md) |
| **Companion Lab** | [ch04_gpt_arch.py](ch04_gpt_arch.py) |
| **Solved Numericals** | [02-Solved-Numericals.md](02-Solved-Numericals.md) |
| **Key Concepts** | Pre-Norm Residual Stream, LayerNorm vs. RMSNorm, SwiGLU, Sparse MoE Routing, Auxiliary & Aux-Free Load Balancing, Fine-Grained + Shared Experts |

---

## 1. Chapter Overview & Visual Architecture

A Transformer block alternates between token-mixing (Attention) and channel-mixing (FFN) along a residual stream stabilized by normalization. This chapter covers modern replacements for GPT-2's LayerNorm and GELU FFN—specifically **RMSNorm**, **SwiGLU**, and **Sparse Mixture of Experts (MoE)**—and prepares the complete model skeleton for pretraining in [Chapter 5](../Ch05-Pretraining-CrossEntropy-and-Decoding/01-Chapter-Notes.md).

```mermaid
flowchart LR
    X["Residual x_l (B, T, d)"] --> N1["RMSNorm"]
    N1 --> ATTN["Attention Block"]
    ATTN --> ADD1(("+"))
    X --> ADD1
    ADD1 --> N2["RMSNorm"]
    N2 --> ROUTER["Router W_g (Top-k)"]
    ROUTER --> E1["Expert E_1"]
    ROUTER --> EK["Expert E_k"]
    N2 --> ES["Shared Expert E_s"]
    E1 --> ADD2(("+"))
    EK --> ADD2
    ES --> ADD2
    ADD1 --> ADD2
    ADD2 --> OUT["Next Layer x_{l+1} (B, T, d)"]
```

---

## 2. Beginner Intuition ("Why This Exists")

In a dense Transformer, **every token** activates **100% of the FFN weights**, which account for $\sim 2/3$ of all parameters and FLOPs.
**Sparse Mixture of Experts (MoE)** replaces the single large FFN with $E$ smaller parallel expert FFNs ($E_1, \dots, E_E$) plus a lightweight **Router** that sends each token to only the top-$k$ experts (e.g. $k = 2$ out of $8$ in Mixtral, or $k = 8$ out of $256$ in DeepSeek-V3).
Result: massive knowledge capacity (**total parameters** $N_{\text{total}}$) at the inference speed of a much smaller model (**active parameters** $N_{\text{active}}$)!

---

## 3. Core Mathematics & Derivations

### 3.1 Pre-Norm Residual Stream & Norms (LayerNorm vs. RMSNorm)

- **Pre-Norm:** $\mathbf{x}_{l+1} = \mathbf{x}_l + \mathcal{F}_l(\text{Norm}(\mathbf{x}_l))$ preserves an identity gradient path $\mathbf{I}$ from loss to input, where $\mathbf{x}_l \in \mathbb{R}^{B \times T \times d}$.
- **RMSNorm:** Skips mean subtraction, saving one reduction pass over $d$:

$$
\text{RMSNorm}(\mathbf{x}) = \mathbf{\gamma} \odot \frac{\mathbf{x}}{\sqrt{\frac{1}{d}\sum_{i=1}^d x_i^2 + \epsilon}}, \qquad \mathbf{\gamma} \in \mathbb{R}^d.
$$

- **SwiGLU FFN:** Uses three weight matrices $\mathbf{W}_1, \mathbf{W}_3 \in \mathbb{R}^{d \times d_{\text{ff}}}$ and $\mathbf{W}_2 \in \mathbb{R}^{d_{\text{ff}} \times d}$, with $d_{\text{ff}} = \frac{8}{3}d$ to match $8 d^2$ dense FFN params:

$$
\text{SwiGLU}(\mathbf{x}) = \big(\text{SiLU}(\mathbf{x}\mathbf{W}_1) \odot (\mathbf{x}\mathbf{W}_3)\big)\mathbf{W}_2.
$$

### 3.2 Sparse Mixture of Experts (MoE) Routing

Given token hidden state $\mathbf{x} \in \mathbb{R}^d$ and router matrix $\mathbf{W}_g \in \mathbb{R}^{d \times E}$:
1. **Router Probabilities:** $\mathbf{p}(\mathbf{x}) = \text{softmax}(\mathbf{x}\mathbf{W}_g) \in \mathbb{R}^E$.
2. **Top-$k$ Selection:** Keep indices $\mathcal{T}_k = \text{TopK}(\mathbf{p}(\mathbf{x}), k)$ and renormalize (or use sigmoid weights):

$$
g_i(\mathbf{x}) = \frac{p_i(\mathbf{x})}{\sum_{j \in \mathcal{T}_k} p_j(\mathbf{x})} \quad \text{for } i \in \mathcal{T}_k.
$$

3. **MoE Output:**

$$
\mathbf{y}(\mathbf{x}) = \sum_{i \in \mathcal{T}_k} g_i(\mathbf{x}) \, E_i(\mathbf{x}).
$$

### 3.3 Preventing Routing Collapse: Load Balancing

Without regularization, a router quickly collapses onto 1–2 "rich-get-richer" experts while starving the rest!
1. **Auxiliary Load-Balancing Loss (Switch Transformer / Mixtral):**
   For a batch of $T$ tokens, let $f_i$ be the fraction of tokens routed to expert $i$, and $P_i = \frac{1}{T}\sum_{t=1}^T p_i(\mathbf{x}_t)$ be the average router probability for expert $i$:

$$
\mathcal{L}_{\text{aux}} = \alpha \cdot E \sum_{i=1}^E f_i \, P_i.
$$

   When uniform ($f_i = P_i = \frac{1}{E}$), $\mathcal{L}_{\text{aux}} = \alpha E \sum_{i=1}^E \frac{1}{E^2} = \alpha$ (its global minimum!).
2. **Auxiliary-Loss-Free Load Balancing (DeepSeek-V3):**
   Add a dynamic, non-differentiable bias $b_i$ *only* to the Top-$k$ selection score $s_i + b_i$ (not to the gating weight $g_i$!), decreasing $b_i$ when expert $i$ is overloaded and increasing $b_i$ when underloaded — achieving load balance with **zero** interference with the language-modeling gradient!

### 3.4 Fine-Grained + Shared Experts (DeepSeekMoE)

Instead of $E=8$ large experts with $k=2$, split into $E=64$ (or $256$) fine-grained experts (smaller $d_{\text{ff}}$ each) + $k_s$ **always-active Shared Experts** that capture common syntax/knowledge, while routed experts specialize cleanly without duplicating shared facts!

### 3.5 Training FLOPs & Parameter Accounting

- Dense GPT-2 block: $4d^2$ (Attention) $+ 8d^2$ (FFN) $= 12d^2$.
- MoE block with $E$ experts, top-$k$ active: $N_{\text{total}} \approx 4d^2 + 8E d^2$, $N_{\text{active}} \approx 4d^2 + 8k d^2$.
- Training FLOPs scale with **active** parameters: $C_{\text{train}} \approx 6 N_{\text{active}} D$.

### 3.6 Step-by-Step "Trivial" Details Explained

1. **Why is $\mathcal{L}_{\text{aux}} = \alpha E \sum_{i=1}^E f_i P_i$ minimized when $f_i = P_i = 1/E$?**
   $f_i$ is non-differentiable (hard Top-$k$ count), while $P_i$ is differentiable! Under $\sum_i f_i = k$ (for Top-$k$, or $1$ for Top-1) and $\sum_i P_i = 1$, Cauchy-Schwarz / symmetry shows $\sum_i f_i P_i$ is minimized when both distributions are uniform ($1/E$)!
2. **Why does Mixtral 8x7B have ~46.7B total params instead of $8 \times 7\text{B} = 56\text{B}$?**
   Because **only the FFN layers** are replicated $8\times$! The token embeddings, LayerNorms, and **Attention layers are shared** across all tokens!
3. **Why does MoE need higher GPU memory (VRAM) and All-to-All communication?**
   Even though only $N_{\text{active}}$ weights run per token, **all $N_{\text{total}}$ expert weights** must sit in GPU VRAM! Across multiple GPUs (Expert Parallelism), tokens must be shuffled to the GPU holding their chosen expert and returned via `All-to-All` collectives.

---

## 4. Algorithms, Failure Modes & Edge Cases

### Failure Modes & Edge Cases

- **Routing Collapse ("Rich-Get-Richer"):** If one expert receives slightly more tokens early in training, it trains faster and attracts even more tokens, leaving other experts dead. Mitigate with $\mathcal{L}_{\text{aux}}$ ($\alpha \approx 0.01$) or DeepSeek-V3's dynamic bias $b_i$.
- **Token Dropping Under Capacity Factor:** In fixed-buffer MoE implementations (capacity $C_e = \text{cf} \cdot \frac{kT}{E}$), overloaded experts drop excess tokens, passing them unchanged through the residual connection and hurting accuracy.
- **High-Aux-Loss Interference:** Setting $\alpha$ too large forces uniform routing even when specialization is needed, degrading perplexity.
- **RMSNorm Precision Sensitivity:** Squaring large activations in `fp16` inside $\sum x_i^2$ can overflow ($>65504$); always cast activations to `float32` inside RMSNorm/LayerNorm reductions before casting back.

---

## 5. Lab & Companion Walkthrough

- **Companion Python Lab ([ch04_gpt_arch.py](ch04_gpt_arch.py)):** Verifies the exact $124{,}439{,}808$ parameter count of weight-tied GPT-2 Small ($124\text{M}$), implements `RMSNorm`, and computes Top-2 MoE routing weights alongside $\mathcal{L}_{\text{aux}}$ for a sample batch.
- **Solved Numericals ([02-Solved-Numericals.md](02-Solved-Numericals.md)):** Breaks down GPT-2 Small's layer-by-layer parameter count and walks through a complete $E=4, k=2$ MoE routing and auxiliary-loss calculation.

---

## 6. Summary, Key Takeaways & Navigation

- **Pre-RMSNorm + SwiGLU is the modern dense baseline:** Skipping mean subtraction and adding multiplicative gating improves both speed and gradient flow over GPT-2's LayerNorm + GELU.
- **MoE decouples capacity from FLOPs:** Only top-$k$ FFN experts run per token ($C_{\text{train}} \approx 6 N_{\text{active}} D$), though all $N_{\text{total}}$ parameters must fit in VRAM.
- **Load balancing is mandatory:** Without an auxiliary loss or dynamic bias $b_i$, MoE routers collapse onto a tiny subset of experts.

← [Previous: Ch 3 — Attention, KV-Cache & MLA](../Ch03-Attention-KV-Cache-and-Causal-Masking/01-Chapter-Notes.md) | [Module Index](../README.md) | [Next: Ch 5 — Pretraining, Scaling Laws & Decoding](../Ch05-Pretraining-CrossEntropy-and-Decoding/01-Chapter-Notes.md) →
