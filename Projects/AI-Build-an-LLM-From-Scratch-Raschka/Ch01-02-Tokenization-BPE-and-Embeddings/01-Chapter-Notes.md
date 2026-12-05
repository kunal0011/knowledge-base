# Chapters 1–2: Tokenization, Embeddings & All Positional Encoding Variants (Deep Dive)

| Field | Details |
|---|---|
| **Module** | [Build an LLM From Scratch — Module Index](../README.md) |
| **Book Chapters** | Ch 1–2 (*Build a Large Language Model (From Scratch)*) |
| **Prerequisites** | [Linear Algebra — Gilbert Strang](../../AI-Linear-Algebra-Gilbert-Strang/README.md), [Information Theory — Cover & Thomas](../../AI-Information-Theory-Cover-and-Thomas/README.md) |
| **Companion Lab** | [ch01_02_bpe_embed.py](ch01_02_bpe_embed.py) |
| **Solved Numericals** | [02-Solved-Numericals.md](02-Solved-Numericals.md) |
| **Key Concepts** | Byte-Level BPE, Weight-Tied Embeddings, Learned & Sinusoidal PE, Relative Bias, ALiBi, RoPE, NTK-Aware & YaRN Scaling |

---

## 1. Chapter Overview & Visual Architecture

Before a Transformer can reason over language, raw UTF-8 text must be segmented into discrete integer IDs, mapped into continuous vectors, and annotated with sequence order. This chapter establishes the complete input pipeline from byte-level Byte Pair Encoding (BPE) to modern Rotary Position Embeddings (RoPE) and long-context frequency scaling, feeding directly into the attention mechanisms of [Chapter 3](../Ch03-Attention-KV-Cache-and-Causal-Masking/01-Chapter-Notes.md).

```mermaid
flowchart LR
    T["Raw Text (UTF-8)"] --> BPE["BPE Tokenizer (Token IDs)"]
    BPE --> EMB["Token Embedding E_tok (B, T, d)"]
    EMB --> PE_CHOICE{"Position Injection"}
    PE_CHOICE -->|"Add to x"| ADD_PE["Learned / Sinusoidal PE"]
    PE_CHOICE -->|"Bias Logits"| BIAS_PE["Relative Bias / ALiBi"]
    PE_CHOICE -->|"Rotate Q, K"| ROPE["RoPE (+ NTK / YaRN)"]
    ADD_PE --> ATTN["Transformer Attention Blocks"]
    BIAS_PE --> ATTN
    ROPE --> ATTN
```

---

## 2. Beginner Intuition ("Why This Exists")

Transformers are **permutation-equivariant sets** at heart: without positional information, `"Dog bites man"` and `"Man bites dog"` produce the exact same attention outputs!
Modern LLMs solve **what a token is** (Embeddings) and **where it sits** (Positional Encodings) using a rich family of designs that trade off parameter count, memory, and **length extrapolation** (training at $4\text{k}$ tokens and running at $128\text{k}$).

---

## 3. Core Mathematics & Derivations

### 3.1 All Embedding Types

Given token IDs $\mathbf{t} \in \{0, \dots, |V|-1\}^{B \times T}$, an embedding lookup selects rows of $\mathbf{E}_{\text{tok}} \in \mathbb{R}^{|V| \times d}$ to produce hidden states $\mathbf{X} \in \mathbb{R}^{B \times T \times d}$.

| Embedding Type | Formula / Mechanism | Parameters | Used In | Key Trade-off |
|---|---|---|---|---|
| **Token Embedding** | $\mathbf{e}_t = \mathbf{E}_{\text{tok}}[t] \in \mathbb{R}^d$ | $|V| \times d$ | All LLMs | Equivalent to one-hot $\times \mathbf{W}$; dominates param count in small LLMs |
| **Weight-Tied Output Head** | $\mathbf{z} = \mathbf{h}^{(L)}\mathbf{E}_{\text{tok}}^\top \in \mathbb{R}^{B \times T \times |V|}$ | $0$ extra | GPT-2, Gemma, Qwen-small | Saves $|V|d$ params; untied heads slightly better at $>7\text{B}$ scale |
| **Segment / Modality Emb.** | $\mathbf{x} += \mathbf{E}_{\text{seg}}[s]$ | $S \times d$ | BERT, Multimodal | Distinguishes `[USER]`/`[IMAGE]`/`[TEXT]` spans |
| **Factorized / Tied-Rank Emb.** | $\mathbf{E} = \mathbf{U}\mathbf{V}^\top$ ($r \ll d$, $\mathbf{U} \in \mathbb{R}^{|V| \times r}, \mathbf{V} \in \mathbb{R}^{d \times r}$) | $(|V|+d)r$ | ALBERT | Shrinks huge vocab tables when $d$ is large |

### 3.2 All Positional Encoding (PE) Variants

#### Absolute Learned PE (GPT-2, BERT)

Add a learned vector $\mathbf{p}_m = \mathbf{E}_{\text{pos}}[m] \in \mathbb{R}^d$ (from $\mathbf{E}_{\text{pos}} \in \mathbb{R}^{C_{\max} \times d}$) to the token embedding $\mathbf{x}_m = \mathbf{e}_{t_m} + \mathbf{p}_m$.
- **Limitation:** Hard cutoff at $C_{\max}$ (e.g., $1024$); position $1025$ has never been trained!

#### Sinusoidal Absolute PE (Vaswani et al., 2017)

Fixed multi-frequency waves with $\omega_j = 10000^{-2j/d}$:

$$
\text{PE}(m, 2j) = \sin(m \omega_j), \qquad \text{PE}(m, 2j+1) = \cos(m \omega_j).
$$

- **Why?** A linear rotation matrix $T_k$ maps $\text{PE}(m) \to \text{PE}(m+k)$, so relative offsets are linearly representable, though dot products $\text{PE}(m)^\top \text{PE}(n)$ mix with semantic terms $\mathbf{e}_m^\top \mathbf{p}_n$.

#### Relative Position Bias (T5 / Shaw)

Add a learned scalar bias $b_{m-n}$ (bucketed by logarithmic distance) directly to attention logits $\mathbf{S} \in \mathbb{R}^{B \times H \times T \times T}$:

$$
S_{mn} = \frac{\mathbf{q}_m^\top \mathbf{k}_n}{\sqrt{d_h}} + b_{\text{bucket}(m - n)}.
$$

- **Pros:** Strong length generalization; **Cons:** Breaks FlashAttention assumptions slightly and adds $O(T^2)$ bias lookups.

#### ALiBi (Attention with Linear Biases — Press et al., MPT / BLOOM)

No positional embeddings at the input at all! Subtract a **fixed, non-learned linear penalty** proportional to distance $|m - n|$ with head-specific slope $m_h = 2^{-8h/H}$:

$$
S_{mn}^{(h)} = \frac{\mathbf{q}_m^{(h)\top} \mathbf{k}_n^{(h)}}{\sqrt{d_h}} - m_h \cdot (m - n) \qquad (m \ge n).
$$

- **Pros:** Zero parameters, extrapolates cleanly beyond training length; **Cons:** Slightly weaker on very long-range exact retrieval ("needle in a haystack") than RoPE.

#### RoPE (Rotary Position Embedding — Llama, Qwen, Mistral, DeepSeek)

Instead of adding position to $\mathbf{x}$, **rotate** $\mathbf{Q}, \mathbf{K} \in \mathbb{R}^{B \times H \times T \times d_h}$ (never $\mathbf{V}$!) in $d_h / 2$ 2D subspaces using $\theta_j = \text{base}^{-2j/d_h}$:

$$
(\mathbf{R}_{\Theta, m} \mathbf{q})^\top (\mathbf{R}_{\Theta, n} \mathbf{k}) = \mathbf{q}^\top \mathbf{R}_{\Theta, n - m} \mathbf{k}.
$$

- **Long-Context RoPE Scaling ($L_{\text{train}} \to L_{\text{target}}$, scale $s = L_{\text{target}} / L_{\text{train}}$):**
  1. **Linear Position Interpolation (PI):** Replace $m \to m / s$. Keeps angles inside trained range, but crowds high-frequency (short-range) rotations together!
  2. **NTK-Aware Scaling:** Increase $\text{base} \to \text{base} \cdot s^{d_h/(d_h - 2)}$. Stretches low-frequency (long-range) dimensions more than high-frequency ones, preserving local token resolution!
  3. **YaRN (Yet another RoPE extensioN):** Splits dimensions into high-freq (no interpolation), mid-freq (ramp), and low-freq (linear interpolation) + scales attention temperature $\sqrt{1/t}$ to restore entropy!

### 3.3 Step-by-Step "Trivial" Details Explained

1. **Why does RoPE rotate $\mathbf{Q}$ and $\mathbf{K}$ in every layer, but NOT $\mathbf{V}$?**
   Because relative position $m - n$ only needs to modulate **how much** token $m$ attends to token $n$ (computed via $\mathbf{q}_m^\top \mathbf{k}_n$). Rotating $\mathbf{V}$ would corrupt the actual semantic content vectors flowing through the residual stream!
2. **Why does ALiBi use geometric slopes $2^{-8/H}, 2^{-16/H}, \dots, 2^{-8}$ across heads?**
   Steep slopes (e.g. $0.5$) force some heads to focus strictly on the last $2$–$5$ tokens (local syntax), while tiny slopes (e.g. $2^{-8} \approx 0.0039$) let other heads attend across thousands of tokens (global context)!
3. **Why does NTK-aware RoPE scaling beat simple Linear Position Interpolation without fine-tuning?**
   Linear PI divides *every* frequency by $s$, blurring the fine phase difference between adjacent tokens ($m$ vs. $m+1$) at high frequencies. NTK scaling increases `base`, which scales low frequencies (long distances) strongly while barely changing high frequencies ($\theta_0 = 1$ stays $1$!).

---

## 4. Algorithms, Failure Modes & Edge Cases

### Byte-Level BPE Training Loop (High-Level)

1. Initialize vocabulary with all $256$ raw UTF-8 byte values (guaranteeing zero `<UNK>` tokens).
2. Pre-tokenize text into chunks (regex splitting whitespace/punctuation/numbers) so merges never cross word boundaries unintentionally.
3. Count adjacent symbol pairs across the corpus, merge the highest-frequency pair $(a, b) \to ab$, and repeat until $|V|$ reaches target size (e.g., $50{,}257$ in GPT-2, $128{,}256$ in Llama 3).

### Failure Modes & Edge Cases

- **Unseen Context Length Overflow (Learned PE):** Feeding $T > C_{\max}$ into learned positional embeddings triggers an index-out-of-bounds crash or untrained extrapolation garbage.
- **High-Frequency Phase Collapse (Naive Linear PI):** Scaling RoPE positions linearly by $1/s$ without fine-tuning collapses local word-order resolution, degrading perplexity immediately on short-range syntax.
- **Tokenizer Fertility & Multilingual Tax:** Small English-centric BPE vocabularies ($32\text{k}$) split non-Latin scripts into individual UTF-8 bytes, inflating sequence length $3\times$–$5\times$ and shrinking effective context windows.
- **Precision Loss in RoPE Angles:** Computing `cos(m * theta)` and `sin(m * theta)` in `fp16`/`bf16` for large $m$ (e.g. $m > 100{,}000$) loses phase precision; always compute RoPE frequencies and trig tables in `float32` before casting back.

---

## 5. Lab & Companion Walkthrough

- **Companion Python Lab ([ch01_02_bpe_embed.py](ch01_02_bpe_embed.py)):** Implements a minimal BPE merge tracer, verifies RoPE's exact relative-offset inner-product invariance $(\mathbf{R}_m \mathbf{q})^\top (\mathbf{R}_n \mathbf{k}) = \mathbf{q}^\top \mathbf{R}_{n-m}\mathbf{k}$, compares Linear PI vs. NTK-aware base scaling, and computes ALiBi geometric head slopes.
- **Solved Numericals ([02-Solved-Numericals.md](02-Solved-Numericals.md)):** Works through hand-traced BPE merge steps, RoPE frequency/NTK base scaling calculations, and ALiBi slope tables.

---

## 6. Summary, Key Takeaways & Navigation

- **Tokenization sets the compute budget:** Byte-level BPE eliminates `<UNK>` tokens while larger vocabularies ($128\text{k}$–$256\text{k}$) reduce sequence length at the cost of a larger $\mathbf{E}_{\text{tok}} \in \mathbb{R}^{|V| \times d}$ table.
- **Relative > Absolute PE:** RoPE and ALiBi encode relative offsets $n - m$ directly in attention scores rather than polluting the residual stream at layer 0.
- **Long-context scaling preserves high frequencies:** NTK-aware and YaRN scaling stretch low-frequency dimensions for long-range context while leaving high-frequency local token order intact.

← Module Start | [Module Index](../README.md) | [Next: Ch 3 — Attention, KV-Cache & MLA](../Ch03-Attention-KV-Cache-and-Causal-Masking/01-Chapter-Notes.md) →
