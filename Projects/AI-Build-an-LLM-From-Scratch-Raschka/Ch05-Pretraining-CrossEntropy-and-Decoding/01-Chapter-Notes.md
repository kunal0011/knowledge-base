# Chapter 5: Pretraining, Optimization Schedules, Scaling Laws & Decoding (Deep Dive)

| Field | Details |
|---|---|
| **Module** | [Build an LLM From Scratch — Module Index](../README.md) |
| **Book Chapters** | Ch 5 (*Build a Large Language Model (From Scratch)*) |
| **Prerequisites** | [Chapter 4: GPT Architecture & MoE](../Ch04-GPT-Architecture-LayerNorm-and-GELU/01-Chapter-Notes.md), [Information Theory — Cover & Thomas](../../AI-Information-Theory-Cover-and-Thomas/README.md) |
| **Companion Lab** | [ch05_pretrain_decode.py](ch05_pretrain_decode.py) |
| **Solved Numericals** | [02-Solved-Numericals.md](02-Solved-Numericals.md) |
| **Key Concepts** | Cross-Entropy, Perplexity & Bits Per Byte (BPB), AdamW, Cosine LR + Linear Warmup, Global Norm Clipping, Chinchilla Scaling, Temperature, Top-$k$ & Top-$p$ |

---

## 1. Chapter Overview & Visual Architecture

Once the Transformer architecture is assembled, pretraining optimizes next-token cross-entropy over trillions of tokens while keeping gradient norms bounded and compute allocation optimal. This chapter connects optimization stability (warmup, AdamW, global clipping) with Chinchilla compute-optimal scaling and autoregressive decoding strategies, setting up post-training in [Chapters 6–7](../Ch06-07-FineTuning-LoRA-and-DPO-Alignment/01-Chapter-Notes.md).

```mermaid
flowchart LR
    DATA["Tokenized Corpus (B, T)"] --> FWD["GPT Forward Pass -> Logits (B, T, V)"]
    FWD --> LOSS["Shifted Cross-Entropy Loss"]
    LOSS --> CLIP["Global Gradient Norm Clipping"]
    CLIP --> OPT["AdamW + Linear Warmup + Cosine Decay"]
    OPT --> EVAL["Validation: Perplexity and BPB"]
    EVAL --> DEC["Inference Decoding (Temp, Top-k, Top-p)"]
```

---

## 2. Beginner Intuition ("Why This Exists")

Training an LLM is not just calling `loss.backward()`. You must stabilize early steps with **learning rate warmup**, prevent gradient spikes with **global norm clipping**, decay weights cleanly with **AdamW**, size model vs. tokens using **Chinchilla Scaling Laws**, and shape output distributions at inference with **Temperature, Top-$k$, and Top-$p$**.

---

## 3. Core Mathematics & Derivations

### 3.1 Next-Token Cross-Entropy, Perplexity & Bits Per Byte (BPB)

Given logits $\mathbf{Z} \in \mathbb{R}^{B \times T \times |V|}$ and shifted targets $\mathbf{y} \in \{0, \dots, |V|-1\}^{B \times T}$:

$$
\mathcal{L}_{\text{CE}} = -\frac{1}{BT}\sum_{b=1}^B \sum_{t=1}^T \ln P_\theta(y_{b,t} \mid \mathbf{y}_{b,<t}), \qquad \text{PPL} = \exp(\mathcal{L}_{\text{CE}}).
$$

To compare models with *different* tokenizers fairly, convert to **bits per byte (BPB)**:

$$
\text{BPB} = \frac{\mathcal{L}_{\text{CE}} \cdot N_{\text{tokens}}}{N_{\text{bytes}} \cdot \ln 2}.
$$

### 3.2 AdamW & Cosine LR Schedule with Linear Warmup

Given warmup steps $T_w$, total steps $T_{\max}$, peak LR $\eta_{\max}$, min LR $\eta_{\min} \approx 0.1 \eta_{\max}$:

$$
\eta_t = \begin{cases} \eta_{\max}\frac{t}{T_w} & t \le T_w, \\ \eta_{\min} + \frac{1}{2}(\eta_{\max} - \eta_{\min})\left(1 + \cos\!\left(\pi \frac{t - T_w}{T_{\max} - T_w}\right)\right) & t > T_w. \end{cases}
$$

**Global Gradient Norm Clipping:** Compute $G = \sqrt{\sum_p \Vert \nabla_p \mathcal{L} \Vert_2^2}$. If $G > c$ (typically $c = 1.0$), multiply every gradient by $\frac{c}{G}$ — preserving the exact direction of the joint gradient vector!

### 3.3 Chinchilla Compute-Optimal Scaling Laws (Hoffmann et al., 2022)

Loss follows a power law $L(N, D) = E + \frac{A}{N^\alpha} + \frac{B}{D^\beta}$ ($\alpha \approx 0.34, \beta \approx 0.28$). Under fixed FLOP budget $C = 6ND$:

$$
N_{\text{opt}} \propto C^{0.50}, \qquad D_{\text{opt}} \propto C^{0.50} \implies D_{\text{opt}} \approx 20 N_{\text{opt}}.
$$

(Note: Modern inference-heavy models like Llama-3 intentionally **overtrain** far beyond $20N$, e.g. $15\text{T}$ tokens on $8\text{B}$ params $\approx 1875N$, to make inference cheaper!)

### 3.4 Decoding Strategies: Beam Search vs. Sampling

- **Greedy / Beam Search:** Maximizes sequence probability $\prod_t P(y_t \mid y_{<t})$, which paradoxically causes **degenerate repetition** on open-ended text.
- **Temperature + Top-$k$ + Top-$p$ (Nucleus):** Scale logits $\mathbf{z}' = \mathbf{z}/\tau$, filter tail noise by keeping the top-$k$ tokens or smallest set $V^{(p)}$ with $\sum_{w \in V^{(p)}} P(w) \ge p$, then sample from the renormalized truncated distribution.

### 3.5 Step-by-Step "Trivial" Details Explained

1. **Why do we use *linear warmup* at the start of LLM training?**
   At step $0$, Adam's second-moment buffer $\mathbf{v}_t$ is cold and noisy, and weights are random. Taking full-size steps $\eta_{\max}$ in early iterations causes attention logits to explode and gradients to spike; warming up over $0.5\%$–$2\%$ of steps lets Adam's variance estimates stabilize first!
2. **Why clip by *global* gradient norm instead of clipping each parameter's gradient independently?**
   Clipping each tensor independently distorts the relative magnitudes between layers (changing the descent direction!). Global norm clipping scales *every* gradient by the same scalar $\frac{c}{G} < 1$, keeping the exact steepest-descent direction.
3. **Why is Perplexity $= \exp(\mathcal{L}_{\text{CE}})$ meaningful across tokenizers? Wait — IS it?**
   **Careful!** Perplexity per token depends on tokenizer granularity (a model with larger tokens has higher per-token loss even at the same bit-per-character compression). To compare models with *different* tokenizers fairly, convert to **bits per byte (BPB)**: $\frac{\mathcal{L}_{\text{CE}} \cdot N_{\text{tokens}}}{N_{\text{bytes}} \cdot \ln 2}$!

---

## 4. Algorithms, Failure Modes & Edge Cases

### Nucleus (Top-$p$) Sampling Algorithm

1. Divide logits $\mathbf{z} \in \mathbb{R}^{|V|}$ by temperature $\tau > 0$ and apply softmax to get $\mathbf{p}$.
2. Sort probabilities descending: $p_{(1)} \ge p_{(2)} \ge \dots \ge p_{(|V|)}$.
3. Compute cumulative sum $c_k = \sum_{j=1}^k p_{(j)}$; keep all tokens up to the first index $k^*$ where $c_{k^*} \ge p$ (always keeping at least $p_{(1)}$).
4. Zero out discarded tokens, renormalize, and sample one token ID.

### Failure Modes & Edge Cases

- **Weight Decay Applied to Norms & Biases:** Applying AdamW weight decay to 1D LayerNorm/RMSNorm gains $\mathbf{\gamma}$ or biases shrinks scale parameters toward zero and hurts stability; always exclude 1D norm/bias parameters from weight decay.
- **Zero or Near-Zero Temperature ($\tau \to 0$):** Dividing logits by $\tau = 0$ causes division-by-zero `NaN`; handle $\tau \le 0$ as an explicit `argmax` greedy branch.
- **Degenerate Loss Spikes in `bf16`:** Unclipped data-batch anomalies (e.g., repeated HTML garbage) can spike $G \gg 100$. Log $G$ before clipping and skip/rewind batches if spikes persist.
- **Misleading Perplexity Comparisons:** Comparing PPL directly between a $32\text{k}$-vocab model and a $128\text{k}$-vocab model is invalid without converting to BPB.

---

## 5. Lab & Companion Walkthrough

- **Companion Python Lab ([ch05_pretrain_decode.py](ch05_pretrain_decode.py)):** Computes initial random-init cross-entropy and perplexity ($\ln |V|$), applies temperature scaling, and implements both top-$k$ and top-$p$ nucleus filtering with exact renormalization.
- **Solved Numericals ([02-Solved-Numericals.md](02-Solved-Numericals.md)):** Walks through GPT-2 initial perplexity ($50{,}257$), validation perplexity, and step-by-step top-$k$/top-$p$ logit truncation.

---

## 6. Summary, Key Takeaways & Navigation

- **Stability requires warmup + global clipping + selective AdamW decay:** Warmup protects cold Adam moments, global clipping preserves gradient direction, and norm/bias parameters stay decay-free.
- **Chinchilla vs. inference-optimal scaling:** Training-compute optimality prescribes $D \approx 20N$, whereas modern open-weight models overtrain to $100N$–$1800N$ to minimize serving cost.
- **Compare tokenizers with BPB, decode with Top-$p$:** Use bits per byte for cross-tokenizer evaluation and nucleus sampling to balance fluency and diversity.

← [Previous: Ch 4 — GPT Architecture, SwiGLU & MoE](../Ch04-GPT-Architecture-LayerNorm-and-GELU/01-Chapter-Notes.md) | [Module Index](../README.md) | [Next: Ch 6–7 — Fine-Tuning, LoRA & DPO](../Ch06-07-FineTuning-LoRA-and-DPO-Alignment/01-Chapter-Notes.md) →
