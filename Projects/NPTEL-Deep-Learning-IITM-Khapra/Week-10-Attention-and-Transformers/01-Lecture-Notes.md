# Week 10: Bahdanau Attention, Self-Attention, and the Transformer Architecture

> **Course:** Deep Learning (IIT Madras — Prof. Mitesh Khapra NPTEL Style)  
> **Prerequisites:** [Week 09: RNN, BPTT, LSTM & GRU](../Week-09-RNN-BPTT-LSTM-GRU/01-Lecture-Notes.md)  
> **Companion Lab:** [week10_transformer_pytorch.py](week10_transformer_pytorch.py)

---

## 1. Intuition & Motivation (101 Story)

In 2014, Seq2Seq translation compressed an entire 40-word German sentence into **one single fixed-size vector** $\mathbf{h}_T$ before the decoder even started generating English! Imagine trying to memorize a 40-word sentence as one 512-dimensional vector and translating it from memory—details at the beginning get squashed (**information bottleneck**).

**Bahdanau Attention (2015)** fixed this: instead of forcing the encoder to compress everything into $\mathbf{h}_T$, let the decoder **peek back** at *all* encoder hidden states $\{\mathbf{h}_1, \dots, \mathbf{h}_T\}$ at every decoding step, computing a soft weighted average focused on the relevant source words!

Then in **2017**, Vaswani et al. (*"Attention Is All You Need"*) asked a radical question: **Do we even need the RNN at all?** By replacing recurrence with **Self-Attention** + **Positional Encodings**, every token directly attends to every other token in $O(1)$ path length, enabling massive GPU parallelization across sequence length $T$!

---

## 2. Key Idea & Geometric Interpretation

### 2.1 Attention as a Soft Differentiable Dictionary Lookup
A Python dictionary takes a query $q$ and returns the exact value $v_i$ whose key $k_i$ matches $q$. **Attention** makes this lookup *continuous and differentiable*:
1. Compare **Query** $\mathbf{q}$ against every **Key** $\mathbf{k}_j$ via dot product (compatibility score).
2. Normalize scores into probabilities $\alpha_j \in (0, 1)$ via **Softmax**.
3. Return the weighted sum of **Values**: $\text{Attention}(\mathbf{q}, K, V) = \sum_j \alpha_j \mathbf{v}_j$.

### 2.2 Why Multi-Head Attention & Positional Encodings?
- **Multi-Head Attention (MHA):** A single attention head averages all relationships into one distribution. With $H$ heads, Head 1 can track *subject-verb agreement*, Head 2 can track *pronoun coreference*, and Head 3 can track *local syntax* simultaneously in subspaces of dimension $d_k = d_{\text{model}}/H$.
- **Permutation Equivariance & Positional Encoding:** Without recurrence, Self-Attention is a **set operation**—shuffling the input tokens gives the exact same attention outputs (shuffled)! Injecting **Sinusoidal Positional Encodings** or **RoPE (Rotary Position Embeddings)** breaks this symmetry so the model knows word order.

---

## 3. Mathematical Formulation & Complete Derivations

### 3.1 Scaled Dot-Product Attention & Why We Divide by $\sqrt{d_k}$
Given matrices $Q \in \mathbb{R}^{T_q \times d_k}$, $K \in \mathbb{R}^{T_k \times d_k}$, $V \in \mathbb{R}^{T_k \times d_v}$:

$$
\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{Q K^T}{\sqrt{d_k}} + M\right) V
$$

where $M_{ij} = 0$ for allowed positions and $M_{ij} = -\infty$ for masked future tokens (in causal/decoder self-attention).

**Exact Proof of the $\frac{1}{\sqrt{d_k}}$ Scaling Factor:**
Suppose the entries of $\mathbf{q} \in \mathbb{R}^{d_k}$ and $\mathbf{k} \in \mathbb{R}^{d_k}$ are independent zero-mean, unit-variance random variables ($\mathbb{E}[q_i] = \mathbb{E}[k_i] = 0$, $\text{Var}(q_i) = \text{Var}(k_i) = 1$). Consider their dot product $s = \mathbf{q}^T \mathbf{k} = \sum_{i=1}^{d_k} q_i k_i$:
- **Mean:** $\mathbb{E}[s] = \sum_{i=1}^{d_k} \mathbb{E}[q_i]\mathbb{E}[k_i] = 0$.
- **Variance:** Since $q_i k_i$ are independent across $i$:

$$
\text{Var}(q_i k_i) = \mathbb{E}[q_i^2 k_i^2] - (\mathbb{E}[q_i k_i])^2 = \mathbb{E}[q_i^2]\mathbb{E}[k_i^2] - 0 = 1 \times 1 = 1
$$

$$
\text{Var}(\mathbf{q}^T \mathbf{k}) = \sum_{i=1}^{d_k} \text{Var}(q_i k_i) = d_k \implies \text{Std}(\mathbf{q}^T \mathbf{k}) = \sqrt{d_k}
$$

When $d_k = 64$ or $128$, the dot products grow to magnitude $\sim \sqrt{d_k} \approx 8\text{--}11$, pushing Softmax into near one-hot saturation where $\frac{\partial \text{softmax}}{\partial s} \approx 0$! Dividing by $\sqrt{d_k}$ restores $\text{Var}\big(\frac{\mathbf{q}^T\mathbf{k}}{\sqrt{d_k}}\big) = \frac{d_k}{d_k} = 1$.

### 3.2 Multi-Head Attention (MHA) & Parameter Count
For model dimension $d_{\text{model}}$ and $H$ heads with $d_k = d_v = d_{\text{model}} / H$:

$$
\text{head}_i = \text{Attention}\big(X W_i^Q,\; X W_i^K,\; X W_i^V\big), \qquad W_i^Q, W_i^K, W_i^V \in \mathbb{R}^{d_{\text{model}} \times d_k}
$$

$$
\text{MHA}(X) = \text{Concat}(\text{head}_1, \dots, \text{head}_H) W^O, \qquad W^O \in \mathbb{R}^{H d_v \times d_{\text{model}}}
$$

**Total MHA Parameters (without biases):** $4 \times d_{\text{model}}^2$ (3 projections $Q, K, V$ + 1 output projection $W^O$). Notice this is **independent of $H$**!

### 3.3 Positional Encodings & Complexity Comparison
Vaswani et al. (2017) used sinusoidal encodings:

$$
PE_{(pos, 2i)} = \sin\left(\frac{pos}{10000^{2i / d_{\text{model}}}}\right), \qquad PE_{(pos, 2i+1)} = \cos\left(\frac{pos}{10000^{2i / d_{\text{model}}}}\right)
$$

Why? Because for any fixed offset $k$, $PE_{pos + k}$ can be written as a **linear rotation matrix** $R_k \, PE_{pos}$ (from $\sin(\alpha+\beta), \cos(\alpha+\beta)$ identities), making relative distances easy for dot products to learn! (Modern LLMs use **RoPE**, which applies this rotation directly to $Q$ and $K$ so $\mathbf{q}_m^T \mathbf{k}_n$ depends purely on $m - n$.)

**Complexity Comparison (Sequence length $T$, dimension $d$):**
- **Self-Attention:** $O(T^2 d)$ compute, $O(1)$ max path length between any two tokens, $O(1)$ sequential steps.
- **RNN / LSTM:** $O(T d^2)$ compute, $O(T)$ max path length, $O(T)$ sequential steps.

---

## 4. Research Context & Landmark Papers

| Paper | Authors & Year | Key Contribution |
| :--- | :--- | :--- |
| **Neural Machine Translation by Jointly Learning to Align and Translate** | Bahdanau, Cho & Bengio (2015) | Additive cross-attention eliminated the Seq2Seq fixed-vector bottleneck. |
| **Attention Is All You Need** | Vaswani et al. (2017) | Replaced recurrence with Scaled Dot-Product Multi-Head Self-Attention. |
| **RoFormer (RoPE)** | Su et al. (2021) | Rotary Position Embeddings encoding exact relative distance $m - n$ in $Q^T K$. |

---

## 5. Worked Numericals

### Numerical 1: Scaled Dot-Product Attention by Hand
Let $d_k = 4$, and for $T = 2$ tokens we have:

$$
Q = \begin{bmatrix} 2 & 0 & 0 & 0 \\ 0 & 2 & 0 & 0 \end{bmatrix}, \quad K = \begin{bmatrix} 1 & 0 & 0 & 0 \\ 0 & 1 & 0 & 0 \end{bmatrix}, \quad V = \begin{bmatrix} 10 & 0 \\ 0 & 20 \end{bmatrix}
$$

Compute the attention output for Token 1 (no causal mask).

**Solution:**
1. $Q K^T = \begin{bmatrix} 2 & 0 \\ 0 & 2 \end{bmatrix}$.
2. Scale by $\frac{1}{\sqrt{d_k}} = \frac{1}{\sqrt{4}} = 0.5$:

$$
\frac{Q K^T}{\sqrt{4}} = \begin{bmatrix} 1 & 0 \\ 0 & 1 \end{bmatrix}
$$

3. Softmax on Row 1 ($[1, 0]$):

$$
\alpha_{1,1} = \frac{e^1}{e^1 + e^0} = \frac{2.7183}{3.7183} \approx 0.7311, \qquad \alpha_{1,2} = 1 - 0.7311 = 0.2689
$$

4. Weighted sum of $V$:

$$
\text{Out}_1 = 0.7311[10, 0] + 0.2689[0, 20] = [7.311,\; 5.378]
$$

### Numerical 2: Causal Masking
With a **causal mask** ($M_{1,2} = -\infty$), Row 1 of $\frac{QK^T}{\sqrt{4}} + M$ becomes $[1, -\infty]$. After Softmax, $\alpha_1 = [1.0, 0.0]$, so $\text{Out}_1 = [10, 0]$ (Token 1 cannot see Token 2!).

---

### Numerical 3: Sinusoidal Positional Encoding Values

Compute $PE_{(pos, 2i)}$ and $PE_{(pos, 2i+1)}$ for $pos = 1$, $i = 0$, and $d_{\text{model}} = 512$.

**Solution:**
Angle denominator: $10000^{2(0)/512} = 10000^0 = 1.0$.
- $PE_{(1, 0)} = \sin(1) \approx \mathbf{0.8415}$.
- $PE_{(1, 1)} = \cos(1) \approx \mathbf{0.5403}$.

### Numerical 4: Self-Attention vs. RNN Sequential Depth & FLOPs

For a sequence of length $T = 512$ and hidden dim $d = 1024$:
- **Self-Attention:** $O(1)$ sequential steps; $T^2 d = 512^2 \times 1024 \approx 2.68 \times 10^8$ ops.
- **RNN:** $512$ sequential steps; $T d^2 = 512 \times 1024^2 \approx 5.37 \times 10^8$ ops ($2\times$ more FLOPs AND $512\times$ less parallelizable!).

---

## 6. Common Pitfalls & Summary Checklist

- **Pitfall 1 — Pre-LN vs. Post-LN Transformers:** Vaswani et al. (2017) placed LayerNorm *after* the residual addition (`x + Sublayer(x) -> LN`), which requires careful LR warmup. Modern LLMs use **Pre-LN** (`x + Sublayer(LN(x))`), which preserves the clean ResNet identity gradient highway!
- **Pitfall 2 — Quadratic Memory in $T$:** Naive self-attention materializes an $T \times T$ matrix ($O(T^2)$ HBM memory), solved in practice by **FlashAttention** (tiling in SRAM).

**Checklist:**
- [ ] Prove $\text{Var}(\mathbf{q}^T\mathbf{k}) = d_k$ and why $\frac{1}{\sqrt{d_k}}$ prevents Softmax saturation.
- [ ] Compute MHA parameter counts ($4d_{\text{model}}^2$) and causal attention matrices by hand.
- [ ] Run [week10_transformer_pytorch.py](week10_transformer_pytorch.py) to test Masked Multi-Head Self-Attention.
