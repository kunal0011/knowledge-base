# Chapters 9–11: Convolutional Networks & Transformers

| Field | Details |
|---|---|
| **Module** | [Deep Learning — Bishop & Bishop (2024)](../README.md) |
| **Book Chapters** | Chapters 9–11 |
| **Prerequisites** | [Ch 05–08 MLPs, Backprop & Regularization](../Ch05-08-MLPs-Backprop-and-Regularization/01-Chapter-Notes.md) |
| **Companion Lab** | [ch09_11_cnn_transformer.py](ch09_11_cnn_transformer.py) |
| **Solved Numericals** | [02-Solved-Numericals.md](02-Solved-Numericals.md) |
| **Key Concepts** | Translation Equivariance, Conv2D Arithmetic, Residual Connections, Scaled Dot-Product Attention, Multi-Head Attention |

---

## 1. Chapter Overview & Visual Architecture

Chapters 9–11 contrast two foundational inductive biases in deep learning: **local spatial weight sharing** in Convolutional Neural Networks (CNNs) and **global content-based routing** in Transformers. We also examine **residual connections**, which keep gradient highways open in both deep CNNs (ResNets) and Transformer blocks.

```mermaid
flowchart LR
    subgraph CNN["CNN Block (Local Inductive Bias)"]
        Img["Feature Map (B x C_in x H x W)"] --> Conv["2D Conv (K x K, Stride S, Pad P)"]
        Conv --> ResC["Residual Add (+ Identity)"]
    end
    subgraph TX["Transformer Block (Global Routing)"]
        Seq["Tokens X (N x d_model)"] --> QKV["Project Q, K, V"]
        QKV --> Attn["Scaled Dot-Product Attention + Mask M"]
        Attn --> MHA["Multi-Head Concat + W_O"]
        MHA --> ResT["Residual Add + LayerNorm"]
    end
```

---

## 2. Beginner Intuition: Inductive Biases — Locality vs. Global Routing

- **CNNs (Ch 9–10):** Assume **locality** and **translation equivariance** — a cat-ear detector should work anywhere in the image. Sharing a small kernel across all spatial locations cuts parameter count by orders of magnitude compared to a dense MLP.
- **Transformers (Ch 11):** Drop spatial locality and let every token attend to *every* other token directly in $O(1)$ path length via **Scaled Dot-Product Self-Attention**, using positional encodings to inject sequence order.

---

## 3. Core Mathematics & Derivations

### 3.1 2D Convolution & Output Spatial Size
Given input tensor $\mathbf{X} \in \mathbb{R}^{B \times C_{\text{in}} \times H_{\text{in}} \times W_{\text{in}}}$ and kernel $\mathbf{K} \in \mathbb{R}^{C_{\text{out}} \times C_{\text{in}} \times K \times K}$ with padding $P$ and stride $S$, the output tensor has shape $\mathbb{R}^{B \times C_{\text{out}} \times H_{\text{out}} \times W_{\text{out}}}$ where:

$$
H_{\text{out}} = \left\lfloor \frac{H_{\text{in}} + 2P - K}{S} \right\rfloor + 1, \qquad W_{\text{out}} = \left\lfloor \frac{W_{\text{in}} + 2P - K}{S} \right\rfloor + 1, \qquad \text{Params} = C_{\text{out}}\big(C_{\text{in}} K^2 + 1\big) \text{ (with bias)}.
$$

**Equivariance:** Shifting the input image by $(\Delta x, \Delta y)$ shifts the feature map by $(\Delta x, \Delta y)$ (up to boundary/stride effects).

### 3.2 Residual Connections

$$
\mathbf{z}^{(l+1)} = \mathbf{z}^{(l)} + \mathcal{F}(\mathbf{z}^{(l)}; \mathbf{W}^{(l)}).
$$

Gradient flow:

$$
\frac{\partial \mathbf{z}^{(L)}}{\partial \mathbf{z}^{(l)}} = \prod_{k=l}^{L-1} \left(\mathbf{I} + \frac{\partial \mathcal{F}_k}{\partial \mathbf{z}^{(k)}}\right),
$$

keeping an identity highway $\mathbf{I}$ open so gradients do not vanish in very deep networks.

### 3.3 Scaled Dot-Product Attention & Multi-Head Attention
Given sequence $\mathbf{X} \in \mathbb{R}^{N \times d_{\text{model}}}$, project $\mathbf{Q} = \mathbf{X}\mathbf{W}_Q \in \mathbb{R}^{N \times d_k}$, $\mathbf{K} = \mathbf{X}\mathbf{W}_K \in \mathbb{R}^{N \times d_k}$, and $\mathbf{V} = \mathbf{X}\mathbf{W}_V \in \mathbb{R}^{N \times d_v}$ using learned matrices $\mathbf{W}_Q, \mathbf{W}_K \in \mathbb{R}^{d_{\text{model}} \times d_k}$ and $\mathbf{W}_V \in \mathbb{R}^{d_{\text{model}} \times d_v}$:

$$
\text{Attention}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) = \text{softmax}\!\left(\frac{\mathbf{Q}\mathbf{K}^\top}{\sqrt{d_k}} + \mathbf{M}\right)\mathbf{V} \in \mathbb{R}^{N \times d_v},
$$

where $\mathbf{M} \in \mathbb{R}^{N \times N}$ has $\mathbf{M}_{ij} = -\infty$ for $j > i$ (and $0$ otherwise) in **causal (autoregressive) attention**.
**Multi-Head Attention (MHA):** Run $H$ parallel heads (typically $d_k = d_v = d_{\text{model}}/H$), concatenate, and project with $\mathbf{W}_O \in \mathbb{R}^{H d_v \times d_{\text{model}}}$:

$$
\text{MHA}(\mathbf{X}) = \text{Concat}(\text{head}_1, \dots, \text{head}_H)\mathbf{W}_O \in \mathbb{R}^{N \times d_{\text{model}}}.
$$

### 3.4 Step-by-Step "Trivial" Details Explained
1. **Why divide $\mathbf{Q}\mathbf{K}^\top$ by $\sqrt{d_k}$?**
   If entries of $\mathbf{q}$ and $\mathbf{k}$ are independent with mean $0$ and variance $1$, their dot product $\sum_{i=1}^{d_k} q_i k_i$ has mean $0$ and variance $d_k$ (standard deviation $\sqrt{d_k}$). For large $d_k$ (e.g., $64$ or $128$), logits grow large and push `softmax` into saturation where gradients are $\approx 0$. Dividing by $\sqrt{d_k}$ restores unit variance.
2. **Why does a $1\times 1$ convolution make sense?**
   A $1\times 1$ conv across $C_{\text{in}}$ channels with $C_{\text{out}}$ filters is simply a **shared MLP applied independently at each pixel**, mixing channel information and changing channel count without touching spatial neighbors.
3. **Why does causal masking use $-\infty$ before softmax instead of $0$ after?**
   Setting $M_{ij} = -\infty$ gives $e^{-\infty} = 0$, and the remaining weights in each row still sum to $1.0$ automatically. Zeroing *after* softmax would break the row-sum $= 1$ probability distribution.

---

## 4. Algorithms, Failure Modes & Edge Cases

### Quadratic Attention Bottleneck
Self-attention materializes $\mathbf{Q}\mathbf{K}^\top \in \mathbb{R}^{N \times N}$, costing $O(N^2 d_k)$ compute and $O(N^2)$ memory in sequence length $N$. Long-context models mitigate this with FlashAttention (tiled IO-aware softmax), Grouped-Query Attention (GQA), or KV caching during autoregressive decoding.

### Common Failure Modes
- **Missing Positional Encodings:** Self-attention without positional encodings is **permutation-equivariant** — it treats a sentence as a bag of tokens and cannot distinguish word order.
- **Pre-LN vs. Post-LN Instability:** Placing LayerNorm *after* the residual add (Post-LN) can cause gradient blow-up without careful learning-rate warmup; **Pre-LN** ($\mathbf{z} + \mathcal{F}(\text{LN}(\mathbf{z}))$) stabilizes deep Transformer training.
- **Strided Conv Information Loss / Checkerboarding:** Non-divisible $H_{\text{in}} + 2P - K$ drops border pixels silently; transposed convolutions with stride $> 1$ and $K \bmod S \neq 0$ produce checkerboard artifacts unless replaced by resize + conv.

---

## 5. Lab & Companion Walkthrough

- **Solved Numericals ([02-Solved-Numericals.md](02-Solved-Numericals.md)):** Computes (1) Conv2D output dimensions and parameter count, (2) a full scaled dot-product attention matrix by hand, and (3) causal masking on token 1.
- **Python Verification Lab ([ch09_11_cnn_transformer.py](ch09_11_cnn_transformer.py)):** Implements `softmax_rows` and verifies `H_out`, Conv2D parameter count `params`, and the exact attention weight matrix and output tensor.

---

## 6. Summary & Key Takeaways

- **CNNs exploit locality & equivariance:** Weight sharing across space makes visual feature extraction parameter-efficient.
- **Residual connections preserve gradients:** The $\mathbf{I} + \frac{\partial \mathcal{F}}{\partial \mathbf{z}}$ structure prevents vanishing gradients in deep architectures.
- **Attention is $O(1)$ path length, $O(N^2)$ memory:** Every token directly interacts with every other token, scaled by $1/\sqrt{d_k}$ to prevent softmax saturation.
- **Causal masks belong in logit space:** Adding $-\infty$ before softmax zeroes future tokens while preserving valid probability distributions.

---
← [Previous: Ch 05–08 MLPs, Backprop & Regularization](../Ch05-08-MLPs-Backprop-and-Regularization/01-Chapter-Notes.md) | [Module Index](../README.md) | [Next: Ch 12–13 GNNs & Continuous-Time Models →](../Ch12-13-GNNs-and-Continuous-Time/01-Chapter-Notes.md)
