# Chapters 9–11: Convolutional Networks & Transformers

## 1. Beginner Intuition: Inductive Biases — Locality vs. Global Routing
- **CNNs (Ch 9–10):** Assume **locality** and **translation equivariance** — a cat ear detector should work anywhere in the image. Sharing a small kernel across all spatial locations cuts parameters drastically.
- **Transformers (Ch 11):** Drop spatial locality and let every token attend to *every* other token directly in $O(1)$ path length via **Scaled Dot-Product Self-Attention**, using positional encodings to inject order.

## 2. Core Mathematics

### 2.1 2D Convolution & Output Spatial Size
For input size $H_{\text{in}}$, kernel size $K$, padding $P$, stride $S$:
$$H_{\text{out}} = \left\lfloor \frac{H_{\text{in}} + 2P - K}{S} \right\rfloor + 1.$$
**Equivariance:** Shifting the input image by $(\Delta x, \Delta y)$ shifts the feature map by $(\Delta x, \Delta y)$ (up to boundary/stride effects).

### 2.2 Residual Connections
$$\mathbf{z}^{(l+1)} = \mathbf{z}^{(l)} + \mathcal{F}(\mathbf{z}^{(l)}; \mathbf{W}^{(l)}).$$
Gradient flow: $\frac{\partial \mathbf{z}^{(L)}}{\partial \mathbf{z}^{(l)}} = \prod_{k=l}^{L-1} \left(\mathbf{I} + \frac{\partial \mathcal{F}_k}{\partial \mathbf{z}^{(k)}}\right)$, keeping an identity highway $\mathbf{I}$ open so gradients do not vanish in very deep networks.

### 2.3 Scaled Dot-Product Attention & Multi-Head Attention
Given sequence $\mathbf{X} \in \mathbb{R}^{N \times d_{\text{model}}}$, project $\mathbf{Q} = \mathbf{X}\mathbf{W}_Q$, $\mathbf{K} = \mathbf{X}\mathbf{W}_K$, $\mathbf{V} = \mathbf{X}\mathbf{W}_V$ with head dimension $d_k$:
$$\text{Attention}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) = \text{softmax}\!\left(\frac{\mathbf{Q}\mathbf{K}^\top}{\sqrt{d_k}} + \mathbf{M}\right)\mathbf{V},$$
where $\mathbf{M}_{ij} = -\infty$ for $j > i$ in **causal (autoregressive) attention**.
**Multi-Head Attention (MHA):** Concatenate $H$ heads and project: $\text{MHA}(\mathbf{X}) = \text{Concat}(\text{head}_1, \dots, \text{head}_H)\mathbf{W}_O$.

---

## 3. Step-by-Step "Trivial" Details Explained
1. **Why divide $\mathbf{Q}\mathbf{K}^\top$ by $\sqrt{d_k}$?**
   If entries of $\mathbf{q}$ and $\mathbf{k}$ are independent with mean $0$ and variance $1$, their dot product $\sum_{i=1}^{d_k} q_i k_i$ has mean $0$ and variance $d_k$ (standard deviation $\sqrt{d_k}$). For large $d_k$ (e.g. $64$ or $128$), logits grow huge and push `softmax` into saturation where gradients are $\approx 0$. Dividing by $\sqrt{d_k}$ restores unit variance!
2. **Why does a $1\times 1$ convolution make sense?**
   A $1\times 1$ conv across $C_{\text{in}}$ channels with $C_{\text{out}}$ filters is simply a **shared MLP applied independently at each pixel**, mixing channel information and changing channel count without touching spatial neighbors.
3. **Why does causal masking use $-\infty$ before softmax instead of $0$ after?**
   Setting $M_{ij} = -\infty$ gives $e^{-\infty} = 0$, and the remaining weights in each row still sum to $1.0$ automatically. Zeroing *after* softmax would break the row-sum $= 1$ probability distribution.
