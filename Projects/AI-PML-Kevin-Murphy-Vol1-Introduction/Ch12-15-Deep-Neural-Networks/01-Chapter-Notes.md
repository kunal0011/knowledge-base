# Chapters 12–15: Generalized Linear Models and Deep Neural Networks (MLPs, CNNs, RNNs, Transformers)

| Field | Details |
| :--- | :--- |
| **Module** | [README](../README.md) |
| **Book Chapters** | Kevin P. Murphy, *Probabilistic Machine Learning: An Introduction* (Vol. 1, MIT Press, 2022), Part III (Ch. 12–15) |
| **Prerequisites** | [Ch 1–3: Exponential Families](../Ch01-03-Probability-and-Distributions/01-Chapter-Notes.md), [Ch 9–11: Linear Models](../Ch09-11-Linear-and-Generalized-Models/01-Chapter-Notes.md), [AI-Deep-Learning-Bishop-Foundations-2024](../../AI-Deep-Learning-Bishop-Foundations-2024/README.md) |
| **Companion Lab** | [ch12_15_deep_nets_pytorch.py](ch12_15_deep_nets_pytorch.py) |
| **Quiz & Solutions** | [02-Quiz-and-Solutions.md](02-Quiz-and-Solutions.md) |
| **Key Concepts** | Canonical-Link GLMs, Backpropagation, ResNet Skip Connections, GELU, CNN Receptive Fields, Depthwise Separable Convs, Scaled Dot-Product Self-Attention |

---

## 1. Chapter Overview & Visual Architecture

Part III unifies classical Generalized Linear Models with modern Deep Learning architectures. Chapter 12 shows that Linear, Logistic, Softmax, and Poisson regression are all instances of a single Exponential Family template. Chapters 13–15 replace fixed hand-crafted features $\mathbf{\phi}(\mathbf{x})$ with learned hierarchical representations: MLPs and ResNets (Ch. 13), translation-equivariant CNNs (Ch. 14), and sequence models culminating in Scaled Dot-Product Self-Attention and Transformers (Ch. 15).

```mermaid
flowchart LR
    X["Input Embeddings X (B x T x d_model) + PosEnc"] --> Proj["Linear Projections Q, K, V (B x H x T x d_k)"]
    Proj --> Score["QK^T / sqrt(d_k) + Causal Mask M"]
    Score --> Soft["Softmax -> Attention Weights (B x H x T x T)"]
    Soft --> Out["Multiply by V -> MHA Concat W^O"]
    Out --> Res["Residual Add & LayerNorm -> FFN"]
```

---

## 2. Beginner Intuition ("Why This Exists")

- **From GLMs to Deep Nets:** A GLM predicts the natural parameter $\eta = \mathbf{w}^T \mathbf{x}$ of an output distribution directly from raw inputs—which only works when features are linearly predictive. Deep neural networks stack nonlinear layers $\mathbf{h}^{(L)}(\mathbf{x})$ to *learn* the feature representation automatically, then feed $\mathbf{h}^{(L)}$ into a GLM head.
- **Why ResNets, CNNs, and Transformers have their specific inductive biases:**
  - **ResNets** add $\mathbf{x} + \mathcal{F}(\mathbf{x})$ so gradients flow through an unimpeded identity highway.
  - **CNNs** share local $K \times K$ filters across space so shifting an image shifts its feature map.
  - **Transformers** replace $O(T)$-step sequential RNN recurrence with $O(1)$-path-length all-to-all attention, enabling massive GPU parallelism.

---

## 3. Core Mathematics & Derivations

### 3.1 Generalized Linear Models & Canonical Links (Ch. 12)

Given Exponential Family likelihood $p(y \mid \eta) = h(y)\exp(\eta y - A(\eta))$ with **canonical link** $\eta = \mathbf{w}^T \mathbf{x}$ ($\mathbf{w}, \mathbf{x} \in \mathbb{R}^D$), the NLL for dataset $\{(\mathbf{x}_i, y_i)\}_{i=1}^N$ ($X \in \mathbb{R}^{N \times D}$) is:

$$
\text{NLL}(\mathbf{w}) = \sum_{i=1}^N \big(A(\eta_i) - \eta_i y_i\big) + \text{const}, \qquad \eta_i = \mathbf{w}^T \mathbf{x}_i
$$

Using Ch. 3's identity $A'(\eta_i) = \mathbb{E}[y_i \mid \mathbf{x}_i] \triangleq \mu_i$ and $A''(\eta_i) = \text{Var}(y_i \mid \mathbf{x}_i) \triangleq s_i \ge 0$:

$$
\nabla_{\mathbf{w}} \text{NLL}(\mathbf{w}) = \sum_{i=1}^N (\mu_i - y_i)\mathbf{x}_i = X^T(\mathbf{\mu} - \mathbf{y}) \in \mathbb{R}^D
$$

$$
\nabla_{\mathbf{w}}^2 \text{NLL}(\mathbf{w}) = \sum_{i=1}^N \text{Var}(y_i \mid \mathbf{x}_i)\, \mathbf{x}_i \mathbf{x}_i^T = X^T S X \succeq 0 \in \mathbb{R}^{D \times D}
$$

**Every canonical-link GLM is globally convex**, with gradient $(\mu_i - y_i)\mathbf{x}_i$ and Fisher/Hessian $X^T S X$:
- **Gaussian:** $\mu = \eta$, $\text{Var} = \sigma^2$.
- **Bernoulli:** $\mu = \sigma(\eta)$, $\text{Var} = \mu(1 - \mu)$.
- **Poisson:** $\mu = e^\eta$, $\text{Var} = \mu$.

### 3.2 MLPs, Backpropagation & ResNets (Ch. 13)

- **Backpropagation:** For layer $l$ with pre-activation $\mathbf{a}^{(l)} = W^{(l)} \mathbf{h}^{(l-1)} + \mathbf{b}^{(l)}$ ($W^{(l)} \in \mathbb{R}^{d_l \times d_{l-1}}$) and activation $\mathbf{h}^{(l)} = g(\mathbf{a}^{(l)})$, error signal $\mathbf{\delta}^{(l)} = \frac{\partial \mathcal{L}}{\partial \mathbf{a}^{(l)}} \in \mathbb{R}^{d_l}$ propagates via:

$$
\mathbf{\delta}^{(l-1)} = \big((W^{(l)})^T \mathbf{\delta}^{(l)}\big) \odot g'(\mathbf{a}^{(l-1)}), \qquad \nabla_{W^{(l)}} \mathcal{L} = \mathbf{\delta}^{(l)}(\mathbf{h}^{(l-1)})^T
$$

- **Residual Connections:** $\mathbf{x}_{l+1} = \mathbf{x}_l + \mathcal{F}(\mathbf{x}_l)$ ensures:

$$
\frac{\partial \mathbf{x}_L}{\partial \mathbf{x}_l} = I + \frac{\partial}{\partial \mathbf{x}_l}\sum_{i=l}^{L-1}\mathcal{F}(\mathbf{x}_i)
$$

preserving an unimpeded identity gradient path.
- **GELU vs. ReLU:** $\text{GELU}(x) = x \Phi(x)$ provides smooth non-zero curvature near $0$, standard in Transformers.

### 3.3 CNNs: Geometry, Receptive Field & Efficiency (Ch. 14)

- **Output Spatial Size:** For input $(B, C_{\text{in}}, H_{\text{in}}, W_{\text{in}})$, kernel $K$, padding $P$, stride $S$, dilation $D$:

$$
H_{\text{out}} = \left\lfloor \frac{H_{\text{in}} + 2P - D(K-1) - 1}{S} \right\rfloor + 1
$$

- **$1 \times 1$ Bottlenecks & Depthwise Separable Convs:** Factorizing $K \times K$ spatial filtering and $1 \times 1$ channel mixing cuts FLOPs/parameters by $\approx 8\text{--}9\times$ for $K = 3$.

### 3.4 Sequence Models & Scaled Dot-Product Attention (Ch. 15)

For input $X \in \mathbb{R}^{B \times T \times d_{\text{model}}}$, each attention head $h \in \{1, \dots, H\}$ projects $Q_h = X W_h^Q$, $K_h = X W_h^K$, $V_h = X W_h^V \in \mathbb{R}^{B \times T \times d_k}$ ($d_k = d_{\text{model}} / H$):

$$
\text{Attention}(Q_h, K_h, V_h) = \text{softmax}\left(\frac{Q_h K_h^T}{\sqrt{d_k}} + M\right) V_h \in \mathbb{R}^{B \times T \times d_k}
$$

- **Why $\frac{1}{\sqrt{d_k}}$?** For i.i.d. unit-variance $\mathbf{q}, \mathbf{k} \in \mathbb{R}^{d_k}$, $\text{Var}(\mathbf{q}^T\mathbf{k}) = d_k$. Dividing by $\sqrt{d_k}$ restores unit variance so Softmax does not saturate into one-hot vectors with near-zero gradients.
- **Multi-Head Attention (MHA) Parameter Count:** $4 d_{\text{model}}^2$ (for $W^Q, W^K, W^V, W^O \in \mathbb{R}^{d_{\text{model}} \times d_{\text{model}}}$, independent of head count $H$).

### 3.5 Worked Numericals

#### Numerical 1: Poisson GLM Gradient & Hessian
In a Poisson GLM ($y \mid \mathbf{x} \sim \text{Poisson}(e^{\mathbf{w}^T\mathbf{x}})$), suppose $N = 1$ sample has $\mathbf{x} = [1, 2]^T$, $\eta = \mathbf{w}^T\mathbf{x} = \ln(4)$, and $y = 7$. Compute $\nabla_{\mathbf{w}} \text{NLL}$ and $\nabla_{\mathbf{w}}^2 \text{NLL}$.

**Solution:**
Here $\mu = e^{\ln 4} = 4$, and for Poisson $\text{Var}(y \mid \mathbf{x}) = \mu = 4$:
- $\nabla_{\mathbf{w}} \text{NLL} = (\mu - y)\mathbf{x} = (4 - 7)[1, 2]^T = [-3, -6]^T$.
- $\nabla_{\mathbf{w}}^2 \text{NLL} = \mu \mathbf{x}\mathbf{x}^T = 4 \begin{bmatrix} 1 & 2 \\ 2 & 4 \end{bmatrix} = \begin{bmatrix} 4 & 8 \\ 8 & 16 \end{bmatrix} \succeq 0$.

#### Numerical 2: Transformer MHA Parameter Count
A Transformer block has $d_{\text{model}} = 768$, $H = 12$ heads, and an FFN expanding $768 \to 3072 \to 768$ (no biases). Compute MHA + FFN parameters per layer.

**Solution:**
- **MHA:** $4 d_{\text{model}}^2 = 4 \times 768^2 = 4 \times 589{,}824 = 2{,}359{,}296$.
- **FFN:** $2 \times (768 \times 3072) = 2 \times 2{,}359{,}296 = 4{,}718{,}592$.
- **Total per block:** $\mathbf{7{,}077{,}888}$ parameters ($\approx 7.08\text{M}$).

---

## 4. Algorithms, Failure Modes & Edge Cases

### 4.1 Proper Initialization & Normalization
- **He (Kaiming) Init for ReLU:** $\text{Var}(W^{(l)}) = \frac{2}{d_{\text{in}}}$ keeps forward activation variance constant across layers (the factor of $2$ compensates for ReLU zeroing half the activations).
- **Pre-LN vs. Post-LN Transformers:** Placing `LayerNorm` *before* MHA/FFN inside the residual branch (`x + Sublayer(LN(x))`) stabilizes gradients and eliminates the need for fragile learning-rate warmup.

### 4.2 Failure Modes & Edge Cases

- **Pitfall 1 — Missing Causal Mask in Autoregressive Decoders:** Without $M_{ij} = -\infty$ for $j > i$, token $i$ attends to future ground-truth tokens during training, yielding near-zero training loss and gibberish at test time.
- **Pitfall 2 — Dying ReLUs:** Large negative bias or excessive learning rate can push a neuron into $a < 0$ for all inputs, giving $g'(a) = 0$ forever; GELU/SiLU or smaller learning rates prevent this.
- **Pitfall 3 — $O(T^2)$ Attention Memory Bottleneck:** Self-attention materializes a $B \times H \times T \times T$ matrix, which explodes for long contexts ($T \ge 32\text{k}$), motivating FlashAttention (tiling without materializing $T \times T$ in HBM).

---

## 5. Lab & Companion Walkthrough

- **PyTorch Verification Lab ([ch12_15_deep_nets_pytorch.py](ch12_15_deep_nets_pytorch.py)):** Verifies Poisson GLM gradient/Hessian PSD, tests ResNet gradient norms vs. plain deep MLPs, and implements Scaled Dot-Product Multi-Head Attention with causal masking.
- **Quiz & Solutions ([02-Quiz-and-Solutions.md](02-Quiz-and-Solutions.md)):** Practice problems on canonical GLM links, CNN output shapes, ResNet gradient flow, and Transformer parameter/FLOP counting.

---

## 6. Summary, Key Takeaways & Navigation

- **Canonical GLMs:** Every canonical-link Exponential Family GLM has gradient $X^T(\mathbf{\mu} - \mathbf{y})$ and PSD Hessian $X^T S X$.
- **Deep Nets & Gradients:** Residual connections, normalization, and He init keep gradient magnitudes $O(1)$ across depth.
- **Self-Attention:** Scaling dot products by $1/\sqrt{d_k}$ prevents Softmax saturation, while $4 d_{\text{model}}^2$ parameters power $O(1)$-path-length sequence mixing.

**Checklist:**
- [ ] Derive canonical GLM gradient & Hessian.
- [ ] Prove $\text{Var}(\mathbf{q}^T\mathbf{k}) = d_k$ for unit-variance projections.
- [ ] Run [ch12_15_deep_nets_pytorch.py](ch12_15_deep_nets_pytorch.py) to verify GLM Hessians and MHA.

---

← [Previous: Ch 9–11 Linear & Generalized Models](../Ch09-11-Linear-and-Generalized-Models/01-Chapter-Notes.md) | [Module Index](../README.md) | [Next: Ch 16–18 Kernels & Gaussian Processes](../Ch16-18-Kernels-and-Gaussian-Processes/01-Chapter-Notes.md) →
