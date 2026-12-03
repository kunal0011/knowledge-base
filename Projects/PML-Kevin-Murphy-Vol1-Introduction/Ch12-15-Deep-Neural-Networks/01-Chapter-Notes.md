# Chapters 12–15: Generalized Linear Models and Deep Neural Networks (MLPs, CNNs, RNNs, Transformers)

> **Book:** Kevin P. Murphy, *Probabilistic Machine Learning: An Introduction* (Vol. 1, MIT Press, 2022), Part III (Ch. 12–15)  
> **Companion Lab:** [ch12_15_deep_nets_pytorch.py](ch12_15_deep_nets_pytorch.py)

---

## 1. Intuition & Engineering Motivation (Chapters 12–15)

Part III of Murphy Vol. 1 unifies classical Generalized Linear Models with modern Deep Learning architectures:
1. **GLMs (Ch. 12):** Linear, Logistic, Softmax, and Poisson regression are *all* instances of one single template: predict the natural parameter $\boldsymbol{\eta} = W\mathbf{x} + \mathbf{b}$ of an Exponential Family output!
2. **MLPs & Backpropagation (Ch. 13):** Replace fixed hand-crafted features $\boldsymbol{\phi}(\mathbf{x})$ with learned hierarchical nonlinear layers, stabilized by **ReLU/GELU**, **He/Xavier init**, **BatchNorm/LayerNorm**, and **ResNet skip connections**.
3. **CNNs (Ch. 14):** Enforce **translation equivariance** via local weight sharing, dilated convolutions, $1 \times 1$ bottlenecks, and depthwise separable convolutions.
4. **Sequence Models & Transformers (Ch. 15):** Replace sequential $O(T)$ RNN/LSTM recurrence with parallel $O(1)$-path-length **Scaled Dot-Product Self-Attention** and **Positional Encodings**.

---

## 2. Generalized Linear Models & Canonical Links (Chapter 12)

Given Exponential Family likelihood $p(y \mid \eta) = h(y)\exp(\eta y - A(\eta))$ with **canonical link** $\eta = \mathbf{w}^T \mathbf{x}$, the NLL for dataset $\{(\mathbf{x}_i, y_i)\}_{i=1}^N$ is:

$$
\text{NLL}(\mathbf{w}) = \sum_{i=1}^N \big(A(\eta_i) - \eta_i y_i\big) + \text{const}, \qquad \eta_i = \mathbf{w}^T \mathbf{x}_i
$$

Using Ch. 3's identity $A'(\eta_i) = \mathbb{E}[y_i \mid \mathbf{x}_i] \triangleq \mu_i$ and $A''(\eta_i) = \text{Var}(y_i \mid \mathbf{x}_i) \triangleq s_i \ge 0$:

$$
\nabla_{\mathbf{w}} \text{NLL}(\mathbf{w}) = \sum_{i=1}^N (\mu_i - y_i)\mathbf{x}_i = X^T(\boldsymbol{\mu} - \mathbf{y})
$$

$$
\nabla_{\mathbf{w}}^2 \text{NLL}(\mathbf{w}) = \sum_{i=1}^N \text{Var}(y_i \mid \mathbf{x}_i)\, \mathbf{x}_i \mathbf{x}_i^T = X^T S X \succeq 0
$$

**Every canonical-link GLM is globally convex**, with gradient $(\mu_i - y_i)\mathbf{x}_i$ and Fisher/Hessian $X^T S X$:
- **Gaussian:** $\mu = \eta$, $\text{Var} = \sigma^2$.
- **Bernoulli:** $\mu = \sigma(\eta)$, $\text{Var} = \mu(1 - \mu)$.
- **Poisson:** $\mu = e^\eta$, $\text{Var} = \mu$.

---

## 3. Deep Neural Networks: MLPs, CNNs, RNNs & Transformers (Chapters 13–15)

### 3.1 MLPs, Vanishing Gradients & ResNets (Ch. 13)
- **Backpropagation:** Error signal $\boldsymbol{\delta}^{(l)} = \frac{\partial \mathcal{L}}{\partial \mathbf{a}^{(l)}}$ propagates via $\boldsymbol{\delta}^{(l-1)} = \big((W^{(l)})^T \boldsymbol{\delta}^{(l)}\big) \odot g'(\mathbf{a}^{(l-1)})$, giving $\nabla_{W^{(l)}} \mathcal{L} = \boldsymbol{\delta}^{(l)}(\mathbf{h}^{(l-1)})^T$.
- **Residual Connections:** $\mathbf{x}_{l+1} = \mathbf{x}_l + \mathcal{F}(\mathbf{x}_l)$ ensures $\frac{\partial \mathbf{x}_L}{\partial \mathbf{x}_l} = I + \frac{\partial}{\partial \mathbf{x}_l}\sum_{i=l}^{L-1}\mathcal{F}(\mathbf{x}_i)$, preserving an unimpeded identity gradient path.
- **GELU vs. ReLU:** $\text{GELU}(x) = x \Phi(x)$ provides smooth non-zero curvature near $0$, standard in Transformers.

### 3.2 CNNs: Geometry, Receptive Field & Efficiency (Ch. 14)
- **Output Spatial Size:** $H_{\text{out}} = \left\lfloor \frac{H_{\text{in}} + 2P - D(K-1) - 1}{S} \right\rfloor + 1$.
- **1x1 Bottlenecks & Depthwise Separable Convs:** Factorizing $K \times K$ spatial filtering and $1 \times 1$ channel mixing cuts FLOPs/parameters by $\approx 8\text{--}9\times$ for $K = 3$.

### 3.3 Sequence Models: LSTM/GRU vs. Scaled Dot-Product Attention (Ch. 15)
```mermaid
flowchart LR
    X["Input Embeddings + Positional Encoding"] --> Proj["Linear Projections Q, K, V"]
    Proj --> Score["QK^T / sqrt(d_k) + Causal Mask M"]
    Score --> Soft["Softmax -> Attention Weights"]
    Soft --> Out["Multiply by V -> MHA Concat W^O"]
```

- **Why $\frac{1}{\sqrt{d_k}}$?** For i.i.d. unit-variance $\mathbf{q}, \mathbf{k} \in \mathbb{R}^{d_k}$, $\text{Var}(\mathbf{q}^T\mathbf{k}) = d_k$. Dividing by $\sqrt{d_k}$ restores unit variance so Softmax does not saturate into one-hot vectors with zero gradients!
- **Multi-Head Attention (MHA) Parameter Count:** $4 d_{\text{model}}^2$ (for $W^Q, W^K, W^V, W^O$, independent of head count $H$).

---

## 4. Worked Numericals

### Numerical 1: Poisson GLM Gradient & Hessian
In a Poisson GLM ($y \mid \mathbf{x} \sim \text{Poisson}(e^{\mathbf{w}^T\mathbf{x}})$), suppose $N = 1$ sample has $\mathbf{x} = [1, 2]^T$, $\eta = \mathbf{w}^T\mathbf{x} = \ln(4)$, and $y = 7$. Compute $\nabla_{\mathbf{w}} \text{NLL}$ and $\nabla_{\mathbf{w}}^2 \text{NLL}$.

**Solution:**
Here $\mu = e^{\ln 4} = 4$, and for Poisson $\text{Var}(y \mid \mathbf{x}) = \mu = 4$:
- $\nabla_{\mathbf{w}} \text{NLL} = (\mu - y)\mathbf{x} = (4 - 7)[1, 2]^T = [-3, -6]^T$.
- $\nabla_{\mathbf{w}}^2 \text{NLL} = \mu \mathbf{x}\mathbf{x}^T = 4 \begin{bmatrix} 1 & 2 \\ 2 & 4 \end{bmatrix} = \begin{bmatrix} 4 & 8 \\ 8 & 16 \end{bmatrix} \succeq 0$.

### Numerical 2: Transformer MHA Parameter Count
A Transformer block has $d_{\text{model}} = 768$, $H = 12$ heads, and an FFN expanding $768 \to 3072 \to 768$ (no biases). Compute MHA + FFN parameters per layer.

**Solution:**
- **MHA:** $4 d_{\text{model}}^2 = 4 \times 768^2 = 4 \times 589{,}824 = 2{,}359{,}296$.
- **FFN:** $2 \times (768 \times 3072) = 2 \times 2{,}359{,}296 = 4{,}718{,}592$.
- **Total per block:** $\mathbf{7{,}077{,}888}$ parameters ($\approx 7.08\text{M}$).

---

## 5. Common Pitfalls & Summary Checklist

- **Pitfall 1 — Missing Causal Mask in Autoregressive Decoders:** Without $M_{ij} = -\infty$ for $j > i$, token $i$ attends to future ground-truth tokens during training, yielding near-zero training loss and gibberish at test time.
- **Checklist:** [ ] Derive canonical GLM gradient & Hessian; [ ] Prove $\text{Var}(\mathbf{q}^T\mathbf{k}) = d_k$; [ ] Run [ch12_15_deep_nets_pytorch.py](ch12_15_deep_nets_pytorch.py).
