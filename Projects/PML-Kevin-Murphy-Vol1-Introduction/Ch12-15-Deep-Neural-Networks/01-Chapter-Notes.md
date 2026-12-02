# Chapters 12–15: Generalized Linear Models and Deep Neural Networks (MLPs, CNNs, RNNs, Transformers)

> **Book:** Kevin P. Murphy, *Probabilistic Machine Learning: An Introduction* (Vol. 1), Part III (Ch. 12–15)  
> **Companion Lab:** [ch12_15_deep_nets_pytorch.py](ch12_15_deep_nets_pytorch.py)

---

## 1. Key Intuition (Ch. 12–15)

Part III of Murphy Vol. 1 bridges classical GLMs to modern Deep Learning:
- **Ch. 12 (GLMs):** Unify Linear, Logistic, Softmax, and Poisson regression as **Exponential Family** outputs conditioned on linear predictors $\boldsymbol{\eta} = W\mathbf{x} + \mathbf{b}$.
- **Ch. 13 (MLPs):** Replace hand-crafted basis functions $\boldsymbol{\phi}(\mathbf{x})$ with **learned** compositions of nonlinear layers (with ReLU, GELU, He Init, BatchNorm/LayerNorm, ResNets).
- **Ch. 14 (CNNs):** Impose **translation equivariance** via local weight-shared kernels for 2D grids.
- **Ch. 15 (Sequence Models):** Contrast sequential hidden-state recurrence (**RNN/LSTM**) with parallel pairwise **Self-Attention & Transformers**.

---

## 2. Rigorous Mathematical Formulations

### 2.1 GLMs: Canonical Link & Unified Gradient (Ch. 12.2)
In a Generalized Linear Model, $p(y \mid \mathbf{x}) = h(y)\exp(\eta y - A(\eta))$ with **canonical link** $\eta = \mathbf{w}^T\mathbf{x}$. Because $A'(\eta) = \mathbb{E}[y \mid \mathbf{x}] \triangleq \mu$, differentiating the negative log-likelihood $\ell(\mathbf{w}) = -\sum_i (\eta_i y_i - A(\eta_i))$ yields the **universal GLM gradient**:
$$\nabla_{\mathbf{w}} \ell(\mathbf{w}) = \sum_{i=1}^N (\mu_i - y_i)\mathbf{x}_i$$
Whether Linear ($A(\eta) = \frac{1}{2}\eta^2$), Logistic ($A(\eta) = \ln(1+e^\eta)$), or Poisson ($A(\eta) = e^\eta$), the gradient is **always** $(\text{prediction} - \text{target})\mathbf{x}_i$!

### 2.2 Deep Networks: Backprop, ResNets, CNNs, and Attention (Ch. 13–15)
- **GELU Activation (Hendrycks & Gimpel, 2016):** $\text{GELU}(x) = x \, \Phi(x) \approx 0.5 x \big(1 + \tanh(\sqrt{2/\pi}(x + 0.044715 x^3))\big)$, smooth non-monotonic alternative to ReLU used in GPT/BERT/ViT.
- **Conv2d Output Shape:** $H_{\text{out}} = \lfloor \frac{H_{\text{in}} + 2P - D(K-1) - 1}{S} \rfloor + 1$.
- **Scaled Dot-Product Attention:** $\text{softmax}\big(\frac{QK^T}{\sqrt{d_k}} + M\big)V$, where $\frac{1}{\sqrt{d_k}}$ normalizes dot-product variance from $d_k$ back to $1$.

---

## 3. Worked Numericals

### Numerical 1: Poisson GLM Gradient
In a Poisson GLM, $y \mid \mathbf{x} \sim \text{Poisson}(\lambda = e^{\mathbf{w}^T\mathbf{x}})$. Given $\mathbf{x} = [1, 2]^T$, $\mathbf{w} = [0, 0]^T$, and observed count $y = 4$, compute $\nabla_{\mathbf{w}} \text{NLL}(\mathbf{w})$.

**Solution:**
$\eta = \mathbf{w}^T\mathbf{x} = 0 \implies \mu = \lambda = e^0 = 1$.
By the universal GLM gradient formula: $\nabla_{\mathbf{w}} \text{NLL} = (\mu - y)\mathbf{x} = (1 - 4)[1, 2]^T = [-3, -6]^T$.

---

## 4. Checklist
- [ ] Derive the universal GLM gradient $(\mu_i - y_i)\mathbf{x}_i$ from Exponential Family log-partition $A'(\eta) = \mu$.
- [ ] Run [ch12_15_deep_nets_pytorch.py](ch12_15_deep_nets_pytorch.py) to verify Poisson GLM gradients and Transformer self-attention shapes.
