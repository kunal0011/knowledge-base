# Chapters 5–8: MLPs, Backpropagation, Optimization & Regularization

| Field | Details |
|---|---|
| **Module** | [Deep Learning — Bishop & Bishop (2024)](../README.md) |
| **Book Chapters** | Chapters 5–8 |
| **Prerequisites** | [Ch 01–04 Foundations & Linear Models](../Ch01-04-Deep-Learning-Foundations-and-Linear/01-Chapter-Notes.md) |
| **Companion Lab** | [ch05_08_mlp_backprop.py](ch05_08_mlp_backprop.py) |
| **Solved Numericals** | [02-Solved-Numericals.md](02-Solved-Numericals.md) |
| **Key Concepts** | Universal Approximation, Backpropagation, Momentum, Adam, Dropout, BatchNorm/LayerNorm |

---

## 1. Chapter Overview & Visual Architecture

Chapters 5–8 move from fixed hand-crafted basis functions $\mathbf{\phi}(\mathbf{x})$ to **Multilayer Perceptrons (MLPs)** that learn hierarchical representations end-to-end. We derive reverse-mode automatic differentiation (backpropagation), analyze adaptive gradient optimizers (Momentum, Adam), and introduce architectural regularizers (Dropout, BatchNorm, LayerNorm) that keep deep networks trainable.

```mermaid
flowchart LR
    Z0["Input x = z^(0)"] --> A1["Affine: a^(1) = W^(1)z^(0) + b^(1)"]
    A1 --> Z1["Nonlinearity: z^(1) = h(a^(1))"]
    Z1 --> AL["Output Head: a^(L) -> Loss E"]
    AL -- "delta^(L) = dE/da^(L)" --> B1["Backprop: delta^(l) = (W^(l+1)^T delta^(l+1)) * h'(a^(l))"]
    B1 --> G["Gradients dE/dW^(l), dE/db^(l)"]
    G --> Opt["Adam / Momentum Update"]
```

---

## 2. Beginner Intuition: Deep Networks as Composed Feature Maps

A linear model relies on hand-crafted features $\mathbf{\phi}(\mathbf{x})$. A **Multilayer Perceptron (MLP)** learns those features automatically by stacking affine transformations and elementwise nonlinearities:

$$
\mathbf{z}^{(l)} = h\big(\mathbf{W}^{(l)} \mathbf{z}^{(l-1)} + \mathbf{b}^{(l)}\big).
$$

Without a nonlinearity $h(\cdot)$, stacking linear layers collapses into a single matrix $\mathbf{W}^{(L)}\cdots \mathbf{W}^{(1)}$. With $h(\cdot)$ (ReLU, GELU, $\tanh$), an MLP is a **universal approximator** of continuous functions on compact sets, while depth enables exponentially more efficient representations than a single wide hidden layer.

---

## 3. Core Mathematics & Derivations

For layer $l \in \{1, \dots, L\}$ with input $\mathbf{z}^{(l-1)} \in \mathbb{R}^{d_{l-1}}$, weight matrix $\mathbf{W}^{(l)} \in \mathbb{R}^{d_l \times d_{l-1}}$, and bias $\mathbf{b}^{(l)} \in \mathbb{R}^{d_l}$:

$$
\mathbf{a}^{(l)} = \mathbf{W}^{(l)} \mathbf{z}^{(l-1)} + \mathbf{b}^{(l)} \in \mathbb{R}^{d_l}, \qquad \mathbf{z}^{(l)} = h(\mathbf{a}^{(l)}) \in \mathbb{R}^{d_l}.
$$

### 3.1 Forward & Backward Pass (Backpropagation)
Define the **error signal** $\mathbf{\delta}^{(l)} = \frac{\partial E}{\partial \mathbf{a}^{(l)}} \in \mathbb{R}^{d_l}$:
1. **Output layer:** $\mathbf{\delta}^{(L)} = \frac{\partial E}{\partial \mathbf{a}^{(L)}}$ (e.g., $\mathbf{y} - \mathbf{t}$ for MSE or softmax + cross-entropy).
2. **Backpropagate error:**

$$
\mathbf{\delta}^{(l)} = \big((\mathbf{W}^{(l+1)})^\top \mathbf{\delta}^{(l+1)}\big) \odot h'(\mathbf{a}^{(l)}).
$$

3. **Parameter gradients:**

$$
\frac{\partial E}{\partial \mathbf{W}^{(l)}} = \mathbf{\delta}^{(l)} (\mathbf{z}^{(l-1)})^\top \in \mathbb{R}^{d_l \times d_{l-1}}, \qquad \frac{\partial E}{\partial \mathbf{b}^{(l)}} = \mathbf{\delta}^{(l)} \in \mathbb{R}^{d_l}.
$$

### 3.2 Optimization: Momentum & Adam
Let $\mathbf{g}_t = \nabla_{\mathbf{w}} E(\mathbf{w}_t)$ be the gradient at step $t$, $\eta > 0$ the learning rate (step size), $\beta_1, \beta_2 \in [0, 1)$ the exponential decay rates for the first and second moments, and $\epsilon > 0$ a small stability constant.
- **SGD with Momentum:** $\mathbf{v}_t = \mu \mathbf{v}_{t-1} - \eta \mathbf{g}_t$, $\mathbf{w}_{t+1} = \mathbf{w}_t + \mathbf{v}_t$.
- **Adam (Adaptive Moment Estimation):**

$$
\mathbf{m}_t = \beta_1 \mathbf{m}_{t-1} + (1-\beta_1)\mathbf{g}_t, \quad \mathbf{v}_t = \beta_2 \mathbf{v}_{t-1} + (1-\beta_2)\mathbf{g}_t^2,
$$

$$
\hat{\mathbf{m}}_t = \frac{\mathbf{m}_t}{1-\beta_1^t}, \quad \hat{\mathbf{v}}_t = \frac{\mathbf{v}_t}{1-\beta_2^t}, \quad \mathbf{w}_{t+1} = \mathbf{w}_t - \eta \frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t} + \epsilon}.
$$

### 3.3 Regularization & Normalization
- **Inverted Dropout:** During training, mask activations with $r_i \sim \text{Bernoulli}(p)$ and scale by $1/p$ so $\mathbb{E}[r_i z_i / p] = z_i$ at test time without rescaling.
- **BatchNorm / LayerNorm:** Normalize activations across the batch (BatchNorm) or feature dimension (LayerNorm) to zero mean and unit variance, then apply learnable scale $\gamma$ and shift $\beta$ to preserve expressive power and stabilize gradients.

### 3.4 Step-by-Step "Trivial" Details Explained
1. **Why is $\frac{\partial E}{\partial W_{ij}^{(l)}} = \delta_i^{(l)} z_j^{(l-1)}$?**
   Because $a_i^{(l)} = \sum_k W_{ik}^{(l)} z_k^{(l-1)} + b_i^{(l)}$. Changing $W_{ij}^{(l)}$ affects *only* $a_i^{(l)}$, with partial derivative $\frac{\partial a_i^{(l)}}{\partial W_{ij}^{(l)}} = z_j^{(l-1)}$. By the chain rule, $\frac{\partial E}{\partial W_{ij}^{(l)}} = \frac{\partial E}{\partial a_i^{(l)}} \frac{\partial a_i^{(l)}}{\partial W_{ij}^{(l)}} = \delta_i^{(l)} z_j^{(l-1)}$.
2. **Why does Adam divide by $1 - \beta_1^t$?**
   At $t=1$ with $\mathbf{m}_0 = \mathbf{0}$ and $\beta_1 = 0.9$, $\mathbf{m}_1 = 0.1 \mathbf{g}_1$ is $10\times$ too small. Dividing by $1 - 0.9^1 = 0.1$ gives $\hat{\mathbf{m}}_1 = \mathbf{g}_1$, removing initialization bias.
3. **Why use He/Kaiming initialization $\text{Var}(W) = \frac{2}{n_{\text{in}}}$ for ReLU?**
   ReLU zeroes out half the activations (assuming symmetric pre-activations), cutting variance by $1/2$. Setting $\text{Var}(W) = \frac{2}{n_{\text{in}}}$ keeps $\text{Var}(z^{(l)}) \approx \text{Var}(z^{(l-1)})$ across deep layers.

---

## 4. Algorithms, Failure Modes & Edge Cases

### Finite-Difference Gradient Checking
Before trusting a custom backward pass, compare analytic gradients against central finite differences:

$$
\frac{\partial E}{\partial w_i} \approx \frac{E(\mathbf{w} + \varepsilon \mathbf{e}_i) - E(\mathbf{w} - \varepsilon \mathbf{e}_i)}{2\varepsilon}, \qquad \varepsilon \approx 10^{-5}.
$$

### Common Failure Modes
- **Dying ReLU:** Large negative biases or high learning rates push pre-activations $a_i^{(l)} < 0$ for all inputs, yielding $h'(a_i^{(l)}) = 0$ permanently. Mitigate with He initialization, LeakyReLU/GELU, or gradient clipping.
- **Vanishing / Exploding Gradients:** Repeatedly multiplying by $(\mathbf{W}^{(l+1)})^\top \text{diag}(h'(\mathbf{a}^{(l)}))$ scales gradients exponentially with depth if singular values deviate from $1$.
- **BatchNorm Train/Eval Mismatch:** BatchNorm relies on running mean/variance at test time and fails on small batch sizes ($B \le 4$) or variable-length sequences; prefer **LayerNorm** for Transformers and sequence models.
- **Decoupled Weight Decay (AdamW):** Adding L2 penalty directly to $\mathbf{g}_t$ in Adam scales decay inversely with $\sqrt{\hat{\mathbf{v}}_t}$; AdamW applies weight decay directly to $\mathbf{w}_t$ instead.

---

## 5. Lab & Companion Walkthrough

- **Solved Numericals ([02-Solved-Numericals.md](02-Solved-Numericals.md)):** Hand-traces (1) forward and backward passes on a 1-2-1 ReLU MLP, (2) a full bias-corrected Adam update step, and (3) LayerNorm on a single feature vector.
- **Python Verification Lab ([ch05_08_mlp_backprop.py](ch05_08_mlp_backprop.py)):** Computes analytic gradients `gW1` and cross-checks them against finite differences (`FD gW1[0]`), verifies Adam step 1 `dw`, and checks LayerNorm zero-mean/unit-variance output.

---

## 6. Summary & Key Takeaways

- **Depth requires nonlinearity:** Without $h(\cdot)$, an $L$-layer MLP collapses to a single linear map.
- **Backpropagation is local:** Each layer only needs its incoming error signal $\mathbf{\delta}^{(l+1)}$ and cached forward activations $\mathbf{z}^{(l-1)}, \mathbf{a}^{(l)}$.
- **Variance-preserving init & normalization:** He initialization ($\frac{2}{n_{\text{in}}}$) and LayerNorm/BatchNorm prevent activation and gradient collapse.
- **Adaptive optimizers need bias correction:** Adam's $1 - \beta^t$ denominators correct zero-initialization bias in early steps.

---
← [Previous: Ch 01–04 Foundations & Linear Models](../Ch01-04-Deep-Learning-Foundations-and-Linear/01-Chapter-Notes.md) | [Module Index](../README.md) | [Next: Ch 09–11 CNNs & Transformers →](../Ch09-11-CNNs-and-Transformers/01-Chapter-Notes.md)
