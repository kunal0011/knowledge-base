# Week 03: Backpropagation, Vector-Jacobian Products, and Loss Functions

> **Course:** Deep Learning (IIT Madras — Prof. Mitesh Khapra NPTEL Style)  
> **Prerequisites:** [Week 02: Sigmoid MLP & UAT](../Week-02-Sigmoid-MLP-and-UAT/01-Lecture-Notes.md)  
> **Companion Lab:** [week03_backprop_pytorch.py](week03_backprop_pytorch.py)

---

## 1. Intuition & Motivation (101 Story)

How does a neural network with **100 million parameters** know how to adjust *each individual weight* to reduce the loss?
- **Naive Finite Differences:** Perturb weight $w_i$ by $\epsilon$ and re-run the forward pass to estimate $\frac{\mathcal{L}(w_i + \epsilon) - \mathcal{L}(w_i)}{\epsilon}$. For $P = 10^8$ parameters, that requires $10^8$ forward passes per gradient step—completely impossible!
- **Reverse-Mode Automatic Differentiation (Backpropagation):** Computes the exact gradient $\nabla_\theta \mathcal{L}$ for **all $10^8$ parameters simultaneously** in the cost of roughly **one** forward pass + **one** backward pass!

The secret is the **chain rule** applied backwards from the scalar loss $\mathcal{L} \in \mathbb{R}$, reusing intermediate sensitivities (Vector-Jacobian Products) instead of recomputing them.

---

## 2. Key Idea & Geometric Interpretation

### 2.1 Computational Graphs & Local Gradients
Every neural network is a Directed Acyclic Graph (DAG) of elementary operations. At any node $z = f(u, v)$:
- **Forward Pass:** Compute and cache intermediate activations $u, v, z$.
- **Backward Pass:** Receive the **upstream gradient** $\frac{\partial \mathcal{L}}{\partial z}$ from parents, multiply by the **local gradients** $\frac{\partial z}{\partial u}, \frac{\partial z}{\partial v}$, and send **downstream gradients** to children:

$$
\frac{\partial \mathcal{L}}{\partial u} = \frac{\partial \mathcal{L}}{\partial z} \cdot \frac{\partial z}{\partial u}, \qquad \frac{\partial \mathcal{L}}{\partial v} = \frac{\partial \mathcal{L}}{\partial z} \cdot \frac{\partial z}{\partial v}
$$

If a variable $u$ fans out to multiple branches $z_1, z_2$, the multivariable chain rule **sums** the incoming gradients: $\frac{\partial \mathcal{L}}{\partial u} = \sum_k \frac{\partial \mathcal{L}}{\partial z_k} \frac{\partial z_k}{\partial u}$.

### 2.2 Forward-Mode vs. Reverse-Mode AD
For a function $f : \mathbb{R}^P \to \mathbb{R}^K$:
- **Forward-mode** computes one *column* of the Jacobian per pass ($O(P)$ passes for $P$ inputs).
- **Reverse-mode (Backprop)** computes one *row* of the Jacobian per pass ($O(K)$ passes for $K$ outputs).
Since Deep Learning optimizes a **scalar** loss ($K = 1$) with millions of parameters ($P \gg 1$), reverse-mode AD needs **only 1 backward pass**!

---

## 3. Mathematical Formulation & Complete Derivations

### 3.1 Full Matrix Backpropagation for an $L$-Layer MLP
For layer $l \in \{1, \dots, L\}$:

$$
\mathbf{a}^{(l)} = W^{(l)} \mathbf{h}^{(l-1)} + \mathbf{b}^{(l)}, \qquad \mathbf{h}^{(l)} = g^{(l)}\big(\mathbf{a}^{(l)}\big)
$$

Define the **error signal (pre-activation gradient)** $\boldsymbol{\delta}^{(l)} \triangleq \frac{\partial \mathcal{L}}{\partial \mathbf{a}^{(l)}} \in \mathbb{R}^{d_l}$.

1. **Output layer ($l = L$):** $\boldsymbol{\delta}^{(L)} = \frac{\partial \mathcal{L}}{\partial \mathbf{a}^{(L)}}$.
   For **Softmax + Cross-Entropy**, let $\hat{y}_k = \frac{e^{a_k}}{\sum_j e^{a_j}}$ and $\mathcal{L} = -\sum_k y_k \log \hat{y}_k$ (where $\sum_k y_k = 1$). Let's derive $\frac{\partial \mathcal{L}}{\partial a_i}$ from scratch:

$$
\begin{aligned}
\mathcal{L} &= -\sum_k y_k \left(a_k - \log \sum_j e^{a_j}\right) = -\sum_k y_k a_k + \log \sum_j e^{a_j} \\
\frac{\partial \mathcal{L}}{\partial a_i} &= -y_i + \frac{e^{a_i}}{\sum_j e^{a_j}} = \hat{y}_i - y_i
\end{aligned}
$$

   **Cleanest identity in Deep Learning:** $\boldsymbol{\delta}^{(L)} = \hat{\mathbf{y}} - \mathbf{y}$! (Similarly, for Sigmoid + Binary Cross-Entropy, $\frac{\partial \mathcal{L}}{\partial a} = \hat{y} - y$.)

2. **Parameter Gradients at Layer $l$:**
   Since $a_i^{(l)} = \sum_j W_{ij}^{(l)} h_j^{(l-1)} + b_i^{(l)}$, we have $\frac{\partial a_i^{(l)}}{\partial W_{ij}^{(l)}} = h_j^{(l-1)}$ and $\frac{\partial a_i^{(l)}}{\partial b_i^{(l)}} = 1$:

$$
\frac{\partial \mathcal{L}}{\partial W^{(l)}} = \boldsymbol{\delta}^{(l)} \big(\mathbf{h}^{(l-1)}\big)^T, \qquad \frac{\partial \mathcal{L}}{\partial \mathbf{b}^{(l)}} = \boldsymbol{\delta}^{(l)}
$$

   *(For a mini-batch of $B$ rows $H^{(l-1)} \in \mathbb{R}^{B \times d_{l-1}}$ and $\Delta^{(l)} \in \mathbb{R}^{B \times d_l}$: $\nabla_{W^{(l)}} \mathcal{L} = (\Delta^{(l)})^T H^{(l-1)}$.)*

3. **Propagating $\boldsymbol{\delta}^{(l)}$ to Layer $l-1$:**
   First pass through the weight matrix to get $\frac{\partial \mathcal{L}}{\partial \mathbf{h}^{(l-1)}} = (W^{(l)})^T \boldsymbol{\delta}^{(l)}$. Then pass through the elementwise activation $h_j^{(l-1)} = g^{(l-1)}(a_j^{(l-1)})$:

$$
\boldsymbol{\delta}^{(l-1)} = \Big((W^{(l)})^T \boldsymbol{\delta}^{(l)}\Big) \odot {g^{(l-1)}}'\big(\mathbf{a}^{(l-1)}\big)
$$

### 3.2 Loss Functions & Maximum Likelihood Derivation
- **MSE Loss (Gaussian Noise Assumption):** If $y = f_\theta(\mathbf{x}) + \epsilon$ with $\epsilon \sim \mathcal{N}(0, \sigma^2)$, maximizing $\log p(y \mid \mathbf{x}; \theta)$ yields minimizing $\frac{1}{2}\|y - f_\theta(\mathbf{x})\|_2^2$.
  **Why NOT MSE for Classification?** With sigmoid $\hat{y} = \sigma(a)$ and $\mathcal{L}_{\text{MSE}} = \frac{1}{2}(\hat{y} - y)^2$, the gradient is $(\hat{y} - y)\sigma(a)(1 - \sigma(a))$. When the network is confidently wrong ($\hat{y} \approx 0, y = 1$), $\sigma(a)(1-\sigma(a)) \approx 0$, causing learning to stall! Cross-Entropy cancels the $\sigma'(a)$ factor, leaving $\hat{y} - y = -1$ (maximum gradient!).
- **Cross-Entropy & KL Divergence:**

$$
H(y, \hat{y}) = -\sum_k y_k \log \hat{y}_k = \underbrace{-\sum_k y_k \log y_k}_{H(y) \text{ (constant)}} + D_{\text{KL}}(y \| \hat{y})
$$

  Minimizing Cross-Entropy is equivalent to minimizing KL divergence from the true label distribution $y$ to $\hat{y}$.

---

## 4. Research Context & Landmark Papers

| Paper | Authors & Year | Key Contribution |
| :--- | :--- | :--- |
| **Learning Representations by Back-Propagating Errors** | Rumelhart, Hinton & Williams (1986) | Popularized backpropagation for training multi-layer neural networks. |
| **Automatic Differentiation in Machine Learning** | Baydin et al. (2018) | Survey formalizing forward-mode vs. reverse-mode AD and VJPs. |

---

## 5. Worked Numericals

### Numerical 1: Hand-Tracing a 2-Layer MLP Backward Pass
Consider a scalar network: $a_1 = w_1 x + b_1$, $h_1 = \text{ReLU}(a_1)$, $a_2 = w_2 h_1$, $\hat{y} = \sigma(a_2)$, and BCE loss $\mathcal{L} = -\big(y\ln\hat{y} + (1-y)\ln(1-\hat{y})\big)$.
Given $x = 2$, $y = 1$, $w_1 = 1$, $b_1 = -1$, $w_2 = 0$:
1. **Forward:**
   - $a_1 = 1(2) - 1 = 1 \implies h_1 = \text{ReLU}(1) = 1$
   - $a_2 = 0(1) = 0 \implies \hat{y} = \sigma(0) = 0.5$
   - $\mathcal{L} = -\ln(0.5) \approx 0.6931$
2. **Backward:**
   - $\delta_2 = \frac{\partial \mathcal{L}}{\partial a_2} = \hat{y} - y = 0.5 - 1 = -0.5$
   - $\frac{\partial \mathcal{L}}{\partial w_2} = \delta_2 \cdot h_1 = -0.5 \times 1 = -0.5$
   - $\frac{\partial \mathcal{L}}{\partial h_1} = \delta_2 \cdot w_2 = -0.5 \times 0 = 0$
   - $\delta_1 = \frac{\partial \mathcal{L}}{\partial h_1} \cdot \text{ReLU}'(a_1) = 0 \times 1 = 0 \implies \frac{\partial \mathcal{L}}{\partial w_1} = 0, \frac{\partial \mathcal{L}}{\partial b_1} = 0$.

### Numerical 2: Softmax + Cross-Entropy Gradient
A 3-class classifier outputs logits $\mathbf{a} = [2.0, 1.0, 0.0]^T$ for true one-hot label $\mathbf{y} = [0, 1, 0]^T$. Compute $\frac{\partial \mathcal{L}}{\partial \mathbf{a}}$.

**Solution:**
1. $e^2 \approx 7.3891, e^1 \approx 2.7183, e^0 = 1.0000$. Sum $= 11.1074$.
2. $\hat{\mathbf{y}} \approx [0.6652, 0.2447, 0.0900]^T$.
3. $\frac{\partial \mathcal{L}}{\partial \mathbf{a}} = \hat{\mathbf{y}} - \mathbf{y} = [0.6652, -0.7553, 0.0900]^T$.

---

### Numerical 3: MSE vs. Cross-Entropy Gradient Magnitude Under Saturation

A sigmoid neuron has $a = -4.0$, so $\hat{y} = \sigma(-4.0) \approx 0.0180$, while true label is $y = 1$. Compare $\frac{\partial \mathcal{L}_{\text{MSE}}}{\partial a}$ (with $\mathcal{L}_{\text{MSE}} = \frac{1}{2}(\hat{y}-y)^2$) vs. $\frac{\partial \mathcal{L}_{\text{BCE}}}{\partial a}$.

**Solution:**
- $\sigma'(-4.0) = 0.0180(1 - 0.0180) \approx 0.0177$.
- **MSE gradient:** $(\hat{y} - y)\sigma'(-4.0) = (-0.9820)(0.0177) \approx \mathbf{-0.0174}$ (tiny—stalls!).
- **BCE gradient:** $\hat{y} - y = 0.0180 - 1 = \mathbf{-0.9820}$ ($56\times$ stronger!).

### Numerical 4: Log-Sum-Exp Numerical Stability Trick

Compute $\log(e^{1000} + e^{1002})$ safely without overflow.

**Solution:**
Factor out $m = \max(1000, 1002) = 1002$:

$$
1002 + \ln\big(e^{1000 - 1002} + e^{1002 - 1002}\big) = 1002 + \ln(e^{-2} + 1) \approx 1002 + \ln(1.1353) \approx \mathbf{1002.1269}
$$

---

## 6. Common Pitfalls & Summary Checklist

- **Pitfall 1 — Numerical Overflow in Softmax:** Computing $e^{a_k}$ directly overflows float32 for $a_k > 88$. Always use the **Log-Sum-Exp shift trick**: subtract $m = \max_j a_j$ before exponentiating, since $\text{softmax}(\mathbf{a}) = \text{softmax}(\mathbf{a} - m)$.
- **Pitfall 2 — Dying ReLU:** If $a_i < 0$ for all training examples, $\text{ReLU}'(a_i) = 0$ kills the gradient permanently, so the neuron never updates again.

**Checklist:**
- [ ] Derive $\frac{\partial \mathcal{L}}{\partial \mathbf{a}^{(L)}} = \hat{\mathbf{y}} - \mathbf{y}$ for Softmax + Cross-Entropy.
- [ ] Explain why reverse-mode AD is $O(1)$ backward passes vs. $O(P)$ for forward-mode / finite differences.
- [ ] Run [week03_backprop_pytorch.py](week03_backprop_pytorch.py) to compare manual backprop against `torch.autograd`.
