# Week 03: Weekly Quiz & Detailed Solutions

> **Topic:** Backpropagation, Vector-Jacobian Products, Softmax & Cross-Entropy  
> **Instructions:** Solve all 6 questions before checking the solutions.

---

### Question 1
For a neural network with $P = 10^7$ parameters and a scalar loss $\mathcal{L} \in \mathbb{R}$, how many passes are needed to compute the exact gradient $\nabla_\theta \mathcal{L}$ using **reverse-mode AD (backpropagation)** vs. **forward-mode AD**?
- (A) Reverse: $10^7$ passes; Forward: $1$ pass
- (B) Reverse: $1$ backward pass; Forward: $10^7$ forward passes
- (C) Reverse: $10^7$ passes; Forward: $10^7$ passes
- (D) Reverse: $1$ pass; Forward: $1$ pass

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
For $f : \mathbb{R}^P \to \mathbb{R}^K$, forward-mode AD computes one column of the $K \times P$ Jacobian per pass ($P$ passes total), whereas reverse-mode AD computes one row per pass ($K$ passes total). Since $K = 1$ (scalar loss) and $P = 10^7$, reverse-mode requires only **1** backward pass.

</details>

---

### Question 2
Why is **Cross-Entropy** preferred over **Mean Squared Error (MSE)** for training a sigmoid output neuron on binary classification?
- (A) MSE is not differentiable.
- (B) With MSE, the gradient $(\hat{y} - y)\sigma(a)(1-\sigma(a))$ vanishes when the sigmoid saturates, even if the prediction is completely wrong; Cross-Entropy cancels $\sigma'(a)$ to leave $\hat{y} - y$.
- (C) Cross-Entropy guarantees a convex loss surface with respect to all hidden-layer weights.
- (D) MSE cannot output probabilities in $(0, 1)$.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
When $\hat{y} = \sigma(a) \approx 0.0001$ and $y = 1$, MSE gives gradient $\approx (-1)(0.0001) = -0.0001$ (tiny!), so learning stalls. With Binary Cross-Entropy $\mathcal{L} = -y\ln\hat{y} - (1-y)\ln(1-\hat{y})$, $\frac{\partial \mathcal{L}}{\partial a} = \hat{y} - y \approx -1$ (large!), providing strong corrective gradients. (C) is false because deep nets are non-convex regardless of the loss.

</details>

---

### Question 3 (Numerical)
Consider the computation $z = (x_1 \cdot x_2) + \sin(x_1)$ evaluated at $x_1 = 0$, $x_2 = 3$, with scalar loss $\mathcal{L} = z^2$. Using backpropagation, compute $\frac{\partial \mathcal{L}}{\partial x_1}$ and $\frac{\partial \mathcal{L}}{\partial x_2}$.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **$\frac{\partial \mathcal{L}}{\partial x_1} = 0$, $\frac{\partial \mathcal{L}}{\partial x_2} = 0$**

**Step-by-Step Explanation:**
1. **Forward pass:**
   - $u = x_1 x_2 = 0 \times 3 = 0$
   - $v = \sin(x_1) = \sin(0) = 0$
   - $z = u + v = 0$, $\mathcal{L} = z^2 = 0$.
2. **Backward pass:**
   - $\frac{\partial \mathcal{L}}{\partial z} = 2z = 0$.
   - Because $\frac{\partial \mathcal{L}}{\partial z} = 0$, both $\frac{\partial \mathcal{L}}{\partial u} = 0$ and $\frac{\partial \mathcal{L}}{\partial v} = 0$.
   - $\frac{\partial \mathcal{L}}{\partial x_1} = 0 \cdot x_2 + 0 \cdot \cos(x_1) = 0$, and $\frac{\partial \mathcal{L}}{\partial x_2} = 0 \cdot x_1 = 0$.

</details>

---

### Question 4 (Numerical)
Suppose $z = x_1 x_2 + x_1^2$ at $(x_1, x_2) = (2, 3)$, and $\mathcal{L} = \frac{1}{2}z^2$. Compute $\frac{\partial \mathcal{L}}{\partial x_1}$ via the computational graph (remembering to sum fan-out branches!).

<details>
<summary>Show Solution</summary>

**Correct Answer:** **`70`**

**Step-by-Step Explanation:**
1. **Forward pass:** $u = x_1 x_2 = 6$, $v = x_1^2 = 4$, $z = u + v = 10$, $\mathcal{L} = 50$.
2. **Backward pass:**
   - $\frac{\partial \mathcal{L}}{\partial z} = z = 10$.
   - $\frac{\partial \mathcal{L}}{\partial u} = 10$, $\frac{\partial \mathcal{L}}{\partial v} = 10$.
   - $x_1$ feeds into both $u$ and $v$:

$$
\frac{\partial \mathcal{L}}{\partial x_1} = \frac{\partial \mathcal{L}}{\partial u} \frac{\partial u}{\partial x_1} + \frac{\partial \mathcal{L}}{\partial v} \frac{\partial v}{\partial x_1} = 10(x_2) + 10(2x_1) = 10(3) + 10(4) = 30 + 40 = 70
$$

</details>

---

### Question 5 (Numerical)
A layer has $\mathbf{h}^{(l-1)} = [2.0, -1.0, 0.5]^T$ and error signal $\boldsymbol{\delta}^{(l)} = \frac{\partial \mathcal{L}}{\partial \mathbf{a}^{(l)}} = [0.4, -0.5]^T$. What is the $(1, 2)$-entry (row 1, col 2, 1-indexed) of $\frac{\partial \mathcal{L}}{\partial W^{(l)}}$?

<details>
<summary>Show Solution</summary>

**Correct Answer:** **`-0.4`**

**Step-by-Step Explanation:**
Using $\frac{\partial \mathcal{L}}{\partial W^{(l)}} = \boldsymbol{\delta}^{(l)} (\mathbf{h}^{(l-1)})^T$:

$$
\left(\frac{\partial \mathcal{L}}{\partial W^{(l)}}\right)_{1,2} = \delta^{(l)}_1 \cdot h^{(l-1)}_2 = 0.4 \times (-1.0) = -0.4
$$

</details>

---

### Question 6
In PyTorch, what happens if you forget to call `optimizer.zero_grad()` before `loss.backward()` in a training loop?
- (A) PyTorch throws a `RuntimeError`.
- (B) Gradients are overwritten with the new batch's gradients automatically.
- (C) New gradients are **accumulated (added)** onto the existing `.grad` buffers from previous batches.
- (D) The weights are frozen and no gradients are computed.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(C)**

**Step-by-Step Explanation:**
PyTorch accumulates gradients by default (`p.grad += new_grad`), which is useful for gradient accumulation across micro-batches or RNNs/shared weights, but causes corrupted updates in standard mini-batch SGD if `optimizer.zero_grad()` is omitted.

</details>
