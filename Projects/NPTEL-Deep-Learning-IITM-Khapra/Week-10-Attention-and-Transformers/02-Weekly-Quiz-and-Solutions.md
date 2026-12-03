# Week 10: Weekly Quiz & Detailed Solutions

> **Topic:** Attention, Scaled Dot-Product, Multi-Head Attention, Positional Encodings  
> **Instructions:** Solve all 6 questions before expanding the solutions.

---

### Question 1
In Scaled Dot-Product Attention $\text{softmax}\big(\frac{QK^T}{\sqrt{d_k}}\big)V$, why do we divide by $\sqrt{d_k}$?
- (A) To reduce the time complexity from $O(T^2 d_k)$ to $O(T d_k)$.
- (B) Because if entries of $\mathbf{q}, \mathbf{k}$ have mean $0$ and variance $1$, their dot product $\mathbf{q}^T\mathbf{k}$ has variance $d_k$, which pushes Softmax into saturated regions with vanishing gradients unless scaled by $\frac{1}{\sqrt{d_k}}$.
- (C) To make the attention matrix symmetric.
- (D) To enforce causal masking.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
For i.i.d. unit-variance components, $\text{Var}\big(\sum_{i=1}^{d_k} q_i k_i\big) = d_k$. Dividing by $\sqrt{d_k}$ divides the variance by $(\sqrt{d_k})^2 = d_k$, restoring unit variance and keeping Softmax gradients healthy.

</details>

---

### Question 2
In a **Causal (Autoregressive) Self-Attention** layer for a sequence of length $T$, what mask value is added to $(QK^T)_{i,j}$ for future positions $j > i$ *before* applying Softmax?
- (A) $0$
- (B) $+1$
- (C) $-\infty$ (e.g., `-1e9` in float32)
- (D) $-1$

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(C)**

**Step-by-Step Explanation:**
Because $\text{softmax}(z)_j = \frac{e^{z_j}}{\sum_m e^{z_m}}$, setting $z_j = -\infty$ gives $e^{-\infty} = 0$, guaranteeing strictly zero attention weight on future tokens $j > i$ so token $i$ cannot cheat by looking ahead.

</details>

---

### Question 3 (Numerical)
A Multi-Head Self-Attention layer has $d_{\text{model}} = 512$ and $H = 8$ heads (no biases). What is the head dimension $d_k$, and how many total trainable parameters are in $W^Q, W^K, W^V, W^O$ combined?

<details>
<summary>Show Solution</summary>

**Correct Answer:** **$d_k = 64$, total parameters = `1,048,576`**

**Step-by-Step Explanation:**
- Head dimension: $d_k = \frac{d_{\text{model}}}{H} = \frac{512}{8} = 64$.
- Each of $W^Q, W^K, W^V, W^O$ has size $512 \times 512 = 262,144$ parameters (concatenating 8 heads of $512 \times 64$ equals $512 \times 512$).
- Total: $4 \times 512^2 = 4 \times 262,144 = 1,048,576$ parameters.

</details>

---

### Question 4 (Numerical)
In Scaled Dot-Product Attention with $d_k = 9$, a query attends to two keys whose unscaled dot products are $\mathbf{q}^T \mathbf{k}_1 = 6.0$ and $\mathbf{q}^T \mathbf{k}_2 = 3.0$. The corresponding values are $v_1 = 10$ and $v_2 = 2$. Compute the attention weight $\alpha_1$ and output scalar. *(Round to 4 decimal places.)*

<details>
<summary>Show Solution</summary>

**Correct Answer:** **$\alpha_1 \approx 0.7311$, output $\approx 7.8485$**

**Step-by-Step Explanation:**
1. Scale by $\sqrt{d_k} = \sqrt{9} = 3$:

$$
s_1 = \frac{6.0}{3} = 2.0, \qquad s_2 = \frac{3.0}{3} = 1.0
$$

2. Softmax:

$$
\alpha_1 = \frac{e^2}{e^2 + e^1} = \frac{e}{e + 1} = \frac{1}{1 + e^{-1}} \approx 0.7311, \qquad \alpha_2 = 1 - 0.7311 = 0.2689
$$

3. Weighted value:

$$
\text{Out} = 0.7311(10) + 0.2689(2) = 7.3110 + 0.5378 = 7.8488 \quad (\text{exact: } \approx 7.8485)
$$

</details>

---

### Question 5
What is the computational complexity per layer of **Self-Attention** vs. **RNN** for sequence length $T$ and hidden dimension $d$?
- (A) Self-Attention: $O(T d^2)$; RNN: $O(T^2 d)$
- (B) Self-Attention: $O(T^2 d)$; RNN: $O(T d^2)$
- (C) Both are $O(T d)$
- (D) Both are $O(T^3)$

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
Self-Attention computes $Q K^T$ where $Q, K \in \mathbb{R}^{T \times d}$, costing $O(T^2 d)$ FLOPs (quadratic in sequence length $T$), while an RNN performs a $d \times d$ matrix-vector multiply at each of the $T$ steps, costing $O(T d^2)$. When $T < d$ (typical for many NLP tasks), Self-Attention is even *cheaper* in FLOPs while also being $O(1)$ sequential depth!

</details>

---

### Question 6
Why are **Positional Encodings** mandatory in a Transformer encoder?
- (A) Because Softmax cannot run without positional bias.
- (B) Because Self-Attention without positional information is **permutation equivariant**—it treats the input sequence as an unordered bag of tokens.
- (C) Because Transformers cannot use LayerNorm without positional encodings.
- (D) To reduce the quadratic $O(T^2)$ memory cost.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
If you permute the rows of $X$ by a permutation matrix $P$, then $Q = PXW^Q, K = PXW^K, V = PXW^V$, so $\text{Attention}(PX) = P\,\text{Attention}(X)$. Without positional encodings, *"dog bites man"* and *"man bites dog"* produce identical representations for every word!

</details>
