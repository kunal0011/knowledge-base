# Week 02: Weekly Quiz & Detailed Solutions

> **Topic:** Sigmoid Neuron, MLPs, Activation Derivatives & Universal Approximation  
> **Instructions:** Solve all 6 questions before checking the solutions.

---

### Question 1
What is the maximum value of the derivative of the logistic sigmoid function $\sigma'(z) = \sigma(z)(1 - \sigma(z))$ for $z \in \mathbb{R}$, and at what value of $z$ does it occur?
- (A) $1.0$ at $z = 0$
- (B) $0.5$ at $z = 1$
- (C) $0.25$ at $z = 0$
- (D) $0.25$ at $z = \ln 2$

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(C)**

**Step-by-Step Explanation:**
Let $p = \sigma(z) \in (0, 1)$. Then $\sigma'(z) = p(1 - p) = p - p^2$. Taking the derivative w.r.t. $p$ and setting to $0$ gives $1 - 2p = 0 \implies p = 0.5$.
Since $\sigma(z) = \frac{1}{1 + e^{-z}} = 0.5 \iff e^{-z} = 1 \iff z = 0$, the maximum occurs at $z = 0$ with value $0.5(1 - 0.5) = 0.25$.

</details>

---

### Question 2
In the constructive proof of the Universal Approximation Theorem for 1D functions $f : [0, 1] \to \mathbb{R}$, how many **sigmoid** hidden neurons are needed to construct a single rectangular "tower" (bump) function on an interval $[a, b]$?
- (A) 1
- (B) 2
- (C) 3
- (D) $d$

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
A single 1D bump on $[a, b]$ is formed by subtracting two steep sigmoids: $\sigma(w(x - a)) - \sigma(w(x - b))$ with large $w > 0$. Thus each 1D rectangle requires **2** hidden neurons (or $2d$ hidden neurons for a $d$-dimensional hypercube).

</details>

---

### Question 3 (Numerical)
Evaluate $\tanh(0)$ and $\tanh'(0)$, as well as $\sigma(0)$ and $\sigma'(0)$. What is the ratio $\frac{\tanh'(0)}{\sigma'(0)}$?

<details>
<summary>Show Solution</summary>

**Correct Answer:** **`4`**

**Step-by-Step Explanation:**
- $\sigma(0) = \frac{1}{1 + e^0} = 0.5$, and $\sigma'(0) = 0.5(1 - 0.5) = 0.25$.
- $\tanh(0) = \frac{e^0 - e^0}{e^0 + e^0} = 0$, and $\tanh'(0) = 1 - \tanh^2(0) = 1.0$.
- Ratio: $\frac{1.0}{0.25} = 4$.

</details>

---

### Question 4 (Numerical)
A 3-layer network has input dimension $10$, hidden layer 1 with $32$ neurons, hidden layer 2 with $16$ neurons, and output layer with $4$ neurons (all layers include bias). How many total trainable parameters does this MLP have?

<details>
<summary>Show Solution</summary>

**Correct Answer:** **`948`**

**Step-by-Step Explanation:**
Each dense layer from $d_{\text{in}}$ to $d_{\text{out}}$ has $d_{\text{in}} \times d_{\text{out}} + d_{\text{out}}$ parameters (weights + biases):
1. Layer 1 ($10 \to 32$): $10 \times 32 + 32 = 320 + 32 = 352$
2. Layer 2 ($32 \to 16$): $32 \times 16 + 16 = 512 + 16 = 528$
3. Layer 3 ($16 \to 4$): $16 \times 4 + 4 = 64 + 4 = 68$
Total: $352 + 528 + 68 = 948$ parameters.

</details>

---

### Question 5
Suppose an MLP has 10 hidden layers of width 100 each, all using the **linear** activation $g(z) = 2z$. What class of functions can this 11-layer network represent?
- (A) Any continuous function by UAT
- (B) Only piecewise linear convex functions
- (C) Only affine functions $\mathbf{y} = W\mathbf{x} + \mathbf{b}$
- (D) Polynomials of degree 10

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(C)**

**Step-by-Step Explanation:**
Because composition of affine maps is still an affine map, scaling by $2$ at every layer simply multiplies the effective weight matrix by $2^{10}$, collapsing the entire 11-layer network to $\mathbf{y} = W_{\text{eff}}\mathbf{x} + \mathbf{b}_{\text{eff}}$. Nonlinearity is essential for UAT and depth expressivity.

</details>

---

### Question 6
According to Leshno et al. (1993), what is the **necessary and sufficient** condition for a continuous activation function $g : \mathbb{R} \to \mathbb{R}$ to make a 1-hidden-layer MLP a universal approximator on compact sets?
- (A) $g$ must be bounded between $0$ and $1$.
- (B) $g$ must be monotonically increasing.
- (C) $g$ must be non-polynomial.
- (D) $g$ must be infinitely differentiable ($C^\infty$).

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(C)**

**Step-by-Step Explanation:**
If $g$ is a polynomial of degree $k$, then any finite linear combination $\sum_j \alpha_j g(\mathbf{w}_j^T\mathbf{x} + b_j)$ is still a polynomial of degree at most $k$, which cannot approximate higher-degree polynomials or trigonometric functions arbitrarily well. Leshno et al. (1993) proved that for continuous activations, **non-polynomiality** is both necessary and sufficient (which is why unbounded, non-$C^\infty$ functions like ReLU are universal approximators!).

</details>
