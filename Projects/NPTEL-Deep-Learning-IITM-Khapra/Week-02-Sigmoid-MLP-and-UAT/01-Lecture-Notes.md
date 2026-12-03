# Week 02: Sigmoid Neuron, Multi-Layer Perceptrons, and Universal Approximation Theorem

> **Course:** Deep Learning (IIT Madras — Prof. Mitesh Khapra NPTEL Style)  
> **Prerequisites:** [Week 01: Perceptron & Boolean Geometry](../Week-01-Perceptron-and-Boolean-Geometry/01-Lecture-Notes.md)  
> **Companion Lab:** [week02_mlp_uat_pytorch.py](week02_mlp_uat_pytorch.py)

---

## 1. Intuition & Motivation (101 Story)

The Perceptron from Week 01 has a **step-function** output: jump abruptly from $0$ to $1$ at $\mathbf{w}^T\mathbf{x} + b = 0$.
Imagine trying to train a 10-layer network of step functions using calculus:
- Everywhere except at $z = 0$, the derivative of the step function is **zero**.
- At $z = 0$, the derivative is **infinite** (undefined).

A tiny nudge $\Delta w$ either changes nothing at all or flips a neuron violently from $0$ to $1$. We need a **smooth, differentiable** threshold function so that small changes in weights produce small, predictable changes in output. Replacing the hard step with the **logistic sigmoid** $\sigma(z) = \frac{1}{1 + e^{-z}}$ unlocks gradient-based learning.

Even more remarkably: once we stack just **one hidden layer** of sigmoid (or ReLU) neurons, how expressive does the network become? The **Universal Approximation Theorem (UAT)** proves that a single-hidden-layer MLP can approximate *any* continuous function on a compact domain to arbitrary precision!

---

## 2. Key Idea & Geometric Interpretation

### 2.1 Smooth Activation Functions
- **Sigmoid:** $\sigma(z) = \frac{1}{1 + e^{-z}} \in (0, 1)$. Smoothly interpolates between $0$ and $1$; derivative $\sigma'(z) = \sigma(z)(1 - \sigma(z))$ peaks at $0.25$ when $z=0$ and vanishes as $|z| \to \infty$.
- **Hyperbolic Tangent ($\tanh$):** $\tanh(z) = \frac{e^z - e^{-z}}{e^z + e^{-z}} = 2\sigma(2z) - 1 \in (-1, 1)$. Zero-centered (unlike sigmoid), derivative $1 - \tanh^2(z)$ peaks at $1.0$.
- **ReLU (Rectified Linear Unit):** $\text{ReLU}(z) = \max(0, z)$. Piecewise linear, non-saturating for $z > 0$ (derivative $= 1$), preventing vanishing gradients in deep nets.

### 2.2 Constructive Geometry of Universal Approximation (Cybenko, 1989; Hornik, 1991)
How can a sum of sigmoids $\sum_{j=1}^M \alpha_j \sigma(w_j x + b_j)$ build *any* continuous 1D curve $f(x)$ on $[0, 1]$?
1. **Steep Sigmoid $\to$ Step:** Make $w$ huge (e.g., $w = 1000$) and set $b = -w \cdot c$. Then $\sigma(w(x - c))$ is $0$ for $x < c$ and $1$ for $x > c$.
2. **Two Opposite Steps $\to$ Tower (Bump) Function:** Subtract a shifted step from an unshifted step:

$$
\tau_j(x) = \sigma\big(w(x - a_j)\big) - \sigma\big(w(x - b_j)\big)
$$

   This equals $\approx 1$ inside $[a_j, b_j]$ and $\approx 0$ outside!
3. **Weighted Sum of Towers $\to$ Riemann Approximation:** Multiply each tower $\tau_j(x)$ by height $h_j = f\big(\frac{a_j + b_j}{2}\big)$ and sum them up! Just like Riemann integration approximates any continuous curve with thin rectangles, an MLP with $2K$ hidden neurons builds $K$ rectangles to approximate $f(x)$ to error $< \epsilon$.

In $d$ dimensions, $2d$ hyperplanes bound a $d$-dimensional hypercube (tower), and summing them constructs any continuous $f : [0, 1]^d \to \mathbb{R}$.

---

## 3. Mathematical Formulation & Complete Derivations

### 3.1 Derivatives of Common Activations
**Sigmoid Derivative:**

$$
\sigma(z) = (1 + e^{-z})^{-1}
$$

$$
\frac{d\sigma}{dz} = -(1 + e^{-z})^{-2}(-e^{-z}) = \frac{e^{-z}}{(1 + e^{-z})^2} = \frac{1}{1 + e^{-z}} \cdot \frac{e^{-z}}{1 + e^{-z}} = \sigma(z)\big(1 - \sigma(z)\big)
$$

Since $\sigma(z) \in (0, 1)$, by AM-GM, $\sigma(z)(1 - \sigma(z)) \le \left(\frac{\sigma + (1-\sigma)}{2}\right)^2 = \mathbf{0.25}$! Multiplying $L$ such derivatives in an $L$-layer deep net shrinks gradients by at least $(0.25)^L$ (**vanishing gradient**).

**$\tanh$ Derivative:**

$$
\tanh(z) = \frac{\sinh(z)}{\cosh(z)} \implies \frac{d}{dz}\tanh(z) = \frac{\cosh^2(z) - \sinh^2(z)}{\cosh^2(z)} = 1 - \tanh^2(z)
$$

### 3.2 MLP Forward Equations & Representation Power
An $L$-layer MLP maps $\mathbf{h}^{(0)} = \mathbf{x} \in \mathbb{R}^{d_0}$ to $\hat{\mathbf{y}} \in \mathbb{R}^{d_L}$ via:

$$
\mathbf{a}^{(l)} = W^{(l)} \mathbf{h}^{(l-1)} + \mathbf{b}^{(l)}, \qquad \mathbf{h}^{(l)} = g^{(l)}\big(\mathbf{a}^{(l)}\big), \qquad l = 1, \dots, L
$$

**Why Nonlinearity is Mandatory:** If $g^{(l)}(z) = z$ (linear), then:

$$
\hat{\mathbf{y}} = W^{(L)} W^{(L-1)} \cdots W^{(1)} \mathbf{x} + \tilde{\mathbf{b}} = W_{\text{eff}} \mathbf{x} + \tilde{\mathbf{b}}
$$

Any depth of linear layers collapses to a **single affine transformation**!

### 3.3 Universal Approximation Theorem (Formal Statement)
**Theorem (Cybenko, 1989; Hornik, 1991):** Let $\sigma : \mathbb{R} \to \mathbb{R}$ be any continuous, non-constant, bounded (or non-polynomial, Leshno et al. 1993) activation function. Let $K \subset \mathbb{R}^d$ be compact, and let $f \in C(K)$ be any continuous function on $K$. For any $\epsilon > 0$, there exists an integer $M$ (hidden width), weights $\mathbf{w}_j \in \mathbb{R}^d$, biases $b_j \in \mathbb{R}$, and output weights $\alpha_j \in \mathbb{R}$ such that:

$$
F(\mathbf{x}) = \sum_{j=1}^M \alpha_j \, \sigma(\mathbf{w}_j^T \mathbf{x} + b_j) \quad \text{satisfies} \quad \sup_{\mathbf{x} \in K} |F(\mathbf{x}) - f(\mathbf{x})| < \epsilon
$$

**Why Deep Networks Instead of Width-1 Shallow Networks?**
UAT guarantees *existence*, not *efficiency*. In the worst case, a 1-hidden-layer network requires $M = O((1/\epsilon)^d)$ neurons (exponential in dimension $d$), whereas deep networks represent hierarchical/compositional functions (like parity or radial functions) with **exponentially fewer** parameters (Telgarsky, 2016; Eldan & Shamir, 2016).

---

## 4. Research Context & Landmark Papers

| Paper | Authors & Year | Key Contribution |
| :--- | :--- | :--- |
| **Approximation by Superpositions of a Sigmoidal Function** | Cybenko (1989) | Proved UAT for continuous sigmoidal activations on $[0, 1]^d$. |
| **Multilayer Feedforward Networks are Universal Approximators** | Hornik (1991) | Extended UAT to arbitrary bounded non-constant activations. |
| **Benefits of Depth in Neural Networks** | Telgarsky (2016) | Proved sawtooth functions with $O(k)$ deep layers require $\Omega(2^k)$ width in shallow nets. |

---

## 5. Worked Numericals

### Numerical 1: Constructive Tower Function with Sigmoid
Consider $F(x) = 3\big(\sigma(100(x - 2)) - \sigma(100(x - 5))\big)$. Evaluate $F(x)$ approximately at $x = 1, 3.5, 6$.

**Solution:**
- At $x = 1$: $100(1 - 2) = -100 \implies \sigma(-100) \approx 0$; $100(1 - 5) = -400 \implies \sigma(-400) \approx 0$. Thus $F(1) \approx 0$.
- At $x = 3.5$: $100(3.5 - 2) = +150 \implies \sigma(150) \approx 1$; $100(3.5 - 5) = -150 \implies \sigma(-150) \approx 0$. Thus $F(3.5) \approx 3(1 - 0) = 3$.
- At $x = 6$: $100(6 - 2) = +400 \implies \sigma(400) \approx 1$; $100(6 - 5) = +100 \implies \sigma(100) \approx 1$. Thus $F(6) \approx 3(1 - 1) = 0$.
This 2-neuron hidden layer builds a height-3 rectangular pulse on $[2, 5]$!

### Numerical 2: Maximum Gradient Attenuation in a Deep Sigmoid MLP
A 5-layer MLP uses sigmoid activations at all 4 hidden layers, with unit weights $w = 1$. What is the maximum possible value of $\prod_{l=1}^4 \sigma'(a^{(l)})$?

**Solution:**
Since $\max_z \sigma'(z) = \sigma(0)(1 - \sigma(0)) = 0.5 \times 0.5 = 0.25$:

$$
\prod_{l=1}^4 \sigma'(a^{(l)}) \le (0.25)^4 = \frac{1}{256} \approx 0.0039
$$

Over 99.6% of the gradient signal is attenuated purely by the sigmoid derivatives!

---

### Numerical 3: 2-Layer ReLU MLP Computing XOR

Verify that $f(x_1, x_2) = \text{ReLU}(x_1 + x_2) - 2\,\text{ReLU}(x_1 + x_2 - 1)$ computes $\text{XOR}(x_1, x_2)$ on $\{0, 1\}^2$.

**Solution:**
- $(0, 0)$: $\text{ReLU}(0) - 2\,\text{ReLU}(-1) = 0 - 0 = \mathbf{0}$.
- $(0, 1)$: $\text{ReLU}(1) - 2\,\text{ReLU}(0) = 1 - 0 = \mathbf{1}$.
- $(1, 0)$: $\text{ReLU}(1) - 2\,\text{ReLU}(0) = 1 - 0 = \mathbf{1}$.
- $(1, 1)$: $\text{ReLU}(2) - 2\,\text{ReLU}(1) = 2 - 2 = \mathbf{0}$.

### Numerical 4: $\tanh$ vs. Sigmoid Derivative at $z = 1.0$

Compute $\sigma'(1.0)$ and $\tanh'(1.0)$ given $\sigma(1.0) \approx 0.7311$ and $\tanh(1.0) \approx 0.7616$.

**Solution:**
- $\sigma'(1.0) = 0.7311(1 - 0.7311) = 0.7311 \times 0.2689 \approx \mathbf{0.1966}$.
- $\tanh'(1.0) = 1 - (0.7616)^2 = 1 - 0.5800 = \mathbf{0.4200}$.

---

## 6. Common Pitfalls & Summary Checklist

- **Pitfall 1 — UAT Does Not Guarantee Learnability:** UAT says weights *exist*; it does not guarantee gradient descent will find them or that the network will generalize without overfitting.
- **Pitfall 2 — Sigmoid Saturation:** Initializing weights too large pushes $|z|$ into the flat tails of $\sigma(z)$, killing gradients ($\sigma'(z) \approx 0$) from iteration 1.

**Checklist:**
- [ ] Derive $\sigma'(z) = \sigma(z)(1 - \sigma(z)) \le 0.25$ and $\tanh'(z) = 1 - \tanh^2(z) \le 1$.
- [ ] Explain the constructive proof of UAT using paired sigmoid towers.
- [ ] Run [week02_mlp_uat_pytorch.py](week02_mlp_uat_pytorch.py) to visualize UAT function fitting in PyTorch.
