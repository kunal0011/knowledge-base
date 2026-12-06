# Week 02: MLPs, Activation Functions & Universal Approximation

> **Navigation:** [← Week 01](../Week-01-Foundations-Perceptron-and-Linear-Models/01-Lecture-Notes.md) | [Course Home](../README.md) | [Quiz & Solutions →](./02-Weekly-Quiz-and-Solutions.md) | [Python Lab →](./week02_mlp_activations.py)

## 1. Beginner Intuition
To solve non-linearly separable problems like **XOR**, we stack Perceptrons into a **Multilayer Perceptron (MLP)** with smooth or piecewise-linear **non-linear activations**. A 1-hidden-layer MLP with enough hidden neurons can approximate **any** continuous function on a bounded domain (**Universal Approximation Theorem**).

## 2. Core Mathematics

### 2.1 Common Activation Functions & Derivatives
1. **Sigmoid:** $\sigma(z) = \frac{1}{1+e^{-z}} \in (0, 1)$, $\sigma'(z) = \sigma(z)(1 - \sigma(z)) \le 0.25$ (causes vanishing gradients!).
2. **Tanh:** $\tanh(z) = \frac{e^z - e^{-z}}{e^z + e^{-z}} \in (-1, 1)$, $\tanh'(z) = 1 - \tanh^2(z)$ (zero-centered!).
3. **ReLU:** $\max(0, z)$, derivative $\mathbb{I}(z > 0)$ (no saturation for $z > 0$, but "dying ReLU" for $z < 0$).
4. **LeakyReLU / GELU:** $\max(\alpha z, z)$ ($\alpha \approx 0.01$) / $z \Phi(z)$ (prevents dead neurons).

### 2.2 Universal Approximation Theorem (Cybenko / Hornik)
A feedforward network with **a single hidden layer** containing a finite number of neurons and any non-polynomial continuous activation can approximate any continuous function $f: [0,1]^d \to \mathbb{R}$ to arbitrary accuracy $\epsilon > 0$.

---

## 3. Step-by-Step "Trivial" Details Explained
1. **Why is $\sigma'(z) \le 0.25$ a problem in deep networks?**
   Because $\sigma(z)(1-\sigma(z))$ achieves its maximum at $\sigma(z) = 0.5$, where $0.5 \times 0.5 = 0.25$. Across $10$ sigmoid layers, multiplying derivatives shrinks the gradient by $(0.25)^{10} \approx 9.5 \times 10^{-7}$!
2. **Why does Tanh converge faster than Sigmoid in hidden layers?**
   Sigmoid outputs are always $> 0$, forcing all weight updates $\delta_i z_j$ to have the same sign (zig-zagging optimization). Tanh outputs are zero-centered in $(-1, 1)$, avoiding this bias!
