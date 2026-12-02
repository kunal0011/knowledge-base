# Chapter 03 (DL Math Analysis): Generalization, Double Descent, and Chinchilla Scaling Laws

> **Books & Papers:** Prince (Ch. 8 — Measuring Performance), Bishop & Bishop (Ch. 9), Belkin et al. (2019 — Double Descent), Hoffmann et al. (2022 — Chinchilla)  
> **Companion Lab:** [ch03_double_descent_pytorch.py](ch03_double_descent_pytorch.py)

---

## 1. Key Intuition (Breaking the Classical U-Shaped Curve)

Classical statistics taught a **U-shaped bias-variance curve**: as model capacity $P$ grows past $N$, variance explodes and test error shoots up.
Yet modern LLMs have $P = 10^{11}$ parameters trained with zero test degradation! Why?
**Double Descent (Belkin et al., 2019):**
- **Underparameterized ($P < N$):** Classical U-curve; test error drops, then rises sharply as $P \to N$.
- **Interpolation Threshold ($P \approx N$):** Test error **spikes to a peak**! Why? Because there is **only one** way to interpolate $N$ noisy points with $P = N$ parameters—forcing wild oscillations to hit noisy labels!
- **Overparameterized ($P \gg N$):** Infinitely many zero-error interpolators exist, and GD's **implicit bias** selects the **smoothest (minimum-norm)** interpolator—causing test error to **descend a second time**, often beating the classical minimum!

---

## 2. Rigorous Mathematical Formulations & Derivations

### 2.1 Exact Linear Algebraic Proof of the Interpolation Spike at $P = N$
Consider minimum-norm linear regression $\hat{\mathbf{w}} = X^+ \mathbf{y}$ where $X \in \mathbb{R}^{N \times P}$ has i.i.d. standard Gaussian features and $\mathbf{y} = X \mathbf{w}^* + \boldsymbol{\epsilon}$ ($\boldsymbol{\epsilon} \sim \mathcal{N}(0, \sigma^2 I_N)$).
The variance of $\hat{\mathbf{w}}$ due to label noise $\boldsymbol{\epsilon}$ is:
$$\text{Var}(\hat{\mathbf{w}}) = \sigma^2 \text{tr}\big((X^+)^T X^+\big) = \sigma^2 \sum_{i=1}^{\min(N, P)} \frac{1}{s_i(X)^2}$$
By the **Marchenko-Pastur Law** for random $N \times P$ matrices (aspect ratio $\gamma = P / N$):
- The smallest non-zero singular value satisfies $s_{\min}(X) \propto \sqrt{N} \big|1 - \sqrt{\gamma}\big|$.
- As $\gamma = P / N \to 1$ (**Interpolation Threshold $P \approx N$**), $s_{\min}(X) \to 0$, so $\frac{1}{s_{\min}(X)^2} \to \infty$—causing the **Double Descent Variance Spike**!
- As $P \gg N$ ($\gamma > 1$), $|1 - \sqrt{\gamma}|$ grows again, shrinking $\frac{1}{s_{\min}^2}$ and lowering test variance!

### 2.2 Chinchilla Compute-Optimal Scaling Laws (Hoffmann et al., 2022)
LLM cross-entropy loss $L(N_{\text{params}}, D_{\text{tokens}})$ scales as a power law:
$$L(N, D) = E + \frac{A}{N^\alpha} + \frac{B}{D^\beta}$$
Subject to a fixed FLOP budget $C \approx 6 N D$, minimizing $L(N, D)$ via Lagrange multipliers gives compute-optimal scaling $N_{\text{opt}} \propto C^{\frac{\beta}{\alpha + \beta}}$ and $D_{\text{opt}} \propto C^{\frac{\alpha}{\alpha + \beta}}$. Since $\alpha \approx \beta \approx 0.34\text{--}0.5$, **parameters $N$ and training tokens $D$ should scale equally** (~20 tokens per parameter)!

---

## 3. Worked Numericals

### Numerical 1: Chinchilla Optimal Token Budget
Using the Chinchilla rule of thumb ($\approx 20$ tokens per parameter) and FLOPs $C \approx 6 N D$:
1. For a **7B** parameter model ($N = 7 \times 10^9$), how many tokens are compute-optimal?
   $$D_{\text{opt}} = 20 \times 7 \times 10^9 = \mathbf{140\text{ Billion tokens}}$$
2. Total training FLOPs: $C \approx 6(7 \times 10^9)(1.4 \times 10^{11}) \approx 5.88 \times 10^{21}$ FLOPs.

---

## 4. Checklist
- [ ] Explain the Marchenko-Pastur $s_{\min}(X) \to 0$ mechanism behind the $P = N$ interpolation spike.
- [ ] Derive compute-optimal scaling $N \propto C^{0.5}, D \propto C^{0.5}$ from $L(N, D)$ subject to $6ND = C$.
- [ ] Run [ch03_double_descent_pytorch.py](ch03_double_descent_pytorch.py) to observe the Double Descent test-error spike at $P = N$!
