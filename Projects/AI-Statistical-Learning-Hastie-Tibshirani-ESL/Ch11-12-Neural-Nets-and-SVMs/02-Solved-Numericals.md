# Chapters 11–12: Solved Numericals

> **Notes:** [01-Chapter-Notes.md](01-Chapter-Notes.md) | **Lab:** [ch11_12_svm_nn.py](ch11_12_svm_nn.py)

---

### Type 1: Hinge Loss + $\ell_2$ vs. Dual Support Vectors
**Problem:** For $f(x) = 2x - 1$, evaluate total regularized hinge loss $\sum_{i=1}^3 \max(0, 1 - y_i f(x_i)) + \frac{\lambda}{2} \beta^2$ with $\lambda = 0.5$ on $(x_i, y_i) = \{(0, -1), (0.8, +1), (2, +1)\}$.

**Solution:**
- $i=1$: $f(0) = -1, y_1 = -1 \implies y_1 f(0) = +1 \implies \text{hinge} = 0$.
- $i=2$: $f(0.8) = 0.6, y_2 = +1 \implies y_2 f(0.8) = 0.6 \implies \text{hinge} = 1 - 0.6 = 0.4$.
- $i=3$: $f(2) = 3, y_3 = +1 \implies y_3 f(2) = 3 \implies \text{hinge} = 0$.
- Regularizer: $\frac{0.5}{2} (2^2) = 1.0 \implies \text{Total loss} = 0.4 + 1.0 = 1.4$.

---

### Type 2: RBF Kernel Matrix & Margin Prediction
**Problem:** Support vectors $x_1 = 0$ ($\alpha_1 y_1 = -1$), $x_2 = 1$ ($\alpha_2 y_2 = +1$), $\beta_0 = 0$, RBF kernel $K(x, z) = e^{-(x-z)^2}$. Predict $\hat{y} = \operatorname{sign}(f(0.2))$.

**Solution:**
$f(0.2) = -1 \cdot e^{-(0.2 - 0)^2} + 1 \cdot e^{-(0.2 - 1)^2} = -e^{-0.04} + e^{-0.64} \approx -0.9608 + 0.5273 = -0.4335 \implies \hat{y} = -1$.
