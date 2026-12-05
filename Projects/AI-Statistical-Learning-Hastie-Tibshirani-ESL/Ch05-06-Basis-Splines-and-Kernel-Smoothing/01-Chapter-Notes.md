# Chapters 5–6: Basis Expansions, Splines & Kernel Smoothing

| Field | Details |
| :--- | :--- |
| **Module** | [ESL Module Index](../README.md) |
| **Book Chapters** | Hastie, Tibshirani, Friedman, *ESL* (2nd Ed.), Ch. 5–6 |
| **Prerequisites** | [Ch 1–3: Linear Models & Shrinkage](../Ch01-03-Linear-Models-and-Shrinkage/01-Chapter-Notes.md) |
| **Companion Lab** | [ch05_06_smoothing.py](ch05_06_smoothing.py) |
| **Solved Numericals** | [02-Solved-Numericals.md](02-Solved-Numericals.md) |
| **Key Concepts** | Truncated Power Basis, Cubic & Natural Cubic Splines, Smoothing Splines, Linear Smoother Matrix $S_\lambda$, Nadaraya–Watson, Local Linear Regression (LOESS), Boundary Bias |

---

## 1. Chapter Overview & Visual Architecture

Chapters 5–6 move beyond global linearity while keeping models tractable and interpretable. Chapter 5 expands $\mathbf{x}$ into piecewise-polynomial **spline bases** and introduces **smoothing splines** (infinite-dimensional variational problems whose exact solution is a finite natural cubic spline). Chapter 6 approaches nonlinearity from the local neighborhood perspective via **kernel smoothing** (Nadaraya–Watson) and **local linear regression**.

```mermaid
flowchart LR
    NL["Nonlinear Target f(x)"] --> Basis["Ch 5: Global Basis Expansions"]
    NL --> Local["Ch 6: Local Kernel Weighting"]
    Basis --> CS["Cubic Spline (K + 4 DoF)"]
    CS --> NCS["Natural Cubic Spline (Linear Tails, K DoF)"]
    NCS --> SS["Smoothing Spline (S_lambda y, df = tr(S_lambda))"]
    Local --> NW["Nadaraya-Watson (Locally Constant, Boundary Bias)"]
    Local --> LL["Local Linear / LOESS (Eliminates 1st-Order Boundary Bias)"]
```

---

## 2. Beginner Intuition ("Why This Exists")

- **Why global polynomials fail:** Fitting a degree-10 polynomial to capture local wiggles causes wild oscillations near the boundaries (Runge's phenomenon), because every data point affects the fit everywhere.
- **Why splines work:** Splines chop the domain at **knots** $\xi_1 < \dots < \xi_K$ and stitch together low-degree (cubic) polynomials that match smoothly in value, slope, and curvature—giving local flexibility without global blow-up.
- **Why Nadaraya–Watson fails at boundaries:** Averaging nearby $y_i$ values at the left edge $x_0 = 0$ only sees neighbors to the *right* ($x_i > 0$). If the true curve slopes upward, all right-hand neighbors have higher $y_i$, pulling the constant average systematically upward (**boundary bias**). Fitting a local *line* instead of a local *constant* tracks the slope right up to the boundary!

---

## 3. Core Mathematics & Derivations

Let $\{x_i, y_i\}_{i=1}^N$ be 1D observations with $\mathbf{y} \in \mathbb{R}^N$, and let $\mathbf{H} \in \mathbb{R}^{N \times M}$ be a basis matrix evaluated at $x_1, \dots, x_N$.

### 3.1 Splines & Smoothing Splines (Chapter 5)

- **Cubic Spline with $K$ knots $\xi_1 < \dots < \xi_K$:** Piecewise cubic polynomial that is continuous ($C^0$), with continuous 1st ($C^1$) and 2nd ($C^2$) derivatives at every knot.
  - Truncated power basis ($K + 4$ parameters):

$$
h_1(x)=1,\; h_2(x)=x,\; h_3(x)=x^2,\; h_4(x)=x^3,\; h_{4+k}(x)=(x - \xi_k)_+^3 \quad (k=1,\dots,K)
$$

- **Natural Cubic Spline:** Adds boundary constraints $f''(x) = f'''(x) = 0$ for $x < \xi_1$ and $x > \xi_K$ (linear tails), reducing DoF from $K + 4$ to $K$ and taming boundary variance.
- **Smoothing Spline:** Minimize the penalized residual sum of squares over all twice-differentiable functions $f$:

$$
\operatorname{RSS}(f, \lambda) = \sum_{i=1}^N (y_i - f(x_i))^2 + \lambda \int f''(t)^2 \, dt
$$

  Remarkable theorem: the unique minimizer is a **natural cubic spline with knots at all $N$ unique $x_i$**. Writing $f(x) = \sum_{j=1}^N \theta_j N_j(x)$ in the natural spline basis $\mathbf{N} \in \mathbb{R}^{N \times N}$ with penalty matrix $\mathbf{\Omega}_N \in \mathbb{R}^{N \times N}$ ($\{\mathbf{\Omega}_N\}_{jk} = \int N_j''(t) N_k''(t)\,dt$), the solution is a **linear smoother**:

$$
\hat{\mathbf{f}} = \mathbf{N}(\mathbf{N}^\top \mathbf{N} + \lambda \mathbf{\Omega}_N)^{-1} \mathbf{N}^\top \mathbf{y} = \mathbf{S}_\lambda \mathbf{y}
$$

  with effective degrees of freedom $\operatorname{df}(\lambda) = \operatorname{tr}(\mathbf{S}_\lambda)$ ($\mathbf{S}_\lambda \in \mathbb{R}^{N \times N}$).

### 3.2 Kernel Smoothing & Local Regression (Chapter 6)

- **Nadaraya–Watson:** Locally constant weighted average around $x_0$ using kernel $K_\lambda(x_0, x_i)$:

$$
\hat{f}(x_0) = \frac{\sum_{i=1}^N K_\lambda(x_0, x_i) y_i}{\sum_{i=1}^N K_\lambda(x_0, x_i)}
$$

  Suffers **boundary bias** of order $O(\lambda)$ at the edges of the domain.
- **Local Linear Regression (LOESS):** Solve weighted least squares around $x_0$ for $\mathbf{\theta}(x_0) = [\alpha(x_0), \beta(x_0)]^\top \in \mathbb{R}^2$:

$$
\min_{\alpha(x_0), \beta(x_0)} \sum_{i=1}^N K_\lambda(x_0, x_i)\big[y_i - \alpha(x_0) - \beta(x_0)(x_i - x_0)\big]^2
$$

  Evaluating at $x_0$ gives $\hat{f}(x_0) = \hat{\alpha}(x_0)$, which eliminates first-order boundary bias automatically (reducing bias to $O(\lambda^2)$ everywhere).

### 3.3 Step-by-Step "Trivial" Details Explained

- **Why does a Cubic Spline with $K$ knots have $K + 4$ degrees of freedom?**
  $K$ knots split $\mathbb{R}$ into $K + 1$ intervals, each with a 4-parameter cubic ($4(K + 1) = 4K + 4$ parameters). At each of the $K$ knots, enforcing $C^0, C^1, C^2$ continuity imposes $3$ linear equations ($3K$ constraints). Subtracting: $(4K + 4) - 3K = K + 4$ free parameters!

---

## 4. Algorithms, Failure Modes & Edge Cases

### Smoothing Spline Tuning & Linear Smoother CV
1. Compute $\mathbf{S}_\lambda \in \mathbb{R}^{N \times N}$ (or use the $O(N)$ Reinsch algorithm).
2. Use the leave-one-out shortcut for linear smoothers: $\text{LOOCV}(\lambda) = \frac{1}{N}\sum_{i=1}^N \left(\frac{y_i - \hat{f}_\lambda(x_i)}{1 - (\mathbf{S}_\lambda)_{ii}}\right)^2$.

### Failure Modes & Edge Cases
- **Truncated power basis ill-conditioning:** $(x - \xi_k)_+^3$ columns become nearly collinear for large $K$; production implementations use the numerically stable **B-spline** basis instead.
- **Zero-weight kernel neighborhood:** In Nadaraya–Watson or Local Linear regression with a compactly supported kernel (e.g., Epanechnikov) and small bandwidth $\lambda$, a query point $x_0$ in a sparse region may have $< 2$ neighbors with positive weight, making $\mathbf{B}^\top \mathbf{W}(x_0) \mathbf{B}$ singular.
- **Curse of dimensionality in kernel smoothing:** Extending LOESS to $p > 3$ features requires exponentially larger bandwidths $\lambda$ to keep local neighborhoods non-empty.

---

## 5. Lab & Companion Walkthrough

- **Python Lab ([ch05_06_smoothing.py](ch05_06_smoothing.py)):** Evaluates Nadaraya–Watson vs. Local Linear regression at boundary $x_0 = 0$ on $y_i = x_i$ ($x_i \in [0, 1]$), verifying that Nadaraya–Watson suffers positive boundary bias ($\text{NW}(0) > 0.4$) while Local Linear recovers $\hat{\alpha}(0) = 0.0$ exactly.
- **Solved Numericals ([02-Solved-Numericals.md](02-Solved-Numericals.md)):**
  - *Type 1:* Evaluating a truncated power cubic spline basis at specific test points.
  - *Type 2:* Computing Nadaraya–Watson vs. Local Linear estimates at $x_0 = 0$ by hand.

---

## 6. Summary & Key Takeaways

- **Cubic splines** ($K + 4$ DoF) and **natural cubic splines** ($K$ DoF, linear outside boundary knots) give smooth, local polynomial fits without Runge boundary blow-up.
- **Smoothing splines** solve an infinite-dimensional variational problem with a finite-dimensional linear smoother $\hat{\mathbf{f}} = \mathbf{S}_\lambda \mathbf{y}$ and $\operatorname{df}(\lambda) = \operatorname{tr}(\mathbf{S}_\lambda)$.
- **Local Linear Regression** eliminates Nadaraya–Watson's $O(\lambda)$ boundary bias by fitting a local tangent line instead of a local constant.

---

← [Previous: Ch 4 — Linear Classification](../Ch04-Linear-Classification-LDA-Logistic/01-Chapter-Notes.md) | [Module Index](../README.md) | [Next: Ch 7–8 — Model Selection & EM →](../Ch07-08-Model-Selection-Bootstrap-and-EM/01-Chapter-Notes.md)
