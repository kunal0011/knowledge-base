# Chapters 5–6: Basis Expansions, Splines & Kernel Smoothing

> **Reference:** Hastie, Tibshirani, Friedman, *ESL*, Ch. 5–6  
> **Solved Numericals:** [02-Solved-Numericals.md](02-Solved-Numericals.md) | **Lab:** [ch05_06_smoothing.py](ch05_06_smoothing.py)

---

## 1. Splines & Smoothing Splines (Chapter 5)

- **Cubic Spline with $K$ knots $\xi_1 < \dots < \xi_K$:** Piecewise cubic polynomial that is continuous ($C^0$), with continuous 1st ($C^1$) and 2nd ($C^2$) derivatives at every knot!
  - Basis: $1, x, x^2, x^3, (x - \xi_1)_+^3, \dots, (x - \xi_K)_+^3$ ($K + 4$ parameters).
- **Natural Cubic Spline:** Adds boundary constraint that $f'' = f''' = 0$ outside $[\xi_1, \xi_K]$ (linear tails!), reducing DoF to $K$ and taming wild polynomial boundary variance!
- **Smoothing Spline:** Minimize $\sum_{i=1}^N (y_i - f(x_i))^2 + \lambda \int f''(t)^2 \, dt$.
  Remarkable theorem: the unique solution is a **natural cubic spline with knots at all $N$ unique $x_i$**, taking the linear-smoother form $\hat{\mathbf{f}} = S_\lambda \mathbf{y}$ with effective DoF $\operatorname{df}(\lambda) = \operatorname{tr}(S_\lambda)$!

---

## 2. Kernel Smoothing & Local Regression (Chapter 6)

- **Nadaraya–Watson:** Locally constant weighted average around $x_0$ using kernel $K_\lambda(x_0, x_i)$ (suffers **boundary bias** at edges!).
- **Local Linear Regression (LOESS):** Fit a weighted local *line* $\alpha(x_0) + \beta(x_0)(x_i - x_0)$ around $x_0$. Eliminates first-order boundary bias automatically!

---

## 3. Step-by-Step "Trivial" Details Explained

- **Why does a Cubic Spline with $K$ knots have $K + 4$ degrees of freedom?**
  $K$ knots split $\mathbb{R}$ into $K + 1$ intervals, each with a 4-parameter cubic ($4(K + 1) = 4K + 4$ parameters). At each of the $K$ knots, enforcing $C^0, C^1, C^2$ continuity imposes $3$ linear equations ($3K$ constraints). Subtracting: $(4K + 4) - 3K = K + 4$ free parameters!
