# Chapter 12: Solved Numericals (All Problem Varieties)

> **Notes:** [01-Chapter-Notes.md](01-Chapter-Notes.md) | **Lab:** [ch12_prob_stats.py](ch12_prob_stats.py)

---

### Type 1: Sample Covariance Matrix & Linear Transformation $\Sigma_Y = A\Sigma A^\top$
**Problem:** Given 3 data points in $\mathbb{R}^2$: $x_1 = [1, 2]^\top, x_2 = [3, 4]^\top, x_3 = [5, 0]^\top$, compute the sample mean $\bar{x}$, sample covariance $S$, and $\operatorname{Cov}(Y)$ for $Y = \begin{bmatrix} 1 & 1 \\ 1 & -1 \end{bmatrix} X$.

**Solution:**
1. Sample mean: $\bar{x} = \frac{1}{3}[9, 6]^\top = [3, 2]^\top$.
2. Centered matrix $A_0 = \begin{bmatrix} -2 & 0 & 2 \\ 0 & 2 & -2 \end{bmatrix}$.
3. Sample covariance ($n - 1 = 2$):

$$
S = \frac{1}{2} A_0 A_0^\top = \frac{1}{2} \begin{bmatrix} 8 & -4 \\ -4 & 8 \end{bmatrix} = \begin{bmatrix} 4 & -2 \\ -2 & 4 \end{bmatrix}
$$

4. Transformed covariance:

$$
\Sigma_Y = A S A^\top = \begin{bmatrix} 1 & 1 \\ 1 & -1 \end{bmatrix} \begin{bmatrix} 4 & -2 \\ -2 & 4 \end{bmatrix} \begin{bmatrix} 1 & 1 \\ 1 & -1 \end{bmatrix} = \begin{bmatrix} 2 & 2 \\ 6 & -6 \end{bmatrix} \begin{bmatrix} 1 & 1 \\ 1 & -1 \end{bmatrix} = \begin{bmatrix} 4 & 0 \\ 0 & 12 \end{bmatrix}
$$

Notice $Y_1 = X_1 + X_2$ and $Y_2 = X_1 - X_2$ are **uncorrelated** ($\Sigma_{Y, 12} = 0$)!

---

### Type 2: Weighted Least Squares (Gauss-Markov BLUE)
**Problem:** Estimate a constant voltage $x$ from two independent measurements: $b_1 = 10$ ($\sigma_1^2 = 1$) and $b_2 = 14$ ($\sigma_2^2 = 4$). Compare ordinary LS vs. weighted LS and find $\operatorname{Var}(\hat{x}_W)$.

**Solution:**
Here $A = \begin{bmatrix} 1 \\ 1 \end{bmatrix}$, $\Sigma = \begin{bmatrix} 1 & 0 \\ 0 & 4 \end{bmatrix}$, $W = \Sigma^{-1} = \begin{bmatrix} 1 & 0 \\ 0 & 1/4 \end{bmatrix}$.
- **Ordinary LS:** $\hat{x} = \frac{10 + 14}{2} = 12$.
- **Weighted LS:**
  - $A^\top W A = 1 + \frac{1}{4} = \frac{5}{4}$.
  - $A^\top W b = 1(10) + \frac{1}{4}(14) = 13.5$.
  - $\hat{x}_W = \frac{13.5}{1.25} = 10.8$ (pulled toward the more accurate sensor $b_1$!).
  - Estimator variance: $\operatorname{Var}(\hat{x}_W) = (A^\top W A)^{-1} = \frac{4}{5} = 0.8 < 1$.

---

### Type 3: 1-Step Scalar Kalman Filter Update
**Problem:** Prior estimate $\hat{x}_0 = 10$ with variance $P_0 = 1$ (from $b_1 = 10, \sigma_1^2 = 1$). Now $b_2 = 14$ arrives with $\sigma_2^2 = 4$ ($A_{\text{new}} = 1$). Compute the Kalman Gain $K$, updated estimate $\hat{x}_1$, and updated variance $P_1$.

**Solution:**
- $K = \frac{P_0}{P_0 + \sigma_2^2} = \frac{1}{1 + 4} = 0.2$.
- $\hat{x}_1 = \hat{x}_0 + K(b_2 - \hat{x}_0) = 10 + 0.2(14 - 10) = 10.8$.
- $P_1 = (1 - K) P_0 = (1 - 0.2)(1) = 0.8$.
Exact match with Weighted Least Squares in Type 2!
