# Chapters 19–24: Nonparametric Smoothing, Density Estimation & Stochastic Processes

> **Reference:** Wasserman, *All of Statistics*, Ch. 19–24  
> **Solved Numericals:** [02-Solved-Numericals.md](02-Solved-Numericals.md) | **Lab:** [ch19_24_nonparam.py](ch19_24_nonparam.py)

---

## 1. Kernel Density Estimation (KDE) — Chapter 20

### Beginner's Intuition: Smoothing Out a Histogram
A histogram puts data in rigid bins (sensitive to bin edges!). **KDE** places a smooth little bump (a **Kernel** $K$ with $\int K = 1$, like a Gaussian) of width $h$ (**bandwidth**) on top of every data point $X_i$ and averages them:

$$
\hat{f}_n(x) = \frac{1}{n h} \sum_{i=1}^n K\!\left(\frac{x - X_i}{h}\right)
$$

### Bandwidth Bias–Variance Tradeoff (MISE)
- **Too small $h$ (undersmoothing):** Spiky, noisy estimate (low bias, **huge variance** $\propto \frac{1}{nh}$).
- **Too large $h$ (oversmoothing):** Washes out peaks (low variance, **huge bias** $\propto h^2$).
- **Optimal Bandwidth:** Balancing $\text{Bias}^2 \propto h^4$ against $\text{Variance} \propto \frac{1}{nh}$ gives $h^* \propto n^{-1/5}$, achieving Mean Integrated Squared Error $\text{MISE} = O(n^{-4/5})$ (slower than parametric $O(n^{-1})$ — the price of no parametric assumption!).
- **Cross-Validation Risk:** Minimize $\hat{J}(h) = \int \hat{f}_n(x)^2 dx - \frac{2}{n} \sum_{i=1}^n \hat{f}_{(-i)}(X_i)$.

---

## 2. Nonparametric Regression & Curse of Dimensionality (Chapter 21)

- **Nadaraya–Watson Kernel Regression:** Weighted local average of $Y_i$ near $x$:

$$
\hat{r}_n(x) = \frac{\sum_{i=1}^n K\!\left(\frac{x - X_i}{h}\right) Y_i}{\sum_{i=1}^n K\!\left(\frac{x - X_i}{h}\right)}
$$

- **Local Linear Regression / Splines:** Fitting a local line (instead of constant) eliminates boundary bias!
- **Curse of Dimensionality:** In $d$ dimensions, optimal nonparametric MSE scales as $O(n^{-4/(4+d)})$. For $d = 20$, $n^{-4/24} = n^{-1/6}$ — you need astronomical $n$ unless you impose structure (additive models, trees, or neural nets)!

---

## 3. Stochastic Processes (Chapters 23–24)

- **Markov Chains:** $\pi P = \pi$ stationary distribution, Chapman–Kolmogorov $P^{(n+m)} = P^{(n)} P^{(m)}$, ergodic theorem.
- **Poisson Processes & Brownian Motion:** Continuous-time Gaussian process $W_t$ with $W_0 = 0$, independent increments, and $W_t - W_s \sim \mathcal{N}(0, t - s)$.

---

## 4. Step-by-Step "Trivial" Details Explained

- **Why does $\int K(u)\,du = 1$ guarantee $\hat{f}_n(x)$ is a valid PDF integrating to $1$?**
  Integrate $\hat{f}_n(x)$ term by term, substituting $u = \frac{x - X_i}{h}$ ($dx = h\,du$):

$$
\int_{-\infty}^\infty \hat{f}_n(x)\,dx = \frac{1}{n} \sum_{i=1}^n \int_{-\infty}^\infty \frac{1}{h} K\!\left(\frac{x - X_i}{h}\right) dx = \frac{1}{n} \sum_{i=1}^n \int_{-\infty}^\infty K(u)\,du = \frac{1}{n} \sum_{i=1}^n 1 = 1
$$

- **Why does $h^* \propto n^{-1/5}$ minimize $\text{MISE}$?**
  Minimize $L(h) = c_1 h^4 + \frac{c_2}{n h}$ by setting $L'(h) = 4 c_1 h^3 - \frac{c_2}{n h^2} = 0 \implies h^5 = \frac{c_2}{4 c_1 n} \implies h^* \propto n^{-1/5}$! Plugging $h^* \propto n^{-1/5}$ back in gives $(n^{-1/5})^4 = n^{-4/5}$.
