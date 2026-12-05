# Chapter 11: Solved Numericals (All Problem Varieties)

> **Notes:** [01-Chapter-Notes.md](01-Chapter-Notes.md) | **Lab:** [ch11_markov_chains.py](ch11_markov_chains.py)

---

### Type 1: 2-State Stationary Distribution & $n$-Step Probabilities
**Problem:** Weather transitions: Rainy ($1$) $\to$ Rainy $0.6$, Sunny $0.4$; Sunny ($2$) $\to$ Rainy $0.2$, Sunny $0.8$. Find $\pi$ and $P(X_2 = 1 \mid X_0 = 1)$.

**Solution:**
$Q = \begin{bmatrix} 0.6 & 0.4 \\ 0.2 & 0.8 \end{bmatrix}$.
- Detailed balance: $\pi_1 (0.4) = \pi_2 (0.2) \implies \pi_2 = 2\pi_1$. With $\pi_1 + \pi_2 = 1$: $\pi = [1/3, \, 2/3]$.
- $Q^2 = \begin{bmatrix} 0.6 & 0.4 \\ 0.2 & 0.8 \end{bmatrix}^2 = \begin{bmatrix} 0.44 & 0.56 \\ 0.28 & 0.72 \end{bmatrix} \implies P(X_2 = 1 \mid X_0 = 1) = 0.44$.

---

### Type 2: Gambler's Ruin
**Problem:** You start with $\$2$ and play a fair coin-flip game ($p = 1/2$) until hitting $\$0$ or $\$10$. What is your chance of reaching $\$10$? What if $p = 0.4$?

**Solution:**
- Fair ($p = 1/2$): $\frac{k}{N} = \frac{2}{10} = 0.20$.
- Biased ($p = 0.4, q = 0.6, q/p = 1.5$): $\frac{1 - 1.5^2}{1 - 1.5^{10}} = \frac{-1.25}{1 - 57.665} \approx 0.0221$ ($2.21\%$).
