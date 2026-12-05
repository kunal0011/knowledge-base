# Chapter 12: Solved Numericals

> **Notes:** [01-Chapter-Notes.md](01-Chapter-Notes.md) | **Lab:** [ch12_decision_theory.py](ch12_decision_theory.py)

---

### Type 1: Constant Risk (Minimax) Estimator for $\operatorname{Bin}(n, p)$
**Problem:** For $X \sim \operatorname{Bin}(n, p)$, compare the risk $R(p, \hat{p}) = \mathbb{E}[(\hat{p} - p)^2]$ of $\hat{p}_{\text{MLE}} = X/n$ vs. the shrinkage/Bayes estimator $\hat{p}_B = \frac{X + \sqrt{n}/2}{n + \sqrt{n}}$ (corresponding to $\operatorname{Beta}(\sqrt{n}/2, \sqrt{n}/2)$).

**Solution:**
- For $\hat{p}_{\text{MLE}}$: $R(p, \hat{p}_{\text{MLE}}) = \frac{p(1-p)}{n}$ (peaks at $\frac{1}{4n}$ when $p = 0.5$).
- For $\hat{p}_B$: Let $a = \sqrt{n}/2$, $w = \frac{n}{n + \sqrt{n}}$.
  - $\operatorname{bias} = (w - 1)(p - 1/2)$, $\operatorname{Var} = w^2 \frac{p(1-p)}{n}$.
  - Compute MSE: $R(p, \hat{p}_B) = \frac{n p(1-p) + (\sqrt{n}/2)^2 (1 - 2p)^2}{(n + \sqrt{n})^2} = \frac{n/4}{(n + \sqrt{n})^2} = \frac{1}{4(\sqrt{n} + 1)^2}$ — **completely constant** in $p$, and strictly smaller than $\frac{1}{4n}$ worst-case!

---

### Type 2: James–Stein Shrinkage Calculation ($d = 5$)
**Problem:** Observe $X = [2, 1, -2, 0, 1]^\top \sim \mathcal{N}(\theta, I_5)$. Compute $\hat{\theta}_{\text{JS}}$.

**Solution:**
$\|X\|_2^2 = 4 + 1 + 4 + 0 + 1 = 10$, $d - 2 = 3$.
Shrinkage factor: $1 - \frac{3}{10} = 0.7$.
Thus $\hat{\theta}_{\text{JS}} = 0.7 [2, 1, -2, 0, 1]^\top = [1.4, 0.7, -1.4, 0, 0.7]^\top$.
