# Chapter 12: Statistical Decision Theory

> **Reference:** Wasserman, *All of Statistics*, Ch. 12  
> **Solved Numericals:** [02-Solved-Numericals.md](02-Solved-Numericals.md) | **Lab:** [ch12_decision_theory.py](ch12_decision_theory.py)

---

## 12.1 Loss, Risk, Bayes Risk & Minimax Risk

### Beginner's Intuition: How Do We Compare Two Estimators?
We measure how bad an estimate $\hat{\theta}(X)$ is using a **Loss Function** $L(\theta, \hat{\theta})$ (usually squared error $(\theta - \hat{\theta})^2$).
Averaging loss over random data $X \sim P_\theta$ gives the **Risk Function**:

$$
R(\theta, \hat{\theta}) = \mathbb{E}_\theta\big[L(\theta, \hat{\theta}(X))\big]
$$

Because $R(\theta, \hat{\theta})$ depends on the unknown $\theta$, one estimator might beat another at $\theta = 0$ and lose at $\theta = 10$. How do we summarize risk into a single number?
1. **Bayes Risk ($r(\pi, \hat{\theta})$):** Average risk over a prior $\pi(\theta)$: $r(\pi, \hat{\theta}) = \int R(\theta, \hat{\theta}) \pi(\theta) \, d\theta$.
   - **Bayes Rule:** Minimized by the **posterior mean** $\mathbb{E}[\theta \mid X]$ (under squared error loss) or posterior median (under $|\theta - \hat{\theta}|$)!
2. **Minimax Risk:** Minimize the **worst-case** risk over all $\theta$: $\inf_{\hat{\theta}} \sup_\theta R(\theta, \hat{\theta})$.

---

## 12.2 Admissibility & James–Stein Shrinkage

- **Admissible:** An estimator $\hat{\theta}$ is admissible if no other estimator has $R(\theta, \hat{\theta}') \le R(\theta, \hat{\theta})$ for all $\theta$ (with strict inequality somewhere).
- **James–Stein Phenomenon (1956):** Suppose $X \sim \mathcal{N}(\theta, I_d)$ ($d \ge 3$ dimensions!). Common sense says $\hat{\theta} = X$ (MLE) is optimal. Shockingly, shrinking $X$ toward $0$:

$$
\hat{\theta}_{\text{JS}} = \left(1 - \frac{d - 2}{\|X\|_2^2}\right) X
$$

has **strictly lower MSE** than $X$ for **EVERY $\theta \in \mathbb{R}^d$** when $d \ge 3$! (Thus the sample mean $\bar{X}$ is **inadmissible** in $\ge 3$ dimensions — motivating Ridge/L2 shrinkage!)

---

## 12.3 Step-by-Step "Trivial" Details Explained

- **Line-by-line proof that the posterior mean $\mathbb{E}[\theta \mid X]$ minimizes Bayes squared-error risk:**
  Given $X = x$, we want $c = \hat{\theta}(x)$ minimizing $\mathbb{E}[(\theta - c)^2 \mid X = x]$.
  Differentiate w.r.t. $c$ (or expand $\mathbb{E}[\theta^2 \mid x] - 2c\mathbb{E}[\theta \mid x] + c^2$):

$$
\frac{d}{dc} \mathbb{E}[(\theta - c)^2 \mid X = x] = -2\mathbb{E}[\theta \mid X = x] + 2c = 0 \implies c^* = \mathbb{E}[\theta \mid X = x]
$$

- **Why does James–Stein shrink toward $0$ beat MLE even if the true $\theta$ is far from $0$?**
  Shrinking introduces a small **bias**, but in $d \ge 3$ dimensions, the variance drops by *more* than the squared bias added — a pure high-dimensional geometry effect!
