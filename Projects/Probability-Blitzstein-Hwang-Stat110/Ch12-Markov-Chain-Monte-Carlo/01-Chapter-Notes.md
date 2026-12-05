# Chapter 12: Markov Chain Monte Carlo (MCMC)

> **Reference:** Blitzstein & Hwang, *Introduction to Probability*, Ch. 12  
> **Solved Numericals:** [02-Solved-Numericals.md](02-Solved-Numericals.md) | **Lab:** [ch12_mcmc.py](ch12_mcmc.py)

---

## 12.1 Why Do We Need MCMC?

In Bayesian inference and statistical physics, we often know a target distribution $\pi(x)$ **only up to an intractable normalizing constant**:

$$
\pi(x) = \frac{f(x)}{Z}, \quad Z = \int f(x) \, dx \quad (\text{impossible in } 1000\text{D!})
$$

**MCMC's Genius Trick:** Instead of computing $Z$, design a **Markov Chain** whose stationary distribution *is* $\pi(x)$, run the chain, and collect samples! Notice that ratios $\frac{\pi(y)}{\pi(x)} = \frac{f(y)}{f(x)}$ **cancel $Z$ completely!**

---

## 12.2 Metropolis-Hastings Algorithm

1. From current state $x$, propose $y \sim q(y \mid x)$.
2. Compute **acceptance probability**:

$$
a(x, y) = \min\!\left(1, \; \frac{\pi(y) q(x \mid y)}{\pi(x) q(y \mid x)}\right)
$$

*(If proposal is symmetric, $q(x \mid y) = q(y \mid x)$, this simplifies to $\min(1, \pi(y)/\pi(x))$!)*
3. Accept $y$ with prob $a(x, y)$; otherwise **stay at $x$** (crucial — staying is what preserves detailed balance $\pi(x) p(x \to y) = \pi(y) p(y \to x)$!).

---

## 12.3 Gibbs Sampling

When $x = (x_1, \dots, x_d)$ is high-dimensional, **Gibbs Sampling** updates **one coordinate at a time** from its exact 1D conditional distribution $\pi(x_j \mid x_{-j})$.
Why does it work? Gibbs sampling is a special case of Metropolis-Hastings where the acceptance probability is **always $1$**!
- Discard early **burn-in** samples before the chain forgets its starting point.

---

## 12.4 Step-by-Step "Trivial" Details Explained

- **Why MUST you record the current state $x$ again when a proposal $y$ is rejected?**
  Suppose $x$ is at the peak of $\pi$ (high probability) and $y$ is in the far tail (low probability). You reject $y$ $99\%$ of the time. If you *threw away* rejected steps instead of staying at $x$, the peak wouldn't get those $99$ extra counts, and your histogram would flatten out instead of matching $\pi$!
- **Why does Metropolis–Hastings satisfy Detailed Balance $\pi(x) p(x \to y) = \pi(y) p(y \to x)$?**
  Assume without loss of generality that $\pi(y) q(x \mid y) \le \pi(x) q(y \mid x)$ (so $a(x, y) = \frac{\pi(y) q(x \mid y)}{\pi(x) q(y \mid x)}$ and $a(y, x) = 1$). Then for $x \neq y$:

$$
\pi(x) \cdot q(y \mid x) a(x, y) = \pi(x) q(y \mid x) \frac{\pi(y) q(x \mid y)}{\pi(x) q(y \mid x)} = \pi(y) q(x \mid y) \cdot 1 = \pi(y) \cdot q(x \mid y) a(y, x)
$$
