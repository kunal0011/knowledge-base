# Chapter 13: Solved Numericals (All Problem Varieties)

> **Notes:** [01-Chapter-Notes.md](01-Chapter-Notes.md) | **Lab:** [ch13_poisson_proc.py](ch13_poisson_proc.py)

---

### Type 1: Superposition & Competing Exponentials
**Problem:** Buses arrive at rate $\lambda_B = 3/\text{hr}$, taxis at rate $\lambda_T = 5/\text{hr}$ independently. Find (a) expected wait until the first vehicle (bus or taxi), and (b) probability the first vehicle is a bus.

**Solution:**
- **(a)** Merged arrivals form a Poisson process of rate $\lambda = 3 + 5 = 8/\text{hr}$, so wait $W = \min(T_B, T_T) \sim \operatorname{Expo}(8)$ with $\mathbb{E}[W] = \frac{1}{8}$ hr ($7.5$ min).
- **(b)** By competing exponentials / thinning: $P(T_B < T_T) = \frac{\lambda_B}{\lambda_B + \lambda_T} = \frac{3}{8} = 0.375$.

---

### Type 2: Chicken-Egg Theorem & Conditional Uniforms
**Problem:** Emails arrive as $\operatorname{Pois}(10/\text{hr})$. Each is spam with prob $0.2$ independently. Given $12$ total emails arrived in the first hour, what is the expected number of spam emails? And unconditionally, what is $\operatorname{Cov}(\text{Spam}, \text{Ham})$?

**Solution:**
- Conditionally given $N_1 = 12$: $\text{Spam} \mid N_1 = 12 \sim \operatorname{Bin}(12, 0.2) \implies \mathbb{E}[\text{Spam} \mid N_1 = 12] = 12 \times 0.2 = 2.4$.
- Unconditionally, by Chicken-Egg, $\text{Spam} \sim \operatorname{Pois}(2)$ and $\text{Ham} \sim \operatorname{Pois}(8)$ are **independent**, so $\operatorname{Cov}(\text{Spam}, \text{Ham}) = 0$!
