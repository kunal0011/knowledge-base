# Chapter 13: Poisson Processes

> **Reference:** Blitzstein & Hwang, *Introduction to Probability*, Ch. 13  
> **Solved Numericals:** [02-Solved-Numericals.md](02-Solved-Numericals.md) | **Lab:** [ch13_poisson_proc.py](ch13_poisson_proc.py)

---

## 13.1 Count–Time Duality ($N_t$ vs. $T_n$)

A **Poisson Process** of rate $\lambda > 0$ models random arrivals in continuous time with independent, stationary increments:
1. **Number of arrivals in $[0, t]$:** $N_t \sim \operatorname{Pois}(\lambda t)$.
2. **Interarrival times:** $X_1, X_2, \dots \stackrel{\text{i.i.d.}}{\sim} \operatorname{Expo}(\lambda)$.
3. **Time of $n$-th arrival ($T_n = X_1 + \dots + X_n$):** $T_n \sim \operatorname{Gamma}(n, \lambda)$, connected by the exact duality:

$$
\{N_t \ge n\} \iff \{T_n \le t\}
$$

---

## 13.2 Superposition, Thinning & The Chicken-Egg Theorem

- **Superposition (Merging):** Merging independent Poisson processes of rates $\lambda_1$ and $\lambda_2$ produces a Poisson process of rate $\lambda_1 + \lambda_2$!
- **Thinning (Splitting):** Independently tagging each arrival as Type A (prob $p$) or Type B (prob $1 - p$) produces two **independent** Poisson processes of rates $\lambda p$ and $\lambda(1 - p)$!
- **Chicken-Egg Theorem:** If $N \sim \operatorname{Pois}(\lambda)$ total eggs are laid and each is independently fertilized with prob $p$, then the number of fertilized eggs $X \sim \operatorname{Pois}(\lambda p)$ and unfertilized eggs $Y \sim \operatorname{Pois}(\lambda(1 - p))$ are **independent**!
- **Conditioning on $N_t = n$:** Given $n$ arrivals in $[0, t]$, their arrival times have the exact same distribution as the **order statistics of $n$ i.i.d. $\operatorname{Unif}(0, t)$** RVs!

---

## 13.3 Step-by-Step "Trivial" Details Explained

- **Why is $\{N_t \ge n\} \iff \{T_n \le t\}$?**
  $N_t$ is the number of arrivals by time $t$, and $T_n$ is the exact clock time of the $n$-th arrival. Saying *"at least $n$ buses arrived by 2:00 PM"* ($N_t \ge n$) is literally the exact same event as *"the $n$-th bus arrived at or before 2:00 PM"* ($T_n \le t$)!
- **Why are thinned Poisson counts $X \sim \operatorname{Pois}(\lambda p)$ and $Y \sim \operatorname{Pois}(\lambda q)$ *independent*?**
  Compute their joint PMF for $N = X + Y \sim \operatorname{Pois}(\lambda)$ ($q = 1 - p$):

$$
P(X = x, Y = y) = P(N = x+y) P(X = x \mid N = x+y) = \frac{e^{-\lambda}\lambda^{x+y}}{(x+y)!} \binom{x+y}{x} p^x q^y = \left(\frac{e^{-\lambda p}(\lambda p)^x}{x!}\right)\left(\frac{e^{-\lambda q}(\lambda q)^y}{y!}\right)
$$

  It factors cleanly into $P(X = x) P(Y = y)$, proving independence!
