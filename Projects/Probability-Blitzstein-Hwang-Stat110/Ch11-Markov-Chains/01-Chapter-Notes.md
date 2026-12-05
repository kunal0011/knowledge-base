# Chapter 11: Markov Chains

> **Reference:** Blitzstein & Hwang, *Introduction to Probability*, Ch. 11  
> **Solved Numericals:** [02-Solved-Numericals.md](02-Solved-Numericals.md) | **Lab:** [ch11_markov_chains.py](ch11_markov_chains.py)

---

## 11.1 The Markov Property & Transition Matrix $Q$

### Beginner's Intuition: "The Future Depends Only on the Present"
A **Markov Chain** $X_0, X_1, X_2, \dots$ on states $\{1, \dots, M\}$ obeys the memoryless rule:

$$
P(X_{n+1} = j \mid X_n = i, X_{n-1}, \dots, X_0) = P(X_{n+1} = j \mid X_n = i) = q_{ij}
$$

Put $q_{ij}$ into row $i$, column $j$ of the **transition matrix $Q$** (rows sum to $1$). Then $n$-step transition probabilities are simply the entries of **$Q^n$**!

---

## 11.2 Stationary Distributions, Irreducibility & Reversibility

- **Stationary Distribution ($\pi$):** A row vector $\pi$ ($\pi_i \ge 0$, $\sum \pi_i = 1$) that stays unchanged after 1 step:

$$
\pi Q = \pi
$$

- **Irreducible:** You can eventually reach any state from any other state.
- **Aperiodic:** Return times don't all share a common period $> 1$ (e.g., having a self-loop $q_{ii} > 0$ guarantees aperiodicity).
- **Convergence Theorem:** If a finite Markov chain is **irreducible and aperiodic**, then $Q^n$ converges to a matrix whose every row is the **unique** stationary distribution $\pi$ (and $\pi_i = 1 / \mathbb{E}[\text{return time to } i]$)!
- **Reversibility (Detailed Balance):** If $\pi_i q_{ij} = \pi_j q_{ji}$ for all $i, j$, then summing over $i$ proves $\pi Q = \pi$ automatically! (Much easier to solve than $\pi Q = \pi$!)

---

## 11.3 Gambler's Ruin (Absorbing States)

A gambler starts with $k$ dollars, wins $\$1$ with prob $p$ and loses $\$1$ with prob $q = 1 - p$, stopping at $0$ or $N$:
- If $p \neq q$: $P(\text{reach } N \text{ before } 0 \text{ from } k) = \frac{1 - (q/p)^k}{1 - (q/p)^N}$.
- If $p = q = 1/2$: $P(\text{reach } N \text{ before } 0 \text{ from } k) = \frac{k}{N}$.

---

## 11.4 Step-by-Step "Trivial" Details Explained

- **Why do *rows* of $Q$ sum to $1$ here (while *columns* summed to $1$ in Strang Ch. 10)?**
  Purely a row-vs-column convention! In Stat 110, $q_{ij} = P(X_{n+1} = j \mid X_n = i)$ (from row $i$ to col $j$), so $\pi$ is a **row** vector $\pi Q = \pi$. In Strang, $M_{ji} = P(i \to j)$, so $x_\infty$ is a **column** vector $M x_\infty = x_\infty$ (literally the transpose $M = Q^\top$!).
- **Why does Detailed Balance $\pi_i q_{ij} = \pi_j q_{ji}$ imply $\pi Q = \pi$?**
  Sum both sides over $i = 1, \dots, M$:

$$
(\pi Q)_j = \sum_{i=1}^M \pi_i q_{ij} = \sum_{i=1}^M \pi_j q_{ji} = \pi_j \underbrace{\sum_{i=1}^M q_{ji}}_{= 1} = \pi_j
$$

  Every row of $Q$ sums to $1$, so $\pi Q = \pi$ holds automatically!
