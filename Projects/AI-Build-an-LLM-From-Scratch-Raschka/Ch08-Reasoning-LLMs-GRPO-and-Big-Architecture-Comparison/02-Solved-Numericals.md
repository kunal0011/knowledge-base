# Chapter 8: Solved Numericals

## Numerical 1: Self-Consistency (Majority Voting) Accuracy Boost
Suppose a base reasoning model solves a math problem correctly with probability $p = 0.60$ on a single attempt, and we sample $N = 5$ independent CoT traces (assuming binary right/wrong with wrong answers spread out, or conservative binary majority $\ge 3/5$):
- Probability $\ge 3$ out of $5$ are correct:
  $$\sum_{k=3}^5 \binom{5}{k} (0.6)^k (0.4)^{5-k} = 10(0.216)(0.16) + 5(0.1296)(0.4) + 0.07776 = 0.3456 + 0.2592 + 0.07776 = 0.68256.$$
  Accuracy jumps from $60.0\%$ to $68.3\%$ (and even higher when wrong answers don't all agree on the same wrong number!).

## Numerical 2: GRPO Clipped Surrogate & KL Penalty
For a prompt $q$, suppose $G = 4$ completions get verifiable rewards $\mathbf{r} = [1.0, 0.0, 0.0, 1.0]$:
- Mean $= 0.5$, std $= 0.5$.
- Advantages: $\mathbf{A} = [+1.0, -1.0, -1.0, +1.0]$.
- For completion $1$ ($A_1 = +1.0$), if policy ratio $\rho_1 = \frac{\pi_\theta}{\pi_{\text{old}}} = 1.35$ and $\epsilon_{\text{clip}} = 0.2$:
  - Unclipped: $1.35 \times 1.0 = 1.35$.
  - Clipped: $\text{clip}(1.35, 0.8, 1.2) \times 1.0 = 1.20$.
  - $\min(1.35, 1.20) = 1.20$ (prevents overly large single-step policy updates!).

## Numerical 3: DeepSeek Sparse Attention (DSA) Speedup
For context length $T = 131{,}072$ ($128\text{k}$) and top-$k = 2048$ selected tokens:
- Full $O(T^2)$ attention interactions for the last query: $131{,}072$.
- DSA full-precision interactions: $2048$ ($64\times$ fewer full-precision attention pairs!).
