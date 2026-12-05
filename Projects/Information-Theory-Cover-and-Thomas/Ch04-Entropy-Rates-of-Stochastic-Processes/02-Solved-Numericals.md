# Chapter 4: Solved Numericals

> **Notes:** [01-Chapter-Notes.md](01-Chapter-Notes.md) | **Lab:** [ch04_entropy_rates.py](ch04_entropy_rates.py)

---

### Type 1: Entropy Rate of a 2-State Markov Chain
**Problem:** A 2-state Markov chain has transition matrix $P = \begin{bmatrix} 1 - \alpha & \alpha \\ \beta & 1 - \beta \end{bmatrix}$ with $\alpha = 0.2, \beta = 0.6$. Find $\pi$ and the entropy rate $H(\mathcal{X})$ in bits.

**Solution:**
1. Detailed balance: $\pi_1 \alpha = \pi_2 \beta \implies 0.2 \pi_1 = 0.6 \pi_2 \implies \pi_1 = 3 \pi_2$, so $\pi = [0.75, \; 0.25]$.
2. Row entropies:
   - $H(\text{row } 1) = H_2(0.2) = -0.2\log_2(0.2) - 0.8\log_2(0.8) \approx 0.7219$ bits.
   - $H(\text{row } 2) = H_2(0.6) = -0.6\log_2(0.6) - 0.4\log_2(0.4) \approx 0.9710$ bits.
3. Entropy rate: $H(\mathcal{X}) = 0.75(0.7219) + 0.25(0.9710) \approx 0.7842$ bits/step (less than $H(X_1) = H_2(0.75) = 0.8113$ bits!).

---

### Type 2: Random Walk on a Weighted Undirected Graph
**Problem:** Find the entropy rate of a random walk on a triangle graph (3 nodes, every node connected to the other 2 with equal weight $1$).

**Solution:**
Here each node has degree $2$ ($|E| = 3$, sum of degrees $= 2|E| = 6$).
Stationary distribution is uniform $\pi = [1/3, 1/3, 1/3]$, and from each node you jump uniformly to 2 neighbors ($P_{ij} = 1/2$).
So $H(\mathcal{X}) = \sum_{i=1}^3 \frac{1}{3} \log_2(2) = 1.0$ bit/step!
