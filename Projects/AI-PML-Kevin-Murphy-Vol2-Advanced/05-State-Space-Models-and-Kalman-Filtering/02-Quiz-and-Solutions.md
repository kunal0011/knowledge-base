# Module 05: Quiz & Detailed Solutions

> **Topic:** HMMs, Forward-Backward, Viterbi & Kalman Filtering  
> **Instructions:** Solve all 4 questions before expanding the solutions.

---

### Question 1
In a **1D Kalman Filter**, if the measurement noise variance $R \to 0$ (perfect sensor), what does the Kalman Gain $K_t = \frac{\sigma_{t\mid t-1}^2}{\sigma_{t\mid t-1}^2 + R}$ approach, and what happens to $\mu_t$?
- (A) $K_t \to 0$, ignoring the measurement $\mathbf{y}_t$
- (B) $K_t \to 1$, setting $\mu_t \to y_t$ (trusting the noiseless sensor completely)
- (C) $K_t \to \infty$
- (D) $K_t = 0.5$

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
When $R \to 0$, $K_t \to \frac{\sigma_{t\mid t-1}^2}{\sigma_{t\mid t-1}^2} = 1$, so $\mu_t = \mu_{t\mid t-1} + 1(y_t - \mu_{t\mid t-1}) = y_t$ and $\sigma_t^2 = (1 - 1)\sigma_{t\mid t-1}^2 = 0$.

</details>

---

### Question 2 (Numerical)
In a Kalman Filter with $A = 1, Q = 2, C = 1, R = 6$, we have $\mu_0 = 4, \sigma_0^2 = 1$. After predicting to $t=1$ and observing $y_1 = 12$, compute the Kalman Gain $K_1$, updated mean $\mu_1$, and updated variance $\sigma_1^2$.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **$K_1 = 1/3$, $\mu_1 = 20/3 \approx 6.667$, $\sigma_1^2 = 2.0$**

**Step-by-Step Explanation:**
1. Predict: $\mu_{1\mid 0} = 4$, $\sigma_{1\mid 0}^2 = 1 + 2 = 3$.
2. Gain: $K_1 = \frac{3}{3 + 6} = \frac{3}{9} = \frac{1}{3}$.
3. Update: $\mu_1 = 4 + \frac{1}{3}(12 - 4) = 4 + \frac{8}{3} = \frac{20}{3} \approx 6.667$, and $\sigma_1^2 = (1 - \frac{1}{3})(3) = 2.0$.

</details>

---

### Question 3
In an **HMM** with $K$ hidden states and sequence length $T$, what is the time complexity of the **Forward-Backward** algorithm (exact marginal inference) and **Viterbi** algorithm (MAP state sequence)?
- (A) $O(K^T)$
- (B) $O(T K^2)$
- (C) $O(T^2 K)$
- (D) $O(T + K)$

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
At each of the $T$ time steps, dynamic programming sums (Forward-Backward) or takes $\max$ (Viterbi) over all $K \times K$ transitions, costing $O(T K^2)$ instead of $O(K^T)$!

</details>

---

### Question 4
What happens to the predicted variance $\Sigma_{t\mid t-1} = A\Sigma_{t-1}A^T + Q$ during the **Predict** step of a Kalman Filter when $A = I$ and $Q \succ 0$?
- (A) Uncertainty strictly increases (process noise adds uncertainty).
- (B) Uncertainty shrinks to zero.
- (C) Uncertainty stays unchanged.
- (D) Uncertainty becomes negative.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(A)**

**Step-by-Step Explanation:**
Time evolution without observations adds process noise $Q \succ 0$, increasing variance ($\Sigma_{t\mid t-1} = \Sigma_{t-1} + Q \succ \Sigma_{t-1}$), whereas the subsequent measurement Update step reduces variance!

</details>
