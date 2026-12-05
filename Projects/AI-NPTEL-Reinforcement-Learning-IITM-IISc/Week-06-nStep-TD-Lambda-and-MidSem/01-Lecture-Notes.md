# Week 06: $n$-Step Bootstrapping, $TD(\lambda)$ & Eligibility Traces

> **Navigation:** [← Week 05](../Week-05-Temporal-Difference-Learning/01-Lecture-Notes.md) | [Course Home](../README.md) | [Week 06 Mid-Sem Exam](./02-Weekly-Quiz-and-Solutions.md) | [PyTorch Lab](./week06_td_lambda_pytorch.py)

---

## 1. Intuition & Motivation: The Credit Assignment Spectrum

Suppose you play 20 moves in chess and win.
- **TD(0)** only updates move 19 from move 20's value, so credit from the final win takes *many episodes* to propagate back to move 1.
- **Monte Carlo** propagates the win all the way back to move 1 immediately, *but* suffers high variance from all 20 moves' randomness.

Can we get **fast multi-step credit propagation** without waiting for episode termination or suffering full MC variance? Yes: **$n$-Step TD** and **$TD(\lambda)$**!

---

## 2. Key Idea & Visual Spectrum

```text
TD(0) [1-step] ◄──── n-Step TD (n = 2, 4, 8...) ────► Monte Carlo [∞-step]
 (Low Variance,                                         (High Variance,
  High Init Bias)                                        Zero Init Bias)
```

- **$n$-Step Return:** $G_{t:t+n} \triangleq R_{t+1} + \gamma R_{t+2} + \dots + \gamma^{n-1} R_{t+n} + \gamma^n V(S_{t+n})$.
- **$TD(\lambda)$:** Instead of picking a single $n$, **geometrically average ALL $n$-step returns** simultaneously using $\lambda \in [0, 1]$!

---

## 3. Rigorous Mathematical Formulation & Derivations

### 3.1 The Forward View ($\lambda$-Return)
For $\lambda \in [0, 1)$, define the $\lambda$-return $G_t^\lambda$:

$$
G_t^\lambda \triangleq (1 - \lambda) \sum_{n=1}^{\infty} \lambda^{n-1} G_{t:t+n}
$$

For an episodic task terminating at step $T$, all $n \ge T - t$ equal the full MC return $G_t$, so the geometric tail sums to $\lambda^{T - t - 1}$:

$$
G_t^\lambda = (1 - \lambda) \sum_{n=1}^{T-t-1} \lambda^{n-1} G_{t:t+n} + \lambda^{T-t-1} G_t
$$

- $\lambda = 0 \implies G_t^0 = G_{t:t+1}$ (**TD(0)**).
- $\lambda = 1 \implies G_t^1 = G_t$ (**Monte Carlo**).

### 3.2 The Backward View (Eligibility Traces — Online $O(1)$ Memory!)
The forward view is **acausal** (it looks into the future $t+1, t+2, \dots, T$). The **backward view** achieves the *exact same offline update* in real time using an **Eligibility Trace** $E_t(s)$ that tracks "how eligible each state is for credit right now":
- **Accumulating Trace:** $E_t(s) = \gamma \lambda E_{t-1}(s) + \mathbb{I}(S_t = s)$ *(can exceed 1 on repeated visits)*.
- **Replacing Trace:** $E_t(s) = \begin{cases} 1 & \text{if } S_t = s \\ \gamma \lambda E_{t-1}(s) & \text{otherwise} \end{cases}$ *(capped at 1)*.
- **Dutch Trace (True Online $TD(\lambda)$, van Seijen & Sutton 2014):** Achieves exact equivalence to the truncated $\lambda$-return *at every single online step*!

At every step $t$, broadcast the 1-step TD error $\delta_t = R_{t+1} + \gamma V(S_{t+1}) - V(S_t)$ to **all** states:

$$
V(s) \leftarrow V(s) + \alpha \, \delta_t \, E_t(s) \qquad \forall s \in \mathcal{S}
$$

---

## 4. Worked Numericals (Step-by-Step)

### Numerical 1: Forward-View $\lambda$-Return
Episode of length $T = 2$: $s_0 \xrightarrow{r_1 = 2} s_1 \xrightarrow{r_2 = 6} \text{Terminal}$, $\gamma = 0.5, \lambda = 0.4$, $V(s_0) = 1.0, V(s_1) = 4.0$.
1. $G_{0:1} = r_1 + \gamma V(s_1) = 2 + 0.5(4.0) = \mathbf{4.0}$.
2. $G_{0:2} = G_0 = r_1 + \gamma r_2 = 2 + 0.5(6) = \mathbf{5.0}$.
3. $G_0^\lambda = (1 - 0.4) G_{0:1} + 0.4 G_{0:2} = 0.6(4.0) + 0.4(5.0) = 2.4 + 2.0 = \mathbf{4.4}$.

### Numerical 2: Accumulating vs. Replacing Trace
State $s_0$ is visited at $t = 0, s_1$ at $t = 1, s_0$ at $t = 2$, with $\gamma = 0.8, \lambda = 0.5$ ($\gamma\lambda = 0.4$):
- **Accumulating:** $E_0(s_0) = 1.0 \to E_1(s_0) = 0.4 \to E_2(s_0) = 0.4(0.4) + 1 = \mathbf{1.16}$.
- **Replacing:** $E_0(s_0) = 1.0 \to E_1(s_0) = 0.4 \to E_2(s_0) = \mathbf{1.00}$.

---

### Numerical 3: 2-Step TD Target ($n=2$)

Along trajectory $S_0 \xrightarrow{r_1=2} S_1 \xrightarrow{r_2=4} S_2$, we have $\gamma = 0.5$, $V(S_0) = 1.0, V(S_1) = 3.0, V(S_2) = 8.0$, and $\alpha = 0.5$. Compute the 2-step return $G_{0:2}$ and updated $V(S_0)$.

**Solution:**
1. $G_{0:2} = r_1 + \gamma r_2 + \gamma^2 V(S_2) = 2 + 0.5(4) + (0.5)^2(8.0) = 2 + 2 + 2 = \mathbf{6.0}$.
2. Update: $V(S_0) \leftarrow 1.0 + 0.5(6.0 - 1.0) = 1.0 + 2.5 = \mathbf{3.5}$.

---

## 5. Pitfalls & Summary Checklist
- **Pitfall:** Assuming accumulating traces are always better than replacing traces; when a state is visited repeatedly in a loop, accumulating traces can blow up $> 1$ and destabilize updates if $\alpha$ isn't small.
- [ ] Can you derive why $(1-\lambda)\sum_{n=1}^\infty \lambda^{n-1} = 1$?
- [ ] What is the difference between Forward View and Backward View $TD(\lambda)$?
