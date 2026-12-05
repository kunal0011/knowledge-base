# Chapters 7–8: $n$-Step Bootstrapping & Dyna Planning

> **Reference:** Sutton & Barto, *RL*, Ch. 7–8  
> **Solved Numericals:** [02-Solved-Numericals.md](02-Solved-Numericals.md) | **Lab:** [ch07_08_dyna.py](ch07_08_dyna.py)

---

## 1. $n$-Step Bootstrapping (Chapter 7)

Unifies TD(0) ($n = 1$) and Monte Carlo ($n = \infty$):

$$
G_{t:t+n} = R_{t+1} + \gamma R_{t+2} + \dots + \gamma^{n-1} R_{t+n} + \gamma^n V_{t+n-1}(S_{t+n})
$$

Intermediate $n$ (e.g. $n = 4$ or $8$) almost always beats both $n = 1$ (too short-sighted) and $n = \infty$ (too noisy)!

---

## 2. Planning & Learning Unified: Dyna-Q (Chapter 8)

- **Model-Free:** Direct experience $(S, A, R, S')$ updates $Q(S, A)$ directly.
- **Model-Based:** Direct experience also updates a learned model $\text{Model}(S, A) \leftarrow (R, S')$; then between real steps, the agent runs $n$ **planning** updates on simulated experiences sampled from the model!

---

## 3. Step-by-Step "Trivial" Details Explained

- **Why does $G_{t:t+n}$ have error reduction property?**
  The worst-case error of $G_{t:t+n}$ is bounded by $\gamma^n \max_s |V(s) - v_\pi(s)|$ — every extra real step shrinks the bootstrap bias by another factor of $\gamma$!
