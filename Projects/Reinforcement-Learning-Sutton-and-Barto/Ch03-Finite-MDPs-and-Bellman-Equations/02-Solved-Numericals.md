# Chapter 3: Solved Numericals

> **Notes:** [01-Chapter-Notes.md](01-Chapter-Notes.md) | **Lab:** [ch03_mdp_bellman.py](ch03_mdp_bellman.py)

---

### Type 1: Exact Bellman Expectation Solution via Linear System
**Problem:** A 2-state MDP ($\gamma = 0.5$) under fixed policy $\pi$: from $s_1$, prob $0.5$ to $s_1$ (reward $2$) and $0.5$ to $s_2$ (reward $0$); from $s_2$, prob $1.0$ to $s_1$ (reward $4$). Solve $v_\pi = (I - \gamma P_\pi)^{-1} r_\pi$.

**Solution:**
$P_\pi = \begin{bmatrix} 0.5 & 0.5 \\ 1.0 & 0.0 \end{bmatrix}$, expected immediate rewards $r_\pi = \begin{bmatrix} 0.5(2) + 0.5(0) \\ 1.0(4) \end{bmatrix} = \begin{bmatrix} 1 \\ 4 \end{bmatrix}$.
- $I - 0.5 P_\pi = \begin{bmatrix} 0.75 & -0.25 \\ -0.50 & 1.00 \end{bmatrix}$, $\det = 0.75 - 0.125 = 0.625$.
- Solve: $v_\pi(s_2) = 4 + 0.5 v_\pi(s_1) \implies 0.75 v_1 - 0.25(4 + 0.5 v_1) = 1 \implies 0.625 v_1 = 2 \implies v_1 = 3.2$, $v_2 = 5.6$.
