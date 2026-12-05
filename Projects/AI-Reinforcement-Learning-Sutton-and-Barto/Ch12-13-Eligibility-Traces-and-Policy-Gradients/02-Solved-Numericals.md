# Chapters 12–13: Solved Numericals

> **Notes:** [01-Chapter-Notes.md](01-Chapter-Notes.md) | **Lab:** [ch12_13_policy_grad.py](ch12_13_policy_grad.py)

---

### Type 1: Softmax Policy Gradient $\nabla_\theta \ln \pi_\theta(a \mid s)$
**Problem:** Let $\pi_\theta(a \mid s) = \frac{e^{\theta^\top \phi(s, a)}}{\sum_b e^{\theta^\top \phi(s, b)}}$. Derive $\nabla_\theta \ln \pi_\theta(a \mid s)$ and evaluate for 2 actions with $\pi = [0.7, 0.3]$, $\phi(s, a_1) = [1, 0]^\top$, $\phi(s, a_2) = [0, 1]^\top$, when $A_t = a_1$ and $G_t - b = +2$.

**Solution:**
- $\ln \pi_\theta(a \mid s) = \theta^\top \phi(s, a) - \ln \sum_b e^{\theta^\top \phi(s, b)}$.
- Differentiate: $\nabla_\theta \ln \pi_\theta(a \mid s) = \phi(s, a) - \sum_b \pi_\theta(b \mid s) \phi(s, b) = \phi(s, a) - \mathbb{E}_\pi[\phi(s, \cdot)]$!
- Numerically: $\mathbb{E}_\pi[\phi] = 0.7[1, 0]^\top + 0.3[0, 1]^\top = [0.7, 0.3]^\top$.
- $\nabla_\theta \ln \pi_\theta(a_1 \mid s) = [1, 0]^\top - [0.7, 0.3]^\top = [0.3, -0.3]^\top$.
- Gradient step ($\alpha = 0.1$, advantage $+2$): $\Delta \theta = 0.1(2)[0.3, -0.3]^\top = [0.06, -0.06]^\top$ (boosts $a_1$, lowers $a_2$!).
