# Chapters 9–11: Solved Numericals

> **Notes:** [01-Chapter-Notes.md](01-Chapter-Notes.md) | **Lab:** [ch09_11_func_approx.py](ch09_11_func_approx.py)

---

### Type 1: Linear Semi-Gradient TD(0) Step
**Problem:** Given $\hat{v}(s, w) = w^\top x(s)$ with $w = [1, 2]^\top$, $x(S_t) = [1, 0]^\top$, $x(S_{t+1}) = [0, 1]^\top$, $R_{t+1} = 3$, $\gamma = 0.5$, $\alpha = 0.1$. Compute $w_{t+1}$.

**Solution:**
- $\hat{v}(S_t, w) = 1$, $\hat{v}(S_{t+1}, w) = 2$.
- TD error $\delta_t = 3 + 0.5(2) - 1 = 3$.
- Semi-gradient update: $w_{t+1} = [1, 2]^\top + 0.1(3)[1, 0]^\top = [1.3, 2.0]^\top$.
