# Chapters 9–11: Function Approximation & The Deadly Triad

> **Reference:** Sutton & Barto, *RL*, Ch. 9–11  
> **Solved Numericals:** [02-Solved-Numericals.md](02-Solved-Numericals.md) | **Lab:** [ch09_11_func_approx.py](ch09_11_func_approx.py)

---

## 1. Semi-Gradient TD(0) with Linear Function Approximation

Parameterize $\hat{v}(s, w) = w^\top x(s)$. Because the TD target $U_t = R_{t+1} + \gamma \hat{v}(S_{t+1}, w)$ itself depends on $w$, **semi-gradient** TD ignores $\nabla_w U_t$ (stop-gradient!):

$$
w_{t+1} = w_t + \alpha \big[ R_{t+1} + \gamma \hat{v}(S_{t+1}, w_t) - \hat{v}(S_t, w_t) \big] \nabla_w \hat{v}(S_t, w_t)
$$

*On-policy linear TD(0) converges* to the TD fixed point $w_{\text{TD}}$ (within $\frac{1}{1-\gamma}$ of best linear fit).

---

## 2. The Deadly Triad (Chapter 11)

Instability and **divergence to $\infty$** can happen whenever **all three** of these combine:
1. **Function Approximation** (generalizing across states via $w$).
2. **Bootstrapping** (updating targets using estimates, like TD/DP instead of MC).
3. **Off-Policy Training** (updating from a distribution different from the target policy $\pi$).

**Baird's Counterexample** proves even simple linear off-policy TD(0) diverges to $\infty$! *(Modern Deep RL uses Target Networks + Replay Buffers + Double/Clipped Q to stabilize this.)*

---

## 3. Step-by-Step "Trivial" Details Explained

- **Why is TD(0) called *semi*-gradient instead of true gradient?**
  True gradient of $\frac{1}{2}(R_{t+1} + \gamma \hat{v}(S_{t+1}, w) - \hat{v}(S_t, w))^2$ would multiply by $(\nabla \hat{v}(S_t) - \gamma \nabla \hat{v}(S_{t+1}))$. Dropping $-\gamma \nabla \hat{v}(S_{t+1})$ gives a **semi-gradient** update that is not a gradient of *any* scalar objective, yet converges on-policy to the Bellman fixed point!
