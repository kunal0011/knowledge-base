# Chapters 9–11: Function Approximation & The Deadly Triad

| Field | Details |
| :--- | :--- |
| **Module** | [Sutton & Barto RL Index](../README.md) |
| **Book Chapters** | Ch. 9 (On-policy Prediction with Approximation), Ch. 10 (Control), Ch. 11 (Off-policy Methods with Approximation) |
| **Prerequisites** | [Ch 7–8 n-Step & Dyna](../Ch07-08-nStep-Bootstrapping-and-Dyna/01-Chapter-Notes.md), [Linear Algebra](../../AI-Linear-Algebra-Gilbert-Strang/README.md) |
| **Companion Lab** | [ch09_11_func_approx.py](ch09_11_func_approx.py) |
| **Solved Numericals** | [02-Solved-Numericals.md](02-Solved-Numericals.md) |
| **Key Concepts** | Linear value approximation $\hat{v}(s, \mathbf{w})$, Semi-gradient TD(0), TD fixed point, Deadly Triad, Baird's counterexample |

---

## 1. Chapter Overview & Visual Architecture

Chapters 9–11 scale RL from small lookup tables to huge or continuous state spaces using parameterized function approximation $\hat{v}(s, \mathbf{w})$. While **on-policy** linear semi-gradient TD(0) converges reliably, combining **function approximation, bootstrapping, and off-policy training** creates the **Deadly Triad**, which can cause parameters $\mathbf{w}$ to diverge to $\infty$.

```mermaid
flowchart TD
    FA["1. Function Approximation (Generalize via w)"] --> DT{"The Deadly Triad (All 3 Present)"}
    BS["2. Bootstrapping (TD / DP Targets)"] --> DT
    OP["3. Off-Policy Training (Target != Behavior)"] --> DT
    DT --> DIV["Potential Divergence to Infinity (Baird's Counterexample)"]
    DT --> STAB["Deep RL Stabilizers (Target Net, Replay Buffer, Double Q)"]
```

---

## 2. Beginner Intuition ("Why This Exists")

Tabular RL stores a separate number for every state—impossible when states are $84 \times 84$ pixels or continuous robot joint angles. Instead, we parameterize a compact weight vector $\mathbf{w} \in \mathbb{R}^d$ ($d \ll |\mathcal{S}|$) so similar states share features and generalize.

The catch is **coupling**: updating $\mathbf{w}$ for state $s$ changes $\hat{v}(s', \mathbf{w})$ for *other* states $s'$ too! When you bootstrap off those moving estimates while sampling from an off-policy distribution, the updates can amplify weights without bound instead of contracting.

---

## 3. Core Mathematics & Derivations

### 3.1 Semi-Gradient TD(0) with Linear Function Approximation

Let $\mathbf{w}_t \in \mathbb{R}^d$ be the weight vector and $\mathbf{x}(s) \in \mathbb{R}^d$ be the feature vector for state $s$. Parameterize the value estimate as:

$$
\hat{v}(s, \mathbf{w}) = \mathbf{w}^\top \mathbf{x}(s)
$$

Because the TD target $U_t = R_{t+1} + \gamma \hat{v}(S_{t+1}, \mathbf{w}_t)$ itself depends on $\mathbf{w}_t$, **semi-gradient** TD ignores $\nabla_{\mathbf{w}} U_t$ (a stop-gradient):

$$
\mathbf{w}_{t+1} = \mathbf{w}_t + \alpha \big[ R_{t+1} + \gamma \hat{v}(S_{t+1}, \mathbf{w}_t) - \hat{v}(S_t, \mathbf{w}_t) \big] \nabla_{\mathbf{w}} \hat{v}(S_t, \mathbf{w}_t)
$$

For linear approximation ($\nabla_{\mathbf{w}} \hat{v}(s, \mathbf{w}) = \mathbf{x}(s)$), **on-policy** linear TD(0) converges to the **TD fixed point** $\mathbf{w}_{\text{TD}}$, whose mean-squared value error satisfies:

$$
\overline{\text{VE}}(\mathbf{w}_{\text{TD}}) \le \frac{1}{1 - \gamma} \min_{\mathbf{w}} \overline{\text{VE}}(\mathbf{w})
$$

where $\overline{\text{VE}}(\mathbf{w}) = \sum_{s \in \mathcal{S}} \mu(s) \big[v_\pi(s) - \hat{v}(s, \mathbf{w})\big]^2$ is weighted by the on-policy stationary distribution $\mu(s)$.

### 3.2 The Deadly Triad (Chapter 11)

Instability and **divergence to $\infty$** can happen whenever **all three** of these combine:
1. **Function Approximation** (generalizing across states via $\mathbf{w} \in \mathbb{R}^d$).
2. **Bootstrapping** (updating targets using estimates, like TD/DP instead of MC).
3. **Off-Policy Training** (updating from a behavior distribution $b$ different from the target policy $\pi$).

**Baird's Counterexample** proves that even simple linear off-policy TD(0) diverges to $\infty$! *(Modern Deep RL uses Target Networks, Replay Buffers, and Double/Clipped Q to stabilize this in practice.)*

### 3.3 Step-by-Step "Trivial" Details Explained

**Why is TD(0) called *semi*-gradient instead of true gradient?**

Taking the true gradient of the squared Bellman error objective $\frac{1}{2}\big(R_{t+1} + \gamma \hat{v}(S_{t+1}, \mathbf{w}) - \hat{v}(S_t, \mathbf{w})\big)^2$ by the chain rule would multiply the TD error by $\big(\nabla_{\mathbf{w}} \hat{v}(S_t, \mathbf{w}) - \gamma \nabla_{\mathbf{w}} \hat{v}(S_{t+1}, \mathbf{w})\big)$. Dropping $-\gamma \nabla_{\mathbf{w}} \hat{v}(S_{t+1}, \mathbf{w})$ gives a **semi-gradient** update that is not the gradient of *any* scalar objective—yet it converges on-policy to $\mathbf{w}_{\text{TD}}$!

---

## 4. Algorithms, Failure Modes & Edge Cases

### Algorithm: Linear Semi-Gradient TD(0)
1. Initialize $\mathbf{w} \in \mathbb{R}^d$ (e.g., $\mathbf{w} = \mathbf{0}$).
2. For each step $t$:
   - Observe transition $(S_t, R_{t+1}, S_{t+1})$ under policy $\pi$.
   - Compute TD error $\delta_t = R_{t+1} + \gamma \mathbf{w}^\top \mathbf{x}(S_{t+1}) - \mathbf{w}^\top \mathbf{x}(S_t)$ (with $\mathbf{x}(\text{terminal}) = \mathbf{0}$).
   - Update $\mathbf{w} \leftarrow \mathbf{w} + \alpha \delta_t \mathbf{x}(S_t)$.

### Failure Modes & Edge Cases
- **Deadly Triad Divergence:** In Baird's 7-state star MDP, off-policy linear TD(0) with $\gamma = 0.99$ drives $\Vert \mathbf{w}_t \Vert_2 \to \infty$ for *any* $\alpha > 0$. Removing any one of the three triad ingredients (e.g., using MC instead of bootstrapping, or on-policy sampling) restores stability.
- **Scale Sensitivity of Step Size $\alpha$:** If features $\mathbf{x}(s)$ have large norm $\Vert \mathbf{x}(s) \Vert_2^2$, a fixed $\alpha$ overshoots; normalize $\alpha$ by $\Vert \mathbf{x}(s) \Vert_2^2$ (e.g., $\alpha / d$ for tile coding with $d$ active tilings).
- **Continuing Tasks & Average Reward:** In continuing control with function approximation (Ch. 10), discounting can break policy improvement ordering; use the **average-reward** formulation $R_{t+1} - \bar{R}$ instead of $\gamma$.

---

## 5. Lab & Companion Walkthrough

- **Python Lab ([ch09_11_func_approx.py](ch09_11_func_approx.py)):** Executes a 1-step linear semi-gradient TD(0) update with $\mathbf{w} = [1.0, 2.0]^\top$, $\mathbf{x}_t = [1, 0]^\top$, $\mathbf{x}_{t+1} = [0, 1]^\top$, verifying $\mathbf{w}_{\text{new}} = [1.3, 2.0]^\top$.
- **Solved Numericals ([02-Solved-Numericals.md](02-Solved-Numericals.md)):** Derives the exact same semi-gradient weight update step by step.

---

## 6. Summary, Key Takeaways & Navigation

- **Linear function approximation** $\hat{v}(s, \mathbf{w}) = \mathbf{w}^\top \mathbf{x}(s)$ enables generalization across large state spaces.
- **Semi-gradient TD(0)** drops the target gradient $-\gamma \nabla_{\mathbf{w}} \hat{v}(S_{t+1}, \mathbf{w})$ and converges on-policy within $\frac{1}{1-\gamma}$ of the best linear fit.
- **The Deadly Triad** (Function Approximation + Bootstrapping + Off-Policy) can diverge to $\infty$, motivating target networks, replay buffers, and gradient-TD methods.

← [Previous: Ch 7–8 n-Step & Dyna](../Ch07-08-nStep-Bootstrapping-and-Dyna/01-Chapter-Notes.md) | [Module Index](../README.md) | [Next: Ch 12–13 Eligibility Traces & Policy Gradients](../Ch12-13-Eligibility-Traces-and-Policy-Gradients/01-Chapter-Notes.md) →
