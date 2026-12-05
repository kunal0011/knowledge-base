# Week 04: Weekly Quiz & Detailed Solutions

> **Topic:** Optimizers, Momentum, NAG, AdaGrad, RMSProp, Adam, AdamW & Curvature  
> **Instructions:** Solve all 6 questions before expanding the solutions.

---

### Question 1
Why does **AdaGrad** often stop learning prematurely when training deep neural networks?
- (A) It uses a fixed learning rate with no decay.
- (B) Its accumulated squared gradient denominator $\mathbf{G}_t = \sum_{i=1}^t \mathbf{g}_i^2$ increases monotonically, causing the effective learning rate to shrink toward $0$.
- (C) It ignores the sign of the gradient.
- (D) It requires computing the full Hessian matrix at every step.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
Because $\mathbf{g}_i^2 \ge 0$, $\mathbf{G}_t = \mathbf{G}_{t-1} + \mathbf{g}_t^2$ never decreases. In non-convex deep learning optimization that runs for thousands of iterations, $\sqrt{\mathbf{G}_t}$ grows unboundedly, driving the effective step size $\frac{\eta}{\sqrt{\mathbf{G}_t} + \epsilon} \to 0$. RMSProp and Adam fix this by replacing the cumulative sum with an exponential moving average (EMA).

</details>

---

### Question 2
What is the primary mathematical difference between **Adam with $L_2$ regularization** and **AdamW**?
- (A) AdamW removes the bias-correction terms $1 - \beta_1^t$ and $1 - \beta_2^t$.
- (B) AdamW applies weight decay $-\eta\lambda\theta_t$ directly to the weights *outside* the adaptive $\frac{1}{\sqrt{\hat{\mathbf{v}}_t}}$ scaling, whereas $L_2$ adds $\lambda\theta_t$ into the gradient before scaling.
- (C) AdamW uses $\ell_1$ regularization instead of $\ell_2$.
- (D) AdamW replaces $\mathbf{v}_t$ with the exact Hessian diagonal.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
In Adam+$L_2$, $\mathbf{g}_t^{\text{total}} = \mathbf{g}_t + \lambda\theta_t$ is scaled by $1/\sqrt{\hat{\mathbf{v}}_t}$, so weights with large gradient history receive weaker decay. AdamW decouples weight decay: $\theta_{t+1} = (1 - \eta\lambda)\theta_t - \eta \frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t} + \epsilon}$, ensuring uniform proportional shrinkage across all weights.

</details>

---

### Question 3 (Numerical)
For a scalar parameter $\theta_0 = 2.0$ optimized with **Adam** ($\eta = 0.1, \beta_1 = 0.9, \beta_2 = 0.99, \epsilon = 0$, $m_0 = v_0 = 0$), suppose the gradient at step $t = 1$ is $g_1 = -3.0$. What is $\theta_1$?

<details>
<summary>Show Solution</summary>

**Correct Answer:** **`2.1`**

**Step-by-Step Explanation:**
1. $m_1 = 0.9(0) + 0.1(-3.0) = -0.3 \implies \hat{m}_1 = \frac{-0.3}{1 - 0.9} = -3.0$.
2. $v_1 = 0.99(0) + 0.01((-3.0)^2) = 0.09 \implies \hat{v}_1 = \frac{0.09}{1 - 0.99} = 9.0$.
3. Update:

$$
\theta_1 = \theta_0 - \eta \frac{\hat{m}_1}{\sqrt{\hat{v}_1}} = 2.0 - 0.1 \times \frac{-3.0}{3.0} = 2.0 + 0.1 = 2.1
$$

Notice a remarkable property of Adam at $t=1$: $\frac{\hat{m}_1}{\sqrt{\hat{v}_1}} = \text{sign}(g_1)$, so the first step always has magnitude $\eta$!

</details>

---

### Question 4 (Numerical)
A smooth quadratic function $f(\mathbf{w}) = \frac{1}{2}\mathbf{w}^T H \mathbf{w}$ has Hessian eigenvalues $\{50, 10, 2, 0.5\}$. What is the **condition number** $\kappa(H)$, and what is the **maximum step size** $\eta$ for which Gradient Descent remains stable (convergent)?

<details>
<summary>Show Solution</summary>

**Correct Answer:** **$\kappa(H) = 100$, $\eta < 0.04$**

**Step-by-Step Explanation:**
- Condition number: $\kappa(H) = \frac{\lambda_{\max}}{\lambda_{\min}} = \frac{50}{0.5} = 100$.
- Stability requires $|1 - \eta \lambda_{\max}| < 1 \iff 0 < \eta < \frac{2}{\lambda_{\max}} = \frac{2}{50} = 0.04$.

</details>

---

### Question 5
How does **Nesterov Accelerated Gradient (NAG)** differ from **Classical (Polyak) Momentum**?
- (A) NAG evaluates the gradient at the "lookahead" position $\theta_t - \eta\beta\mathbf{v}_{t-1}$ rather than at $\theta_t$.
- (B) NAG uses a different momentum parameter for every coordinate.
- (C) NAG stores the last 10 gradients explicitly in a buffer.
- (D) NAG does not require a learning rate $\eta$.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(A)**

**Step-by-Step Explanation:**
Classical momentum computes $\nabla \mathcal{L}(\theta_t)$ *before* applying the momentum velocity $\beta\mathbf{v}_{t-1}$. NAG first applies the momentum step to reach the lookahead point $\tilde{\theta}_t = \theta_t - \eta\beta\mathbf{v}_{t-1}$, evaluates $\nabla \mathcal{L}(\tilde{\theta}_t)$ there, and then corrects the velocity—dampening oscillations before overshooting.

</details>

---

### Question 6
In a $d$-dimensional deep neural network with $d = 10^6$, why are **saddle points** overwhelmingly more common than poor local minima among critical points ($\nabla \mathcal{L} = \mathbf{0}$)?
- (A) Because the loss function is always linear.
- (B) Because a local minimum requires *all* $d$ eigenvalues of the Hessian to be positive, which is exponentially unlikely compared to having mixed positive and negative eigenvalues.
- (C) Because ReLU networks have no critical points.
- (D) Because SGD always converges to the global minimum in 1 epoch.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
At a critical point $\nabla \mathcal{L} = \mathbf{0}$, if each of the $d$ Hessian eigenvalues has a non-trivial probability of being negative or positive, the probability that *all* $d$ eigenvalues share the positive sign vanishes exponentially as $O(2^{-d})$. Most critical points at high loss values are therefore saddle points with negative curvature escape directions (Dauphin et al., 2014).

</details>
