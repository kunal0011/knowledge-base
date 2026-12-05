# Week 04: Optimizers, Momentum, Adaptive Learning Rates, and Loss Curvature

> **Course:** Deep Learning (IIT Madras — Prof. Mitesh Khapra NPTEL Style)  
> **Prerequisites:** [Week 03: Backpropagation & Losses](../Week-03-Backpropagation-and-Losses/01-Lecture-Notes.md)  
> **Companion Lab:** [week04_optimizers_pytorch.py](week04_optimizers_pytorch.py)

---

## 1. Intuition & Motivation (101 Story)

Imagine walking blindfolded down a narrow, steep-walled canyon (a **ravine**) whose floor slopes gently toward a lake:
- In the **steep cross-canyon direction**, the slope is huge, so standard Gradient Descent $\theta_{t+1} = \theta_t - \eta \nabla \mathcal{L}(\theta_t)$ takes giant steps and **oscillates wildly** from wall to wall.
- If you shrink $\eta$ to stop the oscillation, progress along the **gentle canyon floor** slows to a crawl!

This is the classic **ill-conditioned Hessian** problem ($\kappa = \lambda_{\max}/\lambda_{\min} \gg 1$). Modern optimizers solve it in two complementary ways:
1. **Momentum & Nesterov (NAG):** Give the ball *mass* so cross-canyon oscillations cancel out while steady along-canyon gradients accumulate velocity.
2. **Adaptive Per-Parameter Scaling (AdaGrad, RMSProp, Adam, AdamW):** Divide each parameter's step by the square root of its historical squared gradients—shrinking steps in steep/noisy directions and boosting steps in flat directions!

---

## 2. Key Idea & Geometric Interpretation

### 2.1 Why Gradient Descent Oscillates in Ill-Conditioned Valleys
For a quadratic loss $f(\mathbf{w}) = \frac{1}{2}\mathbf{w}^T H \mathbf{w}$ where $H \succ 0$ has eigenvalues $\lambda_1 \ge \dots \ge \lambda_d > 0$:
- Gradient descent along eigen-direction $i$ updates $w_{t+1, i} = (1 - \eta \lambda_i) w_{t, i}$.
- Stability in the steepest direction requires $|1 - \eta \lambda_{\max}| < 1 \implies \eta < \frac{2}{\lambda_{\max}}$.
- At the optimal fixed step $\eta^* = \frac{2}{\lambda_{\max} + \lambda_{\min}}$, the contraction rate in the flattest direction is $\frac{\kappa - 1}{\kappa + 1}$, where $\kappa = \frac{\lambda_{\max}}{\lambda_{\min}}$ is the **condition number**. When $\kappa = 10^4$, GD needs $O(\kappa)$ steps!

### 2.2 Classical Momentum vs. Nesterov Accelerated Gradient (NAG)
- **Heavy-Ball Momentum:** Compute gradient at current position $\theta_t$, update velocity $v_t = \beta v_{t-1} + \nabla \mathcal{L}(\theta_t)$, then step $\theta_{t+1} = \theta_t - \eta v_t$.
- **Nesterov (Lookahead) Momentum:** First take the momentum jump $\tilde{\theta}_t = \theta_t - \eta \beta v_{t-1}$ ("look where you're going to land"), *then* evaluate the gradient $\nabla \mathcal{L}(\tilde{\theta}_t)$ and correct! This lookahead acts as a predictive brake before overshooting a valley wall, improving convex convergence from $O(1/T)$ to $O(1/T^2)$.

### 2.3 Saddle Points vs. Local Minima in High Dimensions
In $d = 10^7$ dimensions, for a critical point ($\nabla \mathcal{L} = \mathbf{0}$) to be a true local minimum, **all** $10^7$ eigenvalues of the Hessian $H$ must be positive! If each eigenvalue is randomly positive or negative with probability $1/2$, the chance of a local minimum is $(1/2)^{10^7} \approx 0$—almost every critical point in high-dimensional deep nets is a **saddle point** (Dauphin et al., 2014). Noise in **Mini-Batch SGD** naturally helps escape saddle points.

---

## 3. Mathematical Formulation & Complete Derivations

### 3.1 Momentum & NAG Equations
**Classical (Polyak) Momentum:**

$$
\mathbf{v}_t = \beta \mathbf{v}_{t-1} + \nabla_\theta \mathcal{L}(\theta_t), \qquad \theta_{t+1} = \theta_t - \eta \mathbf{v}_t
$$

Unrolling $\mathbf{v}_t = \sum_{k=0}^{t-1} \beta^k \mathbf{g}_{t-k}$ shows it is an exponentially weighted sum of past gradients with effective window $\frac{1}{1 - \beta}$ (for $\beta = 0.9$, $\frac{1}{1 - 0.9} = 10\times$ amplification along consistent directions).

**Nesterov Accelerated Gradient (NAG):**

$$
\mathbf{v}_t = \beta \mathbf{v}_{t-1} + \nabla_\theta \mathcal{L}(\theta_t - \eta \beta \mathbf{v}_{t-1}), \qquad \theta_{t+1} = \theta_t - \eta \mathbf{v}_t
$$

### 3.2 AdaGrad, RMSProp, and Adam
Let $\mathbf{g}_t = \nabla_\theta \mathcal{L}(\theta_t)$ and $\mathbf{g}_t^2 = \mathbf{g}_t \odot \mathbf{g}_t$:

1. **AdaGrad (Duchi et al., 2011):** Accumulates *all* past squared gradients:

$$
\mathbf{G}_t = \mathbf{G}_{t-1} + \mathbf{g}_t^2, \qquad \theta_{t+1} = \theta_t - \frac{\eta}{\sqrt{\mathbf{G}_t} + \epsilon} \odot \mathbf{g}_t
$$

   *Flaw:* $\mathbf{G}_t$ grows monotonically forever, shrinking the effective learning rate $\to 0$ and stopping learning prematurely in deep nets.

2. **RMSProp (Hinton, 2012):** Replaces cumulative sum with an **Exponential Moving Average (EMA)**:

$$
\mathbf{v}_t = \beta \mathbf{v}_{t-1} + (1 - \beta)\mathbf{g}_t^2, \qquad \theta_{t+1} = \theta_t - \frac{\eta}{\sqrt{\mathbf{v}_t} + \epsilon} \odot \mathbf{g}_t
$$

3. **Adam (Kingma & Ba, 2015):** Combines **first moment** (momentum $\mathbf{m}_t$) + **second moment** (RMSProp $\mathbf{v}_t$) + **bias correction**:

$$
\mathbf{m}_t = \beta_1 \mathbf{m}_{t-1} + (1 - \beta_1)\mathbf{g}_t, \qquad \mathbf{v}_t = \beta_2 \mathbf{v}_{t-1} + (1 - \beta_2)\mathbf{g}_t^2
$$

   **Why Bias Correction is Needed:** Because $\mathbf{m}_0 = \mathbf{0}$ and $\mathbf{v}_0 = \mathbf{0}$, at early steps $t$ the EMAs are biased toward zero! Let's derive the exact correction for $\mathbf{v}_t$:

$$
\mathbf{v}_t = (1 - \beta_2)\sum_{i=1}^t \beta_2^{t-i} \mathbf{g}_i^2
$$

   Assuming stationary second moment $\mathbb{E}[\mathbf{g}_i^2] = \boldsymbol{\mu}_2$:

$$
\mathbb{E}[\mathbf{v}_t] = \boldsymbol{\mu}_2 (1 - \beta_2)\sum_{i=1}^t \beta_2^{t-i} = \boldsymbol{\mu}_2 (1 - \beta_2)\frac{1 - \beta_2^t}{1 - \beta_2} = \boldsymbol{\mu}_2 (1 - \beta_2^t)
$$

   Dividing by $(1 - \beta_2^t)$ yields an **unbiased** estimate:

$$
\hat{\mathbf{m}}_t = \frac{\mathbf{m}_t}{1 - \beta_1^t}, \qquad \hat{\mathbf{v}}_t = \frac{\mathbf{v}_t}{1 - \beta_2^t}, \qquad \theta_{t+1} = \theta_t - \frac{\eta}{\sqrt{\hat{\mathbf{v}}_t} + \epsilon} \odot \hat{\mathbf{m}}_t
$$

### 3.3 Why AdamW (Decoupled Weight Decay) Matters (Loshchilov & Hutter, 2019)
In standard SGD, $L_2$ regularization $\frac{\lambda}{2}\|\theta\|_2^2$ adds $\lambda\theta_t$ to $\mathbf{g}_t$, giving $\theta_{t+1} = (1 - \eta\lambda)\theta_t - \eta \mathbf{g}_t^{\text{loss}}$.
In **Adam with $L_2$**, adding $\lambda\theta_t$ to $\mathbf{g}_t$ gets divided by $\sqrt{\hat{\mathbf{v}}_t}$! Weights with large historical gradients get *less* regularization. **AdamW** decouples weight decay from the adaptive gradient step:

$$
\theta_{t+1} = (1 - \eta \lambda)\theta_t - \frac{\eta}{\sqrt{\hat{\mathbf{v}}_t} + \epsilon} \odot \hat{\mathbf{m}}_t
$$

---

## 4. Research Context & Landmark Papers

| Paper | Authors & Year | Key Contribution |
| :--- | :--- | :--- |
| **On the Importance of Initialization and Momentum** | Sutskever et al. (2013) | Showed NAG + good init matches second-order Hessian-free methods. |
| **Adam** | Kingma & Ba (2015) | Combined momentum, RMSProp, and zero-init bias correction. |
| **Decoupled Weight Decay Regularization (AdamW)** | Loshchilov & Hutter (2019) | Fixed $L_2$ vs. weight decay mismatch in adaptive optimizers; standard for Transformers. |

---

## 5. Worked Numericals

### Numerical 1: First Two Steps of Adam
Let $\theta_0 = 1.0$, $\eta = 0.1$, $\beta_1 = 0.9$, $\beta_2 = 0.999$, $\epsilon = 10^{-8}$, $m_0 = 0, v_0 = 0$. Suppose at $t = 1$, $g_1 = 2.0$. Compute $\theta_1$.

**Solution:**
1. $m_1 = 0.9(0) + 0.1(2.0) = 0.2$
2. $v_1 = 0.999(0) + 0.001(2.0^2) = 0.004$
3. Bias-corrected moments:

$$
\hat{m}_1 = \frac{0.2}{1 - 0.9^1} = 2.0, \qquad \hat{v}_1 = \frac{0.004}{1 - 0.999^1} = 4.0
$$

4. Update:

$$
\theta_1 = 1.0 - 0.1 \times \frac{2.0}{\sqrt{4.0} + 10^{-8}} \approx 1.0 - 0.1(1.0) = 0.9
$$

Notice how without bias correction, $\frac{m_1}{\sqrt{v_1}} = \frac{0.2}{\sqrt{0.004}} \approx 3.16$ would have caused an artificial $3.16\times$ overshoot on step 1!

### Numerical 2: GD Convergence Rate & Condition Number
A quadratic loss has Hessian eigenvalues $\lambda_{\max} = 100$ and $\lambda_{\min} = 1$. What is the maximum stable learning rate $\eta_{\max}$ for GD, and what is the condition number $\kappa$?

**Solution:**
- Condition number: $\kappa = \frac{\lambda_{\max}}{\lambda_{\min}} = \frac{100}{1} = 100$.
- Maximum stable learning rate: $\eta < \frac{2}{\lambda_{\max}} = \frac{2}{100} = 0.02$.

---

### Numerical 3: Heavy-Ball Momentum vs. Nesterov Lookahead Step

Let $\theta_0 = 4.0$, $v_0 = 1.0$, $\beta = 0.9$, $\eta = 0.1$, and gradient $g(\theta) = 2\theta$ (for $f(\theta) = \theta^2$). Compare $\theta_1$ under Heavy-Ball Momentum vs. Nesterov Accelerated Gradient (NAG).

**Solution:**
- **Heavy-Ball:** $g(\theta_0) = 2(4) = 8.0 \implies v_1 = 0.9(1.0) + 8.0 = 8.9 \implies \theta_1 = 4.0 - 0.1(8.9) = \mathbf{3.11}$.
- **NAG:** Lookahead $\tilde{\theta}_0 = \theta_0 - \eta\beta v_0 = 4.0 - 0.1(0.9)(1.0) = 3.91$. Gradient at lookahead: $g(3.91) = 7.82 \implies v_1 = 0.9(1.0) + 7.82 = 8.72 \implies \theta_1 = 4.0 - 0.1(8.72) = \mathbf{3.128}$.

### Numerical 4: Adam+$L_2$ vs. AdamW Effective Decay

Suppose parameter $w_t = 2.0$, loss gradient $\hat{m}_t = 0$, historical second moment $\hat{v}_t = 100$, $\eta = 0.01$, and decay $\lambda = 0.1$. Compare the weight shrinkage $\Delta w$ under Adam+$L_2$ vs. AdamW.

**Solution:**
- **Adam+$L_2$:** Adds $\lambda w_t = 0.2$ to gradient, then divides by $\sqrt{100} = 10$: $\Delta w = -0.01 \cdot \frac{0.2}{10} = \mathbf{-0.0002}$.
- **AdamW:** Decoupled decay: $\Delta w = -\eta\lambda w_t = -0.01(0.1)(2.0) = \mathbf{-0.0020}$ ($10\times$ stronger uniform decay!).

---

## 6. Common Pitfalls & Summary Checklist

- **Pitfall 1 — Using $L_2$ instead of Weight Decay in Adam:** Always use `torch.optim.AdamW` rather than `Adam(..., weight_decay=...)` when training Transformers or regularized deep nets.
- **Pitfall 2 — Linear Scaling Rule for Batch Size:** When multiplying mini-batch size by $k$, scale the learning rate by $k$ (for SGD) or $\sqrt{k}$ (often for Adam) and use linear LR warmup to stabilize early steps.

**Checklist:**
- [ ] Derive Adam's bias correction factors $(1 - \beta_1^t)$ and $(1 - \beta_2^t)$.
- [ ] Explain the difference between Heavy-Ball Momentum and Nesterov lookahead, and between Adam+$L_2$ and AdamW.
- [ ] Run [week04_optimizers_pytorch.py](week04_optimizers_pytorch.py) to compare SGD, Momentum, NAG, RMSProp, Adam, and AdamW on a Rosenbrock/ill-conditioned valley.
