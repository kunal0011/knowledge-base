# Chapters 6–8: Deep Feedforward Networks, Regularization & Optimization

| Field | Details |
|---|---|
| **Module** | [Deep Learning — Goodfellow, Bengio & Courville](../README.md) |
| **Book Chapters** | Part II, Chapters 6–8 (Deep Feedforward Networks, Regularization for Deep Learning, Optimization for Training Deep Models) |
| **Prerequisites** | [Ch 1–5: Applied Math & ML Basics](../Ch01-05-Applied-Math-and-ML-Basics/01-Chapter-Notes.md), [Convex Optimization](../../AI-Convex-Optimization-Boyd-Vandenberghe/README.md) |
| **Companion Lab** | [ch06_08_opt_reg.py](ch06_08_opt_reg.py) |
| **Solved Numericals** | [02-Solved-Numericals.md](02-Solved-Numericals.md) |
| **Key Concepts** | XOR representation, backpropagation, L1/L2 shrinkage, Dropout, FGSM adversarial examples, saddle points, RMSProp, Adam, gradient clipping |

---

## 1. Chapter Overview & Visual Architecture

Chapters 6–8 form the core toolkit for training deep neural networks. Chapter 6 shows how depth and nonlinear activations compose simple functions to solve non-linearly-separable tasks like XOR and computes gradients via backpropagation; Chapter 7 introduces regularization techniques that trade training bias for lower generalization error; Chapter 8 diagnoses and solves non-convex optimization pathologies such as saddle points, ravines, and gradient cliffs.

```mermaid
flowchart LR
    X["Input x in R^(B x d)"] --> H["Hidden Layer: h = ReLU(x W1^T + b1)"]
    H --> Y["Output Layer: y = h W2^T + b2"]
    Y --> L["Regularized Loss: J + Omega(W)"]
    L --> BP["Backpropagation: Compute dJ/dW"]
    BP --> OPT["Adaptive Optimizer (Adam / RMSProp + Clipping)"]
    OPT --> H
```

---

## 2. Beginner Intuition ("Why This Exists")

- **Why Depth Works (Ch 6):** Solving XOR is impossible for a single linear hyperplane, but a 2-layer ReLU network folds the input space so the two classes become linearly separable.
- **Regularization (Ch 7):** Any modification to a learning algorithm intended to reduce its *generalization error* (not its training error) is regularization — including L1/L2 penalties, Dropout, Early Stopping, Bagging, and **Adversarial Training**.
- **Optimization Challenges (Ch 8):** Unlike convex problems, deep neural nets have **saddle points** (far more common than local minima in high dimensions), **ill-conditioned Hessians** (narrow ravines), and **cliffs** (exploding gradients).

---

## 3. Core Mathematics & Derivations

### 3.1 L1 vs. L2 Regularization (Quadratic Approximation)

For a network layer $\mathbf{h} = \phi(\mathbf{X}\mathbf{W}^\top + \mathbf{b})$ with $\mathbf{X} \in \mathbb{R}^{B \times d_{\text{in}}}$, $\mathbf{W} \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$, and flattened parameter vector $\mathbf{w} \in \mathbb{R}^p$, expand the unregularized loss around its optimum $\mathbf{w}^*$:

$$
\hat{J}(\mathbf{w}) = J(\mathbf{w}^*) + \frac{1}{2}(\mathbf{w}-\mathbf{w}^*)^\top \mathbf{H} (\mathbf{w}-\mathbf{w}^*), \qquad \mathbf{H} \in \mathbb{R}^{p \times p}.
$$

- **L2 ($\frac{\alpha}{2}\Vert \mathbf{w} \Vert_2^2$):** Along eigenvector $i$ of $\mathbf{H}$ with eigenvalue $\lambda_i$, $\tilde{w}_i = \frac{\lambda_i}{\lambda_i + \alpha} w_i^*$. Directions with small curvature ($\lambda_i \ll \alpha$) are shrunk strongly toward $0$.
- **L1 ($\alpha \Vert \mathbf{w} \Vert_1$):** Soft-thresholding drives weak weights to **exact zero** (sparsity):

$$
\tilde{w}_i = \text{sign}(w_i^*)\max\!\left(|w_i^*| - \frac{\alpha}{H_{ii}},\, 0\right)\quad (\text{for diagonal } \mathbf{H}).
$$

### 3.2 Adversarial Examples (FGSM)

Goodfellow et al. (2015) showed linear behavior in high dimensions makes networks vulnerable to tiny perturbations $\mathbf{\eta} \in \mathbb{R}^{d}$ aligned with the sign of the input gradient:

$$
\mathbf{x}_{\text{adv}} = \mathbf{x} + \epsilon \, \text{sign}\big(\nabla_{\mathbf{x}} J(\mathbf{\theta}, \mathbf{x}, y)\big).
$$

Even if each pixel changes by only $\epsilon$, the dot product $\mathbf{w}^\top \mathbf{\eta}$ grows linearly with dimension $d$ as $\epsilon d \Vert \mathbf{w} \Vert_1 / d$.

### 3.3 Adaptive Optimizers (RMSProp & Adam)

- **RMSProp:** Maintains an exponentially decaying moving average of squared gradients $\mathbf{r}_t \in \mathbb{R}^p$ so learning does not stall prematurely like AdaGrad:

$$
\mathbf{r}_t = \rho \mathbf{r}_{t-1} + (1 - \rho)\mathbf{g}_t \odot \mathbf{g}_t, \qquad \mathbf{\theta}_{t+1} = \mathbf{\theta}_t - \frac{\epsilon}{\sqrt{\mathbf{r}_t + \delta}} \odot \mathbf{g}_t.
$$

- **Gradient Clipping:** If $\Vert \mathbf{g} \Vert_2 > c$, rescale $\mathbf{g} \leftarrow \frac{c}{\Vert \mathbf{g} \Vert_2}\mathbf{g}$ to survive steep loss cliffs without catapulting out of the basin.

### 3.4 Step-by-Step "Trivial" Details Explained

1. **Why can a 2-layer ReLU net solve XOR?**
   For $x_1, x_2 \in \{0, 1\}$, let $h_1 = \max(0, x_1 + x_2)$ and $h_2 = \max(0, x_1 + x_2 - 1)$.
   - $(0,0) \to h=(0,0) \implies h_1 - 2h_2 = 0$.
   - $(0,1),(1,0) \to h=(1,0) \implies h_1 - 2h_2 = 1$.
   - $(1,1) \to h=(2,1) \implies h_1 - 2h_2 = 0$.
   The hidden layer maps $(1,1)$ onto the same output value as $(0,0)$!
2. **Why are saddle points far more common than local minima in high dimensions?**
   At a critical point ($\nabla J = \mathbf{0}$) in $d$ dimensions, all $d$ eigenvalues of the Hessian must be $> 0$ for a local minimum. If each eigenvalue independently has probability $1/2$ of being positive, the chance of a true local minimum is $(1/2)^d$ — exponentially tiny!
3. **Why does Early Stopping act like L2 regularization?**
   Starting from $\mathbf{w}_0 = \mathbf{0}$, taking $\tau$ steps of gradient descent with step size $\epsilon$ on a quadratic moves $\mathbf{w}_\tau$ along eigenvector $i$ by $1 - (1 - \epsilon\lambda_i)^\tau$, which suppresses small-$\lambda_i$ directions in the exact same way L2 does, with effective $\alpha \approx \frac{1}{\tau \epsilon}$!

---

## 4. Algorithms, Failure Modes & Edge Cases

### 4.1 Adam Update with Bias Correction

Given gradient $\mathbf{g}_t \in \mathbb{R}^p$, decay rates $\beta_1 = 0.9, \beta_2 = 0.999$, and $\delta = 10^{-8}$:
1. $\mathbf{s}_t = \beta_1 \mathbf{s}_{t-1} + (1 - \beta_1)\mathbf{g}_t$ (first moment).
2. $\mathbf{r}_t = \beta_2 \mathbf{r}_{t-1} + (1 - \beta_2)(\mathbf{g}_t \odot \mathbf{g}_t)$ (second moment).
3. Bias-correct: $\hat{\mathbf{s}}_t = \frac{\mathbf{s}_t}{1 - \beta_1^t}$, $\hat{\mathbf{r}}_t = \frac{\mathbf{r}_t}{1 - \beta_2^t}$.
4. Update: $\mathbf{\theta}_{t+1} = \mathbf{\theta}_t - \epsilon \frac{\hat{\mathbf{s}}_t}{\sqrt{\hat{\mathbf{r}}_t} + \delta}$.

### 4.2 Failure Modes & Edge Cases

- **Dead ReLUs:** Large negative weight updates push pre-activations $< 0$ for all inputs, yielding zero gradient permanently. Mitigate with careful initialization (He init), moderate learning rates, or LeakyReLU/GELU.
- **Saturating Sigmoid/Tanh Outputs:** Without cross-entropy loss, saturating units have $\sigma'(z) \approx 0$, stalling early-layer learning. Pair sigmoid/softmax outputs with log-likelihood losses so $\exp$ and $\log$ cancel.
- **Dropout Train/Eval Mismatch:** Leaving dropout active at test time introduces random variance; forgetting to scale activations (or using inverted dropout during training) biases output magnitudes by $1/p_{\text{keep}}$.
- **AdamW vs. Coupled L2:** Coupling L2 weight decay directly into $\mathbf{g}_t$ inside Adam scales the penalty inversely with $\sqrt{\hat{\mathbf{r}}_t}$, weakening regularization on large-gradient weights. Use decoupled weight decay (AdamW).

---

## 5. Lab & Companion Walkthrough

- **Companion Lab ([ch06_08_opt_reg.py](ch06_08_opt_reg.py)):** Verifies the exact 2-layer ReLU XOR network, compares L1 soft-thresholding against L2 eigenvalue shrinkage, and demonstrates FGSM linear perturbation growth in high dimensions.
- **Solved Numericals ([02-Solved-Numericals.md](02-Solved-Numericals.md)):** Provides worked step-by-step arithmetic for XOR hidden activations, L1/L2 closed-form shrinkage, and FGSM perturbation norms.

---

## 6. Summary, Key Takeaways & Navigation

- **Depth creates compositional representations:** Hidden layers fold input space so non-linearly-separable problems become linearly separable.
- **Regularization targets generalization:** L2 shrinks low-curvature directions, L1 induces exact sparsity, and early stopping implicitly mimics L2.
- **High-dimensional loss surfaces are dominated by saddle points:** Adaptive second-moment methods (RMSProp/Adam) and gradient clipping stabilize non-convex optimization.

← [Previous: Ch 1–5 Applied Math & ML Basics](../Ch01-05-Applied-Math-and-ML-Basics/01-Chapter-Notes.md) | [Module Index](../README.md) | [Next: Ch 9–10 CNNs & Sequence Modeling](../Ch09-10-CNNs-and-RNNs/01-Chapter-Notes.md) →
