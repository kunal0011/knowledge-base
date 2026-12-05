# Chapters 6–8: Deep Feedforward Networks, Regularization & Optimization

## 1. Beginner Intuition
- **Why Depth Works (Ch 6):** Solving XOR is impossible for a single linear hyperplane, but a 2-layer ReLU network folds the input space so the two classes become linearly separable.
- **Regularization (Ch 7):** Any modification to a learning algorithm intended to reduce its *generalization error* (not its training error) is regularization — including L1/L2 penalties, Dropout, Early Stopping, Bagging, and **Adversarial Training**.
- **Optimization Challenges (Ch 8):** Unlike convex problems, deep neural nets have **saddle points** (more common than local minima in high dimensions!), **ill-conditioned Hessians** (ravines), and **cliffs** (exploding gradients).

## 2. Core Mathematics

### 2.1 L1 vs. L2 Regularization (Quadratic Approximation)
Expanding the unregularized loss around $\mathbf{w}^*$: $\hat{J}(\mathbf{w}) = J(\mathbf{w}^*) + \frac{1}{2}(\mathbf{w}-\mathbf{w}^*)^\top \mathbf{H} (\mathbf{w}-\mathbf{w}^*)$.
- **L2 ($\frac{\alpha}{2}\|\mathbf{w}\|^2$):** Along eigenvector $i$ with eigenvalue $\lambda_i$, $\tilde{w}_i = \frac{\lambda_i}{\lambda_i + \alpha} w_i^*$. Directions with small curvature ($\lambda_i \ll \alpha$) are shrunk strongly toward $0$!
- **L1 ($\alpha \|\mathbf{w}\|_1$):** Soft-thresholding drives weak weights to **exact zero** (sparsity):
  $$\tilde{w}_i = \text{sign}(w_i^*)\max\!\left(|w_i^*| - \frac{\alpha}{H_{ii}},\, 0\right)\quad (\text{for diagonal } \mathbf{H}).$$

### 2.2 Adversarial Examples (FGSM)
Goodfellow et al. (2015) showed linear behavior in high dimensions makes networks vulnerable to tiny perturbations $\boldsymbol{\eta}$ aligned with the sign of the gradient:
$$\mathbf{x}_{\text{adv}} = \mathbf{x} + \epsilon \, \text{sign}\big(\nabla_{\mathbf{x}} J(\boldsymbol{\theta}, \mathbf{x}, y)\big).$$
Even if each pixel changes by only $\epsilon$, the dot product $\mathbf{w}^\top \boldsymbol{\eta}$ grows linearly with dimension $d$ as $\epsilon d \|\mathbf{w}\|_1 / d$!

### 2.3 Adaptive Optimizers (RMSProp & Adam)
- **RMSProp:** Uses an exponentially decaying moving average of squared gradients $\mathbf{r}_t = \rho \mathbf{r}_{t-1} + (1-\rho)\mathbf{g}_t \odot \mathbf{g}_t$ so learning doesn't stop prematurely like AdaGrad.
- **Gradient Clipping:** If $\|\mathbf{g}\| > c$, rescale $\mathbf{g} \leftarrow \frac{c}{\|\mathbf{g}\|}\mathbf{g}$ to survive steep loss cliffs.

---

## 3. Step-by-Step "Trivial" Details Explained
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
