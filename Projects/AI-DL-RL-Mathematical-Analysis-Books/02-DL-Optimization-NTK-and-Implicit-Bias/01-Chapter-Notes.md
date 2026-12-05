# Chapter 02 (DL Math Analysis): Neural Tangent Kernel (NTK), Lazy vs. Feature Regime, and Implicit Bias of GD

> **Books & References:**
> - Bishop & Bishop, *Deep Learning: Foundations and Concepts* (2024), Ch. 7–8 (Optimization & Generalization)
> - Simon J. D. Prince, *Understanding Deep Learning* (2023), Ch. 6–8
> - Jacot, Gabriel & Hongler (2018), *Neural Tangent Kernel: Convergence and Generalization in Neural Networks*
> - Soudry et al. (2018), *The Implicit Bias of Gradient Descent on Separable Data*
> **Companion Lab:** [ch02_ntk_implicit_bias_pytorch.py](ch02_ntk_implicit_bias_pytorch.py)

---

## 1. Intuition & Motivation (The Overparameterization Paradox)

Deep neural networks have far more parameters $P$ than training examples $N$ ($P \gg N$), and their loss $\mathcal{L}(\theta)$ is wildly **non-convex**. Two fundamental questions arise:
1. **Optimization:** Why does simple Gradient Descent reliably drive training loss to **zero** instead of getting stuck in bad local minima?
2. **Generalization (Without Explicit Regularization):** If infinitely many parameter vectors $\theta$ achieve zero training error, why does GD pick one that generalizes well instead of memorizing noise?

Two landmark mathematical theories answer these questions:
- **Neural Tangent Kernel (NTK):** At large width $m \to \infty$, weights stay so close to $\theta_0$ that the network linearizes around $\theta_0$, turning training into **convex kernel regression** with a deterministic kernel $\Theta_0$!
- **Implicit Bias of GD:** Even with zero weight decay, Gradient Descent has a hidden preference—converging to the **minimum-$\ell_2$-norm** interpolator under MSE, and to the **maximum-margin SVM** direction under Logistic/Cross-Entropy loss!

---

## 2. Rigorous Mathematical Formulations & Complete Proofs

### 2.1 Derivation of the Neural Tangent Kernel (NTK) ODE
Consider a scalar-output network $f_\theta(\mathbf{x})$ trained with gradient flow $\frac{d\theta_t}{dt} = -\nabla_\theta \mathcal{L}(\theta_t)$ on MSE loss $\mathcal{L}(\theta) = \frac{1}{2}\sum_{i=1}^N \big(f_\theta(\mathbf{x}_i) - y_i\big)^2$.
Let $\mathbf{f}_t = [f_{\theta_t}(\mathbf{x}_1), \dots, f_{\theta_t}(\mathbf{x}_N)]^T \in \mathbb{R}^N$ and let $J_{\theta_t} \in \mathbb{R}^{N \times P}$ be the Jacobian $(J_{\theta_t})_{i, p} = \frac{\partial f_{\theta_t}(\mathbf{x}_i)}{\partial \theta_p}$.
1. **Parameter dynamics:**
   $$\frac{d\theta_t}{dt} = -\nabla_\theta \mathcal{L}(\theta_t) = -J_{\theta_t}^T (\mathbf{f}_t - \mathbf{y})$$
2. **Function-space dynamics (chain rule):**
   $$\frac{d\mathbf{f}_t}{dt} = J_{\theta_t} \frac{d\theta_t}{dt} = -\underbrace{\big(J_{\theta_t} J_{\theta_t}^T\big)}_{\Theta_t \in \mathbb{R}^{N \times N}} (\mathbf{f}_t - \mathbf{y})$$
Here $\Theta_t(\mathbf{x}_i, \mathbf{x}_j) = \langle \nabla_\theta f_{\theta_t}(\mathbf{x}_i),\, \nabla_\theta f_{\theta_t}(\mathbf{x}_j) \rangle$ is the **empirical NTK**.

**The Infinite-Width (Lazy) Limit (Jacot et al., 2018):**
Under NTK parameterization ($W^{(l)} \sim \frac{1}{\sqrt{m}}\mathcal{N}(0, 1)$), as width $m \to \infty$:
1. At initialization, $\Theta_0$ converges in probability to a **deterministic** PSD kernel $\Theta_\infty$ (independent of random seed!).
2. During training, each parameter moves by $O(1/\sqrt{m}) \to 0$, so $\Theta_t \to \Theta_\infty$ stays **constant** throughout training!
3. The ODE becomes linear with constant matrix $\Theta_\infty \succ 0$:
   $$\mathbf{f}_t - \mathbf{y} = e^{-\Theta_\infty t}(\mathbf{f}_0 - \mathbf{y}) \implies \|\mathbf{f}_t - \mathbf{y}\|_2 \le e^{-\lambda_{\min}(\Theta_\infty) t} \|\mathbf{f}_0 - \mathbf{y}\|_2 \xrightarrow{t \to \infty} 0$$
   And for any test point $\mathbf{x}_*$, the converged network equals **exact Kernel Ridge Regression** (with $\lambda \to 0^+$) using kernel $\Theta_\infty$!

*Crucial Caveat (Lazy vs. Feature Learning):* Standard `muP` / finite-width networks *do* evolve $\Theta_t$ during training (**feature learning**), outperforming fixed-kernel NTK on vision and language tasks.

### 2.2 Implicit Bias of GD: Minimum-Norm (MSE)
Consider overparameterized linear regression $X \in \mathbb{R}^{N \times P}$ ($P > N$) with $\mathcal{L}(\mathbf{w}) = \frac{1}{2}\|X\mathbf{w} - \mathbf{y}\|_2^2$.
At every step of GD starting from $\mathbf{w}_0 = \mathbf{0}$:
$$\mathbf{w}_{t+1} = \mathbf{w}_t - \eta X^T(X\mathbf{w}_t - \mathbf{y})$$
By induction, $\mathbf{w}_t \in \mathcal{C}(X^T) = \mathcal{N}(X)^\perp$ for all $t \ge 0$!
Since any interpolator $\mathbf{w}$ ($X\mathbf{w} = \mathbf{y}$) decomposes orthogonally as $\mathbf{w} = \mathbf{w}_{\text{row}} + \mathbf{w}_{\text{null}}$ with $\|\mathbf{w}\|_2^2 = \|\mathbf{w}_{\text{row}}\|_2^2 + \|\mathbf{w}_{\text{null}}\|_2^2$, GD converging to $X\mathbf{w}_\infty = \mathbf{y}$ with $\mathbf{w}_\infty \in \mathcal{C}(X^T)$ must have $\mathbf{w}_{\text{null}} = \mathbf{0}$—which is the **unique minimum-$\ell_2$-norm** solution $\mathbf{w}^+ = X^+ \mathbf{y}$!

### 2.3 Implicit Bias of GD: Max-Margin SVM (Logistic Loss, Soudry et al., 2018)
Suppose dataset $\{(\mathbf{x}_i, y_i)\}_{i=1}^N$ ($y_i \in \{+1, -1\}$) is linearly separable and we minimize unregularized logistic loss $\mathcal{L}(\mathbf{w}) = \sum_{i=1}^N \ln\big(1 + e^{-y_i \mathbf{w}^T \mathbf{x}_i}\big)$ with GD.
1. Because $\mathcal{L}(\mathbf{w}) > 0$ for all finite $\mathbf{w}$, GD never stops: $\|\mathbf{w}_t\|_2 \to \infty$ (slowly, as $O(\ln t)$).
2. For large $t$, the gradient $\nabla \mathcal{L}(\mathbf{w}_t) = -\sum_i \frac{e^{-y_i \mathbf{w}_t^T \mathbf{x}_i}}{1 + e^{-y_i \mathbf{w}_t^T \mathbf{x}_i}} y_i \mathbf{x}_i$ is **exponentially dominated** by the points with the **smallest margin** $y_i \mathbf{w}_t^T \mathbf{x}_i$ (the Support Vectors!).
3. **Theorem (Soudry et al., 2018):**
   $$\lim_{t \to \infty} \frac{\mathbf{w}_t}{\|\mathbf{w}_t\|_2} = \frac{\mathbf{w}_{\text{SVM}}}{\|\mathbf{w}_{\text{SVM}}\|_2}, \quad \text{where } \mathbf{w}_{\text{SVM}} = \arg\min_{\mathbf{w}} \frac{1}{2}\|\mathbf{w}\|_2^2 \;\text{ s.t. }\; y_i(\mathbf{w}^T \mathbf{x}_i) \ge 1$$

---

## 3. Worked Numericals

### Numerical 1: NTK Eigenmode Convergence Time
Suppose an NTK matrix $\Theta_0 \in \mathbb{R}^{3 \times 3}$ has eigenvalues $\lambda_1 = 10, \lambda_2 = 2, \lambda_3 = 0.5$.
1. Along eigenmode $\mathbf{u}_1$ ($\lambda_1 = 10$), residual shrinks as $e^{-10 t}$ (drops by $99\%$ at $t \approx 0.46$).
2. Along eigenmode $\mathbf{u}_3$ ($\lambda_3 = 0.5$), residual shrinks as $e^{-0.5 t}$ (needs $t \approx 9.21$ to drop $99\%$—$20\times$ slower!).
*(This explains **Spectral Bias**: neural networks learn low-frequency target components—aligned with top NTK eigenvectors—much faster than high-frequency noise!)*

### Numerical 2: Minimum-Norm Interpolator vs. Arbitrary Interpolator
Suppose $X = [1, 1] \in \mathbb{R}^{1 \times 2}$, $y = 4$. Two interpolators are $\mathbf{w}_A = [4, 0]^T$ and $\mathbf{w}_B = [2, 2]^T$.
- $\|\mathbf{w}_A\|_2^2 = 16$, whereas $\|\mathbf{w}_B\|_2^2 = 8$.
- Since $\nabla \mathcal{L}(\mathbf{w}) = [1, 1]^T (\mathbf{w}^T \mathbf{x} - 4)$, GD from $\mathbf{w}_0 = [0, 0]^T$ stays on the span of $[1, 1]^T$ and converges to $\mathbf{w}_B = [2, 2]^T = X^+ y$!

---

## 4. Common Pitfalls & Summary Checklist

- **Pitfall 1 — Confusing Lazy NTK with Real Deep Learning:** NTK explains *why* overparameterized nets can reach zero loss, but fixed-kernel NTK cannot learn hierarchical representations (feature learning happens in the rich / $\mu$P regime where $\Theta_t$ adapts to data).
- **Pitfall 2 — Non-Zero Initialization $\mathbf{w}_0 \neq \mathbf{0}$:** If $\mathbf{w}_0$ has a component $\mathbf{w}_{0,\text{null}} \in \mathcal{N}(X)$, GD converges to $\mathbf{w}^+ + \mathbf{w}_{0,\text{null}}$ (minimum distance $\|\mathbf{w} - \mathbf{w}_0\|_2$!).

**Checklist:**
- [ ] Derive $\frac{d\mathbf{f}_t}{dt} = -\Theta_t (\mathbf{f}_t - \mathbf{y})$ from gradient flow.
- [ ] Prove GD from $\mathbf{w}_0 = \mathbf{0}$ converges to $X^+\mathbf{y}$ for overparameterized MSE.
- [ ] Run [ch02_ntk_implicit_bias_pytorch.py](ch02_ntk_implicit_bias_pytorch.py) to verify GD min-norm convergence.
