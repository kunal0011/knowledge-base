# Chapter 02 (DL Math Analysis): Neural Tangent Kernel (NTK) and Implicit Bias of Gradient Descent

> **Books & Papers:** Bishop & Bishop (Ch. 7–8), Prince (Ch. 6–7), Jacot et al. (2018 — NTK), Soudry et al. (2018 — Implicit Bias)  
> **Companion Lab:** [ch02_ntk_implicit_bias_pytorch.py](ch02_ntk_implicit_bias_pytorch.py)

---

## 1. Key Intuition (Why Overparameterized Nets Converge & Generalize)

Deep networks are **non-convex** and have millions more parameters than data points ($P \gg N$). Two mathematical theories explain why GD still finds global minima and generalizes:
1. **Neural Tangent Kernel (NTK, Jacot et al., 2018):** As network width $m \to \infty$ under NTK parameterization, weights barely move during training ($\|\theta_t - \theta_0\|_2 \to 0$). Thus $f_\theta(\mathbf{x})$ behaves like its **first-order Taylor expansion** around $\theta_0$—turning non-convex deep learning into **convex Kernel Regression** with kernel $\Theta(\mathbf{x}, \mathbf{x}') = \nabla_\theta f_{\theta_0}(\mathbf{x})^T \nabla_\theta f_{\theta_0}(\mathbf{x}')$!
2. **Implicit Bias of GD:** Even with **zero explicit regularization** ($\lambda = 0$), Gradient Descent on linearly separable data automatically converges in direction to the **Maximum-Margin SVM** solution (for Logistic/Exponential loss) or **Minimum-Norm** solution (for MSE)!

---

## 2. Rigorous Mathematical Formulations & Derivations

### 2.1 Derivation of the Neural Tangent Kernel (NTK) Dynamics
Consider gradient flow $\frac{d\theta_t}{dt} = -\nabla_\theta \mathcal{L}(\theta_t)$ on MSE loss $\mathcal{L}(\theta) = \frac{1}{2}\sum_{i=1}^N (f_{\theta}(\mathbf{x}_i) - y_i)^2$.
By the chain rule, the predictions $\mathbf{f}_t = [f_{\theta_t}(\mathbf{x}_1), \dots, f_{\theta_t}(\mathbf{x}_N)]^T$ evolve as:
$$\frac{d\mathbf{f}_t}{dt} = J_{\theta_t} \frac{d\theta_t}{dt} = -J_{\theta_t} J_{\theta_t}^T (\mathbf{f}_t - \mathbf{y}) = -\Theta_t (\mathbf{f}_t - \mathbf{y})$$
where $J_{\theta_t} \in \mathbb{R}^{N \times P}$ is the parameter Jacobian and **$\Theta_t = J_{\theta_t} J_{\theta_t}^T \in \mathbb{R}^{N \times N}$** is the empirical **Neural Tangent Kernel (NTK)** matrix!
In the infinite-width limit ($m \to \infty$), $\Theta_t \to \Theta_0$ stays **constant** throughout training, giving a closed-form linear ODE:
$$\mathbf{f}_t - \mathbf{y} = e^{-\Theta_0 t} (\mathbf{f}_0 - \mathbf{y}) \xrightarrow{t \to \infty} \mathbf{0}$$
If $\lambda_{\min}(\Theta_0) > 0$, training error converges to **zero** at exponential rate $e^{-\lambda_{\min}(\Theta_0) t}$!

### 2.2 Implicit Bias of GD: Minimum-Norm (MSE) & Max-Margin (Logistic)
- **MSE on Overparameterized Linear Model ($X \in \mathbb{R}^{N \times d}, d > N$):**
  Since $\nabla_{\mathbf{w}} \mathcal{L}(\mathbf{w}) = X^T(X\mathbf{w} - \mathbf{y}) \in \mathcal{C}(X^T) = \text{row space}(X)$, GD initialized at $\mathbf{w}_0 = \mathbf{0}$ **only ever moves inside $\mathcal{C}(X^T)$** (never entering $\mathcal{N}(X)$)! Therefore, when $X\mathbf{w}_\infty = \mathbf{y}$, $\mathbf{w}_\infty$ has zero null-space component, which is the **unique minimum-$\ell_2$-norm interpolator** $\mathbf{w}^+ = X^+ \mathbf{y}$!
- **Logistic / Cross-Entropy on Separable Data (Soudry et al., 2018):**
  As $t \to \infty$, $\|\mathbf{w}_t\|_2 \to \infty$ (logarithmically, $\|\mathbf{w}_t\|_2 \sim \ln t$), and its normalized direction converges to the **Hard-Margin $L_2$ SVM**:
  $$\lim_{t \to \infty} \frac{\mathbf{w}_t}{\|\mathbf{w}_t\|_2} = \frac{\mathbf{w}_{\text{SVM}}}{\|\mathbf{w}_{\text{SVM}}\|_2}$$

---

## 3. Worked Numericals

### Numerical 1: Empirical NTK & Minimum Eigenvalue Decay Rate
Suppose $N = 2$ training points have Jacobian $J = \begin{bmatrix} 1 & 1 & 0 \\ 1 & -1 & 0 \end{bmatrix}$. Compute the NTK matrix $\Theta = J J^T$ and the exponential convergence rate $\lambda_{\min}(\Theta)$.

**Solution:**
$$\Theta = J J^T = \begin{bmatrix} 2 & 0 \\ 0 & 2 \end{bmatrix} \implies \lambda_{\min}(\Theta) = 2$$
So residual error decays as $e^{-2t}$!

---

## 4. Checklist
- [ ] Derive $\frac{d\mathbf{f}_t}{dt} = -\Theta_t (\mathbf{f}_t - \mathbf{y})$ and explain the constant-NTK lazy regime.
- [ ] Prove why GD from $\mathbf{w}_0 = \mathbf{0}$ on overparameterized MSE converges to $X^+ \mathbf{y}$.
- [ ] Run [ch02_ntk_implicit_bias_pytorch.py](ch02_ntk_implicit_bias_pytorch.py) to verify NTK dynamics and GD max-margin / min-norm implicit bias.
