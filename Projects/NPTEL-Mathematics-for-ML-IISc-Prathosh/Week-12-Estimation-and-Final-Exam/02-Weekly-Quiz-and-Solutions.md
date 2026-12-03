# Week 12: Weekly Quiz & Final Comprehensive Exam

> **Topic:** MLE, MAP, Fisher Information, Cramér-Rao Bound & Course-Wide Synthesis (Weeks 01–12)  
> **Instructions:** Solve all 6 questions before expanding the solutions.

---

### Question 1
Minimizing the negative log-likelihood $\min_\theta -\frac{1}{N}\sum_{i=1}^N \log p_\theta(\mathbf{x}_i)$ as $N \to \infty$ is asymptotically equivalent to minimizing which divergence?
- (A) Reverse KL $D_{\text{KL}}(p_\theta \| p_{\text{data}})$
- (B) Forward KL $D_{\text{KL}}(p_{\text{data}} \| p_\theta)$
- (C) Jensen-Shannon divergence $D_{\text{JS}}(p_{\text{data}} \| p_\theta)$
- (D) Total Variation distance

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
By the Law of Large Numbers, $-\frac{1}{N}\sum_i \log p_\theta(\mathbf{x}_i) \to \mathbb{E}_{p_{\text{data}}}[-\log p_\theta(\mathbf{x})] = H(p_{\text{data}}) + D_{\text{KL}}(p_{\text{data}} \| p_\theta)$. Since $H(p_{\text{data}})$ does not depend on $\theta$, MLE minimizes Forward KL $D_{\text{KL}}(p_{\text{data}} \| p_\theta)$.

</details>

---

### Question 2
In **MAP estimation**, placing an independent zero-mean **Laplace prior** $p(\theta_j) = \frac{1}{2b}\exp\left(-\frac{|\theta_j|}{b}\right)$ on the parameters $\theta \in \mathbb{R}^d$ corresponds to which regularizer?
- (A) $L_2$ (Ridge) regularization
- (B) $L_1$ (Lasso) regularization
- (C) Dropout regularization
- (D) Spectral norm regularization

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
Taking the negative log-prior gives $-\sum_{j=1}^d \log p(\theta_j) = \frac{1}{b}\sum_{j=1}^d |\theta_j| + d\log(2b) = \frac{1}{b}\|\theta\|_1 + \text{const}$, which is exact $L_1$ regularization! (A Gaussian prior gives $\|\theta\|_2^2$, i.e. $L_2$.)

</details>

---

### Question 3 (Numerical)
For $N = 100$ i.i.d. samples from $X_i \sim \mathcal{N}(\mu, \sigma^2)$ with known variance $\sigma^2 = 9$, compute the **Fisher Information** $\mathcal{I}_N(\mu)$ and the **Cramér-Rao Lower Bound (CRLB)** on the variance of any unbiased estimator $\hat{\mu}$ of $\mu$.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **$\mathcal{I}_{100}(\mu) = \frac{100}{9} \approx 11.11$, $\text{CRLB} = 0.09$**

**Step-by-Step Explanation:**
1. For 1 sample: $\ln p_\mu(x) = -\frac{1}{2}\ln(2\pi\sigma^2) - \frac{(x - \mu)^2}{2\sigma^2}$.
2. $\frac{\partial^2 \ln p_\mu}{\partial \mu^2} = -\frac{1}{\sigma^2} \implies \mathcal{I}_1(\mu) = -\mathbb{E}\left[-\frac{1}{\sigma^2}\right] = \frac{1}{\sigma^2} = \frac{1}{9}$.
3. For $N = 100$ i.i.d. samples: $\mathcal{I}_{100}(\mu) = 100 \times \frac{1}{9} = \frac{100}{9} \approx 11.111$.
4. CRLB: $\text{Var}(\hat{\mu}) \ge \frac{1}{\mathcal{I}_{100}(\mu)} = \frac{9}{100} = 0.09$ (achieved by $\bar{X}_{100}$!).

</details>

---

### Question 4 (Numerical)
You flip a coin $N = 8$ times and observe $k = 6$ Heads and $2$ Tails. Using a uniform prior $\text{Beta}(1, 1)$ vs. a symmetric prior $\text{Beta}(3, 3)$, what are $\hat{\theta}_{\text{MLE}}$ and $\hat{\theta}_{\text{MAP}}$ (under $\text{Beta}(3, 3)$)?

<details>
<summary>Show Solution</summary>

**Correct Answer:** **$\hat{\theta}_{\text{MLE}} = 0.75$, $\hat{\theta}_{\text{MAP}} = \frac{2}{3} \approx 0.6667$**

**Step-by-Step Explanation:**
- **MLE** (and MAP under uniform $\text{Beta}(1, 1)$): $\hat{\theta}_{\text{MLE}} = \frac{k}{N} = \frac{6}{8} = 0.75$.
- **MAP** under $\text{Beta}(3, 3)$: Posterior is $\text{Beta}(3 + 6, 3 + 2) = \text{Beta}(9, 5)$. Its mode is:

$$
\hat{\theta}_{\text{MAP}} = \frac{9 - 1}{9 + 5 - 2} = \frac{8}{12} = \frac{2}{3} \approx 0.6667
$$

</details>

---

### Question 5 (Course-Wide Synthesis — Linear Algebra & Optimization)
Why does **Ridge Regression** $\min_{\mathbf{w}} \frac{1}{2}\|A\mathbf{w} - \mathbf{b}\|_2^2 + \frac{\lambda}{2}\|\mathbf{w}\|_2^2$ ($\lambda > 0$) simultaneously solve **three** problems from Weeks 01–07?
- (A) It makes $A^T A + \lambda I$ strictly positive definite (invertible even if $m < n$), makes the objective $\lambda$-strongly convex (guaranteeing linear GD convergence), and shrinks small singular-value directions in SVD.
- (B) It forces $\mathbf{w}$ to be sparse with exact zeros.
- (C) It makes the loss non-convex so GD explores more local minima.
- (D) It eliminates the need for matrix multiplication.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(A)**

**Step-by-Step Explanation:**
1. **Linear Algebra (Weeks 01–04):** $A^T A + \lambda I$ shifts all eigenvalues $\sigma_i^2 \to \sigma_i^2 + \lambda > 0$, making it invertible and filtering noise via $\frac{\sigma_i}{\sigma_i^2 + \lambda}$ in SVD!
2. **Convexity (Week 07):** $\nabla^2 f = A^T A + \lambda I \succeq \lambda I \succ 0$, guaranteeing $\lambda$-strong convexity and linear GD convergence.

</details>

---

### Question 6 (Course-Wide Synthesis — Probability & Information Theory)
Which identity connects **KL Divergence**, **Cross-Entropy**, **Mutual Information**, and **Fisher Information**?
- (A) $D_{\text{KL}}(p_\theta \| p_{\theta + d\theta}) \approx \frac{1}{2} d\theta^T \mathcal{I}(\theta) d\theta$ (the Fisher Information Matrix is the Hessian / local Riemannian metric of KL divergence!)
- (B) $I(X; Y) = H(X) + H(Y)$ always
- (C) $D_{\text{KL}}(P \| Q) = H(P) - H(P, Q)$
- (D) $\text{CRLB} = \mathcal{I}(\theta)$

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(A)**

**Step-by-Step Explanation:**
Taylor expanding $D_{\text{KL}}(p_\theta \| p_{\theta + d\theta})$ around $d\theta = 0$ gives zero value and zero first derivative, and its second-order term is $\frac{1}{2} d\theta^T \mathcal{I}(\theta) d\theta$! This unifies Information Theory (Week 11), Statistics (Week 12), and Natural Policy Gradients / TRPO in RL!

</details>
