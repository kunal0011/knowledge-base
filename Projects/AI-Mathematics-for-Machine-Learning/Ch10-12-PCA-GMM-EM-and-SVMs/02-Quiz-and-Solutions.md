# Chapters 10–12: Quiz and Full Solutions

---

## Questions

1. **PCA Variance Retained:** A $4$-dimensional dataset has covariance matrix eigenvalues $\lambda_1 = 9.0, \lambda_2 = 5.0, \lambda_3 = 1.5, \lambda_4 = 0.5$. If we project onto $M = 2$ principal components, what fraction of total variance is retained, and what is the average squared reconstruction error?
2. **High-Dimensional PCA Trick:** Given $N = 50$ centered vectors in $D = 10{,}000$ dimensions, compare the time complexity of eigendecomposing $\frac{1}{N} X^\top X$ vs. $\frac{1}{N} X X^\top$.
3. **GMM Singularity Problem:** Why can maximizing the raw GMM log-likelihood $\log p(X \mid \theta)$ diverge to $+\infty$? Give a concrete example and two standard remedies.
4. **EM Monotonicity via Jensen's Inequality:** Briefly prove why $\log p(X \mid \theta^{(t+1)}) \ge \log p(X \mid \theta^{(t)})$ in each EM step.
5. **SVM Dual & Support Vectors:** In a soft-margin SVM ($C = 10$), a point $x_n$ has dual multiplier $\alpha_n = 10$ and $0 < \alpha_m < 10$ for another point $x_m$. Where do $x_n$ and $x_m$ lie relative to the margin?
6. **Valid Mercer Kernel Check:** Is $k(x, z) = (x^\top z + 1)^2$ on $\mathbb{R}^2$ a valid kernel? Prove it by exhibiting an explicit feature map $\phi(x)$ such that $k(x, z) = \phi(x)^\top \phi(z)$.

---

## Full Solutions

### 1. PCA Variance Retained
Total variance $= \operatorname{tr}(S) = 9.0 + 5.0 + 1.5 + 0.5 = 16.0$.
- Retained variance ($M = 2$): $\frac{9.0 + 5.0}{16.0} = \frac{14.0}{16.0} = 87.5\%$.
- Average squared reconstruction error: $\lambda_3 + \lambda_4 = 1.5 + 0.5 = 2.0$.

### 2. High-Dimensional PCA Trick
- Direct $D \times D$ covariance eigendecomposition: $O(D^3) = O(10^{12})$ operations (infeasible).
- Dual $N \times N$ Gram eigendecomposition: forming $X X^\top$ costs $O(N^2 D) = O(2.5 \times 10^7)$, and eigendecomposing it costs $O(N^3) = O(1.25 \times 10^5)$ — roughly **$40{,}000\times$ faster**!

### 3. GMM Singularity Problem
If component $k$ places its mean $\mu_k = x_i$ on a single data point and shrinks $\Sigma_k = \sigma_k^2 I_D$ with $\sigma_k \to 0$, then $\mathcal{N}(x_i \mid x_i, \sigma_k^2 I_D) = (2\pi \sigma_k^2)^{-D/2} \to +\infty$, driving the total log-likelihood to $+\infty$!
**Remedies:** (1) Add covariance jitter $\Sigma_k \leftarrow \Sigma_k + \epsilon I_D$, or (2) place a conjugate Wishart/Inverse-Wishart prior on $\Sigma_k$ (MAP estimation).

### 4. EM Monotonicity via Jensen's Inequality
For any distribution $q(Z)$:

$$
\log p(X \mid \theta) = \mathcal{L}(q, \theta) + \operatorname{KL}(q(Z) \| p(Z \mid X, \theta))
$$

In the **E-step**, setting $q^{(t)}(Z) = p(Z \mid X, \theta^{(t)})$ makes $\operatorname{KL} = 0$, so $\log p(X \mid \theta^{(t)}) = \mathcal{L}(q^{(t)}, \theta^{(t)})$.
In the **M-step**, $\theta^{(t+1)} = \arg\max_\theta \mathcal{L}(q^{(t)}, \theta)$ ensures $\mathcal{L}(q^{(t)}, \theta^{(t+1)}) \ge \mathcal{L}(q^{(t)}, \theta^{(t)})$.
Since $\operatorname{KL}(q^{(t)} \| p(Z \mid X, \theta^{(t+1)})) \ge 0$, we obtain:

$$
\log p(X \mid \theta^{(t+1)}) \ge \mathcal{L}(q^{(t)}, \theta^{(t+1)}) \ge \mathcal{L}(q^{(t)}, \theta^{(t)}) = \log p(X \mid \theta^{(t)})
$$

### 5. SVM Dual & Support Vectors
By KKT complementary slackness on $0 \le \alpha_i \le C$ and $\xi_i \ge 0$:
- **$0 < \alpha_m < C$:** Slack $\xi_m = 0$ and margin constraint is tight, so $x_m$ lies **exactly on the margin** ($y_m(w^\top x_m + b) = 1$).
- **$\alpha_n = C$:** Slack $\xi_n \ge 0$, so $x_n$ lies **on or inside the margin** ($y_n(w^\top x_n + b) \le 1$, possibly misclassified if $\xi_n > 1$).

### 6. Valid Mercer Kernel Check
**Yes.** Expanding for $x = [x_1, x_2]^\top, z = [z_1, z_2]^\top$:

$$
(x_1 z_1 + x_2 z_2 + 1)^2 = x_1^2 z_1^2 + x_2^2 z_2^2 + 2 x_1 x_2 z_1 z_2 + 2 x_1 z_1 + 2 x_2 z_2 + 1
$$

Thus $k(x, z) = \phi(x)^\top \phi(z)$ with explicit feature map:

$$
\phi(x) = \begin{bmatrix} x_1^2 & x_2^2 & \sqrt{2}\, x_1 x_2 & \sqrt{2}\, x_1 & \sqrt{2}\, x_2 & 1 \end{bmatrix}^\top \in \mathbb{R}^6
$$
