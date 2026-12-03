# Chapters 4–6: Statistics (MLE/MAP/Conjugacy), Decision Theory, and Information Theory

> **Book:** Kevin P. Murphy, *Probabilistic Machine Learning: An Introduction* (Vol. 1, MIT Press, 2022), Part I (Ch. 4–6)  
> **Companion Lab:** [ch04_06_stats_info_pytorch.py](ch04_06_stats_info_pytorch.py)

---

## 1. Intuition & Engineering Motivation

Once we can represent uncertainty with probability distributions (Ch. 1–3), Chapters 4–6 answer three fundamental questions:
1. **Statistics (Ch. 4):** How do we estimate parameters $\boldsymbol{\theta}$ from finite data $\mathcal{D}$—either as a point estimate (**MLE / MAP**) or as a full posterior (**Conjugate Bayes**)?
2. **Decision Theory (Ch. 5):** Once a model outputs $p(y \mid \mathbf{x})$, how do we convert that distribution into an optimal real-world **action** $a \in \mathcal{A}$ (predicting class, abstaining/rejecting, or handling asymmetric false-positive vs. false-negative costs)?
3. **Information Theory (Ch. 6):** How do we measure the distance between two distributions (**KL Divergence**), uncertainty (**Entropy**), and dependence (**Mutual Information**)?

---

## 2. Statistics: MLE, MAP, and Conjugate Priors (Chapter 4)

### 2.1 Frequentist vs. Bayesian Paradigms
- **Frequentist:** $\boldsymbol{\theta}^*$ is fixed; $\mathcal{D}$ is random. Evaluates estimators via sampling bias $\mathbb{E}[\hat{\boldsymbol{\theta}}] - \boldsymbol{\theta}^*$, variance, and **Bootstrap** resampling.
- **Bayesian:** $\mathcal{D}$ is fixed (observed); $\boldsymbol{\theta}$ is random with prior $p(\boldsymbol{\theta})$. Updates via $p(\boldsymbol{\theta} \mid \mathcal{D}) \propto p(\mathcal{D} \mid \boldsymbol{\theta}) p(\boldsymbol{\theta})$.

### 2.2 Conjugate Priors: Beta-Binomial & Dirichlet-Multinomial (Ch. 4.6)
A prior $p(\boldsymbol{\theta})$ is **conjugate** to likelihood $p(\mathcal{D} \mid \boldsymbol{\theta})$ if the posterior $p(\boldsymbol{\theta} \mid \mathcal{D})$ belongs to the **exact same parametric family**!
**Beta-Binomial Derivation:**
Given $N$ Bernoulli trials with $N_1$ successes and $N_0 = N - N_1$ failures, the Binomial likelihood is $p(\mathcal{D} \mid \theta) \propto \theta^{N_1}(1 - \theta)^{N_0}$. With prior $\theta \sim \text{Beta}(\alpha, \beta) \propto \theta^{\alpha - 1}(1 - \theta)^{\beta - 1}$:

$$
p(\theta \mid \mathcal{D}) \propto \theta^{N_1}(1 - \theta)^{N_0} \cdot \theta^{\alpha - 1}(1 - \theta)^{\beta - 1} = \theta^{(\alpha + N_1) - 1} (1 - \theta)^{(\beta + N_0) - 1}
$$

Therefore $\theta \mid \mathcal{D} \sim \text{Beta}(\alpha + N_1,\; \beta + N_0)$!
- **Hyperparameters as Pseudo-Counts:** $(\alpha, \beta)$ act like $\alpha$ prior heads and $\beta$ prior tails.
- **Posterior Mean & Predictive:** $\mathbb{E}[\theta \mid \mathcal{D}] = P(\tilde{x}=1 \mid \mathcal{D}) = \frac{\alpha + N_1}{\alpha + \beta + N}$ (**Laplace smoothing** when $\alpha=\beta=1$: $\frac{N_1 + 1}{N + 2}$).
- **Multi-class Generalization (Dirichlet-Multinomial):** Prior $\boldsymbol{\theta} \sim \text{Dir}(\boldsymbol{\alpha})$ with observed category counts $\mathbf{N} = (N_1, \dots, N_K)$ yields posterior $\text{Dir}(\boldsymbol{\alpha} + \mathbf{N})$ and predictive $P(\tilde{x}=k \mid \mathcal{D}) = \frac{\alpha_k + N_k}{\sum_j (\alpha_j + N_j)}$.

### 2.3 Empirical Risk Minimization (ERM) & Regularization
Minimizing regularized NLL $-\sum_i \log p(y_i \mid \mathbf{x}_i, \boldsymbol{\theta}) - \log p(\boldsymbol{\theta})$ is **MAP estimation**:
- Gaussian prior $\mathcal{N}(\mathbf{0}, \tau^2 I) \implies$ **$L_2$ weight decay**.
- Laplace prior $\prod_j \text{Laplace}(0, b) \implies$ **$L_1$ sparsity**.

---

## 3. Bayesian Decision Theory (Chapter 5)

Given a loss function $L(y, a)$ measuring the cost of taking action $a$ when true state is $y$, the **posterior expected loss** is:

$$
\rho(a \mid \mathbf{x}) = \mathbb{E}_{p(y \mid \mathbf{x})}\big[L(y, a)\big]
$$

The **Bayes-optimal action** minimizes $\rho(a \mid \mathbf{x})$:

| Loss Function $L(y, a)$ | Exact Derivation of Optimal $a^*$ | Optimal Action $a^*$ |
| :--- | :--- | :--- |
| **Squared Error $(y - a)^2$** | $\frac{d}{da}\mathbb{E}[(Y-a)^2 \mid \mathbf{x}] = -2(\mathbb{E}[Y\mid\mathbf{x}] - a) = 0$ | **Posterior Mean** $\mathbb{E}[Y \mid \mathbf{x}]$ |
| **Absolute Error $|y - a|$** | $\frac{d}{da}\big(\int_{-\infty}^a (a-y)p(y)dy + \int_a^\infty (y-a)p(y)dy\big) = P(Y\le a) - P(Y > a) = 0$ | **Posterior Median** |
| **0-1 Loss $\mathbb{I}(y \neq a)$** | $\rho(a \mid \mathbf{x}) = 1 - p(y = a \mid \mathbf{x})$ | **Posterior Mode** $\arg\max_c p(y=c \mid \mathbf{x})$ |
| **Reject Option (cost $\lambda$)** | Classify iff $1 - \max_c p(y=c \mid \mathbf{x}) \le \lambda$ | Reject if $\max_c p(y=c \mid \mathbf{x}) < 1 - \lambda$ |

### Asymmetric Cost Matrix & ROC / Calibration (Ch. 5.2–5.3)
Suppose predicting $\hat{y}=1$ when $y=0$ (False Positive) costs $C_{\text{FP}}$, and predicting $\hat{y}=0$ when $y=1$ (False Negative) costs $C_{\text{FN}}$. Predict $\hat{y}=1$ iff $(1-p) C_{\text{FP}} < p C_{\text{FN}}$:

$$
p(y = 1 \mid \mathbf{x}) > \frac{C_{\text{FP}}}{C_{\text{FP}} + C_{\text{FN}}}
$$

Notice why **probability calibration** (e.g., Temperature Scaling, Brier Score, ECE) matters in production: a 0-1 accuracy classifier only needs the argmax right, whereas cost-sensitive decisions require *accurate probabilities* $p(y=1 \mid \mathbf{x})$!

---

## 4. Information Theory Foundations (Chapter 6)

- **Shannon Entropy:** $H(P) = -\sum_x p(x) \log p(x) \ge 0$ (expected code length under optimal code for $P$).
- **Cross-Entropy & KL Divergence:**

$$
H(P, Q) = -\sum_x p(x) \log q(x) = H(P) + D_{\text{KL}}(P \| Q), \qquad D_{\text{KL}}(P \| Q) = \sum_x p(x) \log \frac{p(x)}{q(x)} \ge 0
$$

- **Mutual Information:** $I(X; Y) = D_{\text{KL}}(p(X, Y) \| p(X)p(Y)) = H(X) - H(X \mid Y) = H(Y) - H(Y \mid X) \ge 0$, with equality iff $X \perp Y$.
- **Data Processing Inequality (DPI):** For any Markov chain $X \to Y \to Z$, $I(X; Z) \le I(X; Y)$ (post-processing cannot create information about $X$).

---

## 5. Worked Numericals

### Numerical 1: Beta-Binomial Updating & Posterior Predictive
Start with a $\text{Beta}(2, 2)$ prior on click-through rate $\theta$. You observe $6$ clicks in $10$ impressions. Compute the posterior distribution, posterior mean, posterior mode (MAP), and predictive probability of a click on impression 11.

**Solution:**
Posterior is $\text{Beta}(2 + 6,\; 2 + 4) = \text{Beta}(8, 6)$.
- **Posterior Mean = Predictive $P(\tilde{x}=1 \mid \mathcal{D})$:** $\frac{8}{8 + 6} = \frac{8}{14} \approx \mathbf{0.5714}$.
- **Posterior Mode (MAP):** $\frac{8 - 1}{8 + 6 - 2} = \frac{7}{12} \approx \mathbf{0.5833}$.

### Numerical 2: Asymmetric Cost Thresholding
A fraud detector estimates $p(\text{fraud} \mid \mathbf{x}) = 0.08$. Blocking a legitimate card (FP) costs $\$10$, while missing a fraudulent transaction (FN) costs $\$200$. Should the system block the transaction?

**Solution:**
Optimal threshold: $p^* = \frac{C_{\text{FP}}}{C_{\text{FP}} + C_{\text{FN}}} = \frac{10}{10 + 200} = \frac{10}{210} \approx \mathbf{0.0476}$.
Since $0.08 > 0.0476$, the expected cost of letting it pass ($0.08 \times 200 = \$16$) exceeds the expected cost of blocking ($0.92 \times 10 = \$9.20$), so **block**!

---

## 6. Common Pitfalls & Summary Checklist

- **Pitfall 1 — MAP Is Not Reparameterization-Invariant:** Changing variables $\phi = g(\theta)$ multiplies the posterior density by $|\frac{d\theta}{d\phi}|$, shifting the mode! Posterior mean and posterior predictive integrals do *not* suffer from this.
- **Pitfall 2 — Accuracy vs. Calibration:** Deep nets with high accuracy can be severely overconfident (poor ECE / NLL), breaking asymmetric cost thresholds and reject options.

**Checklist:**
- [ ] Derive optimal Bayes actions for $L_2$, $L_1$, $L_{01}$, and reject loss.
- [ ] Perform Beta-Binomial and Dirichlet-Multinomial conjugate updates.
- [ ] Run [ch04_06_stats_info_pytorch.py](ch04_06_stats_info_pytorch.py) to verify Beta-Binomial and Bayes risk calculations.
