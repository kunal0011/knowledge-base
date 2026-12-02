# Chapters 4–6: Statistics (MLE/MAP/Conjugacy), Decision Theory, and Information Theory

> **Book:** Kevin P. Murphy, *Probabilistic Machine Learning: An Introduction* (Vol. 1), Part I (Ch. 4–6)  
> **Companion Lab:** [ch04_06_stats_info_pytorch.py](ch04_06_stats_info_pytorch.py)

---

## 1. Key Intuition (Ch. 4–6)

1. **Statistics (Ch. 4):** Frequentists treat $\theta$ as fixed and data $\mathcal{D}$ as random (MLE, Bootstrap, Confidence Intervals). Bayesians treat $\theta$ as a random variable with a **prior** $p(\theta)$, updating to a **posterior** $p(\theta \mid \mathcal{D})$. When the prior and posterior belong to the same family (**conjugate priors**), Bayesian updating reduces to simple arithmetic!
2. **Decision Theory (Ch. 5):** Knowing $p(y \mid \mathbf{x})$ is not enough—you must pick an *action* $\hat{y}$ minimizing expected loss $\mathbb{E}[L(y, \hat{y}) \mid \mathbf{x}]$. Different losses pick different summaries of the posterior: **0-1 loss $\to$ Mode**, **Squared error $\to$ Mean**, **Absolute error $\to$ Median**!
3. **Information Theory (Ch. 6):** Quantifies uncertainty ($H$), divergence ($D_{\text{KL}}$), and dependence ($I(X; Y)$), unifying MLE with Forward KL minimization.

---

## 2. Rigorous Mathematical Formulations & Derivations

### 2.1 Conjugate Priors: Beta-Binomial & Dirichlet-Multinomial (Ch. 4.6)
If $N$ coin flips yield $N_1$ heads and $N_0 = N - N_1$ tails, the Binomial likelihood is $p(\mathcal{D} \mid \theta) \propto \theta^{N_1}(1 - \theta)^{N_0}$.
Choose a **Beta prior** $\text{Beta}(\theta \mid \alpha, \beta) = \frac{1}{B(\alpha, \beta)} \theta^{\alpha - 1}(1 - \theta)^{\beta - 1}$:
$$p(\theta \mid \mathcal{D}) \propto \theta^{\alpha + N_1 - 1} (1 - \theta)^{\beta + N_0 - 1} \implies \theta \mid \mathcal{D} \sim \text{Beta}(\alpha + N_1,\; \beta + N_0)$$
The prior hyperparameters $(\alpha, \beta)$ act as **pseudo-counts**!
- **Posterior Mean (Bayes Estimator):** $\mathbb{E}[\theta \mid \mathcal{D}] = \frac{\alpha + N_1}{\alpha + \beta + N}$.
- **Posterior Predictive (Next Flip):** $P(\tilde{x} = 1 \mid \mathcal{D}) = \int_0^1 \theta p(\theta \mid \mathcal{D})\, d\theta = \mathbb{E}[\theta \mid \mathcal{D}]$ (**Laplace smoothing** when $\alpha=\beta=1$: $\frac{N_1 + 1}{N + 2}$!).

### 2.2 Bayes Risk & Optimal Point Decisions (Ch. 5.1)
Given loss $L(y, a)$, the **posterior expected loss** of choosing action $a$ at input $\mathbf{x}$ is:
$$\rho(a \mid \mathbf{x}) = \mathbb{E}_{p(y \mid \mathbf{x})}\big[L(y, a)\big]$$
1. **Squared Error $L_2(y, a) = (y - a)^2$:**
   $$\frac{d}{da} \mathbb{E}[(Y - a)^2 \mid \mathbf{x}] = \mathbb{E}[-2(Y - a) \mid \mathbf{x}] = 0 \implies a^* = \mathbb{E}[Y \mid \mathbf{x}] \quad (\text{Posterior Mean!})$$
2. **Absolute Error $L_1(y, a) = |y - a|$:**
   $$\frac{d}{da}\left(\int_{-\infty}^a (a - y)p(y)\, dy + \int_a^\infty (y - a)p(y)\, dy\right) = P(Y \le a) - P(Y > a) = 0 \implies P(Y \le a^*) = 0.5 \quad (\text{Median!})$$
3. **0-1 Classification Loss $L_{01}(y, a) = \mathbb{I}(y \neq a)$:**
   $$\rho(a \mid \mathbf{x}) = 1 - p(y = a \mid \mathbf{x}) \implies a^* = \arg\max_c p(y = c \mid \mathbf{x}) \quad (\text{Posterior Mode!})$$
4. **Reject Option:** If you may abstain for cost $\lambda \in (0, 1)$, abstain whenever $\max_c p(y=c \mid \mathbf{x}) < 1 - \lambda$!

### 2.3 Frequentist Risk, Bias-Variance, and Empirical Risk (Ch. 4–5)
Estimator MSE decomposes as $\text{MSE}(\hat{\theta}) = \mathbb{E}[(\hat{\theta} - \theta)^2] = \text{Bias}(\hat{\theta})^2 + \text{Var}(\hat{\theta})$. Note that MLE is **asymptotically unbiased** and **asymptotically normal**: $\sqrt{N}(\hat{\theta}_{\text{MLE}} - \theta^*) \xrightarrow{d} \mathcal{N}(0, \mathcal{I}(\theta^*)^{-1})$.

---

## 3. Worked Numericals

### Numerical 1: Beta-Binomial Posterior Predictive
With prior $\theta \sim \text{Beta}(2, 2)$, we observe $3$ heads in $4$ flips. Compute the posterior mean, posterior mode, and probability that the 5th flip is heads.

**Solution:**
Posterior is $\text{Beta}(2 + 3, 2 + 1) = \text{Beta}(5, 3)$.
- **Posterior Mean = Predictive $P(\tilde{x}=1 \mid \mathcal{D})$:** $\frac{5}{5 + 3} = \frac{5}{8} = 0.625$.
- **Posterior Mode (MAP):** $\frac{5 - 1}{5 + 3 - 2} = \frac{4}{6} \approx 0.6667$.

### Numerical 2: Optimal Reject Threshold in Decision Theory
A 3-class classifier outputs posterior probabilities $\mathbf{p} = [0.65, 0.25, 0.10]$. Misclassification costs $1.0$ and abstaining ("Reject") costs $\lambda = 0.25$. What is the Bayes-optimal action?

**Solution:**
Expected loss of predicting class 1 is $1 - 0.65 = 0.35$. Since $0.35 > \lambda = 0.25$, the optimal decision is **Reject (abstain)**!

---

## 4. Common Pitfalls & Summary Checklist

- **Pitfall 1 — Confusing MAP with Posterior Mean:** MAP maximizes $p(\theta \mid \mathcal{D})$ (not invariant to reparameterization!), whereas the Posterior Mean minimizes squared error and Posterior Predictive integrates over all $\theta$.
- **Pitfall 2 — Asymmetric Loss:** If false negatives cost $10\times$ false positives ($C_{\text{FN}} = 10, C_{\text{FP}} = 1$), predict positive iff $p(y=1\mid\mathbf{x}) > \frac{1}{1 + 10} = \frac{1}{11} \approx 0.091$, NOT $0.5$!

**Checklist:**
- [ ] Derive why $L_2 \to \text{Mean}$, $L_1 \to \text{Median}$, and $L_{01} \to \text{Mode}$.
- [ ] Perform conjugate Beta-Binomial updates and compute reject thresholds.
- [ ] Run [ch04_06_stats_info_pytorch.py](ch04_06_stats_info_pytorch.py) to verify Beta-Binomial updating and decision risk.
