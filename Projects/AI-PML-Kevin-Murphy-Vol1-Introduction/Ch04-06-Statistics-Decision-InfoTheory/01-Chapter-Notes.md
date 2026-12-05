# Chapters 4–6: Statistics (MLE/MAP/Conjugacy), Decision Theory, and Information Theory

| Field | Details |
| :--- | :--- |
| **Module** | [README](../README.md) |
| **Book Chapters** | Kevin P. Murphy, *Probabilistic Machine Learning: An Introduction* (Vol. 1, MIT Press, 2022), Part I (Ch. 4–6) |
| **Prerequisites** | [Ch 1–3: Probability & Distributions](../Ch01-03-Probability-and-Distributions/01-Chapter-Notes.md), [AI-Information-Theory-Cover-and-Thomas](../../AI-Information-Theory-Cover-and-Thomas/README.md) |
| **Companion Lab** | [ch04_06_stats_info_pytorch.py](ch04_06_stats_info_pytorch.py) |
| **Quiz & Solutions** | [02-Quiz-and-Solutions.md](02-Quiz-and-Solutions.md) |
| **Key Concepts** | MLE & MAP, Conjugate Priors, Laplace Smoothing, Bayes Risk, Asymmetric Costs, Calibration, Entropy, KL Divergence, Mutual Information |

---

## 1. Chapter Overview & Visual Architecture

Once we can represent uncertainty with probability distributions (Ch. 1–3), Chapters 4–6 bridge the gap from **modeling** to **estimation, action, and comparison**. Chapter 4 covers how to estimate parameters $\mathbf{\theta}$ from finite data $\mathcal{D}$ (MLE, MAP, and conjugate Bayes). Chapter 5 translates calibrated posterior probabilities $p(y \mid \mathbf{x})$ into optimal real-world decisions under symmetric or asymmetric loss, while Chapter 6 equips us with information-theoretic metrics—Entropy, KL Divergence, and Mutual Information—to measure uncertainty and distributional mismatch.

```mermaid
flowchart LR
    Data["Observed Data D"] --> Est["Ch. 4: Estimation (MLE / MAP / Conjugate Bayes)"]
    Est --> Post["Posterior or Predictive p(y given x, D)"]
    Post --> Dec["Ch. 5: Decision Theory (Minimize Expected Loss)"]
    Dec --> Act["Bayes-Optimal Action a*"]
    Post --> Info["Ch. 6: Info Theory (H, KL, Mutual Info)"]
    Info -->|"Cross-Entropy Loss = H(P) + KL(P, Q)"| Est
```

---

## 2. Beginner Intuition ("Why This Exists")

- **Why MLE alone overfits:** Maximizing likelihood on small data can assign probability $0$ to unseen events (e.g., $0$ heads in $3$ coin flips $\implies \hat{\theta}_{\text{MLE}} = 0$). Adding a prior (MAP or full Bayes) acts as pseudo-counts that prevent extreme estimates.
- **Why accuracy is not enough:** In medical diagnosis or fraud detection, a false negative costs orders of magnitude more than a false positive. Decision theory turns calibrated probabilities into cost-optimal thresholds rather than blindly picking $\arg\max_c p(y=c \mid \mathbf{x})$.
- **Why KL divergence appears everywhere:** Minimizing Cross-Entropy loss in deep learning is mathematically identical to minimizing $D_{\text{KL}}(P_{\text{data}} \Vert P_{\text{model}})$.

---

## 3. Core Mathematics & Derivations

### 3.1 Frequentist vs. Bayesian Paradigms (Ch. 4)

- **Frequentist:** $\mathbf{\theta}^* \in \mathbb{R}^P$ is fixed; $\mathcal{D}$ is random. Evaluates estimators via sampling bias $\mathbb{E}[\hat{\mathbf{\theta}}] - \mathbf{\theta}^*$, variance, and **Bootstrap** resampling.
- **Bayesian:** $\mathcal{D}$ is fixed (observed); $\mathbf{\theta}$ is random with prior $p(\mathbf{\theta})$. Updates via $p(\mathbf{\theta} \mid \mathcal{D}) \propto p(\mathcal{D} \mid \mathbf{\theta}) p(\mathbf{\theta})$.

### 3.2 Conjugate Priors: Beta-Binomial & Dirichlet-Multinomial (Ch. 4.6)

A prior $p(\mathbf{\theta})$ is **conjugate** to likelihood $p(\mathcal{D} \mid \mathbf{\theta})$ if the posterior $p(\mathbf{\theta} \mid \mathcal{D})$ belongs to the **exact same parametric family**.

**Beta-Binomial Derivation:**
Given $N$ Bernoulli trials with $N_1$ successes and $N_0 = N - N_1$ failures, the Binomial likelihood is $p(\mathcal{D} \mid \theta) \propto \theta^{N_1}(1 - \theta)^{N_0}$. With prior $\theta \sim \text{Beta}(\alpha, \beta) \propto \theta^{\alpha - 1}(1 - \theta)^{\beta - 1}$:

$$
p(\theta \mid \mathcal{D}) \propto \theta^{N_1}(1 - \theta)^{N_0} \cdot \theta^{\alpha - 1}(1 - \theta)^{\beta - 1} = \theta^{(\alpha + N_1) - 1} (1 - \theta)^{(\beta + N_0) - 1}
$$

Therefore $\theta \mid \mathcal{D} \sim \text{Beta}(\alpha + N_1,\; \beta + N_0)$.
- **Hyperparameters as Pseudo-Counts:** $(\alpha, \beta)$ act like $\alpha$ prior heads and $\beta$ prior tails.
- **Posterior Mean & Predictive:** $\mathbb{E}[\theta \mid \mathcal{D}] = P(\tilde{x}=1 \mid \mathcal{D}) = \frac{\alpha + N_1}{\alpha + \beta + N}$ (**Laplace smoothing** when $\alpha=\beta=1$: $\frac{N_1 + 1}{N + 2}$).
- **Multi-class Generalization (Dirichlet-Multinomial):** Prior $\mathbf{\theta} \sim \text{Dir}(\mathbf{\alpha})$ ($\mathbf{\alpha} \in \mathbb{R}_{>0}^K$) with observed category counts $\mathbf{N} = (N_1, \dots, N_K) \in \mathbb{Z}_{\ge 0}^K$ yields posterior $\text{Dir}(\mathbf{\alpha} + \mathbf{N})$ and predictive:

$$
P(\tilde{x}=k \mid \mathcal{D}) = \frac{\alpha_k + N_k}{\sum_{j=1}^K (\alpha_j + N_j)}
$$

### 3.3 Empirical Risk Minimization (ERM) & Regularization

Minimizing regularized NLL $-\sum_{i=1}^N \log p(y_i \mid \mathbf{x}_i, \mathbf{\theta}) - \log p(\mathbf{\theta})$ is **MAP estimation**:
- Gaussian prior $\mathcal{N}(\mathbf{0}, \tau^2 I_P) \implies$ **$L_2$ weight decay** ($\frac{1}{2\tau^2} \Vert \mathbf{\theta} \Vert_2^2$).
- Laplace prior $\prod_{j=1}^P \text{Laplace}(0, b) \implies$ **$L_1$ sparsity** ($\frac{1}{b} \Vert \mathbf{\theta} \Vert_1$).

### 3.4 Bayesian Decision Theory (Ch. 5)

Given a loss function $L(y, a)$ measuring the cost of taking action $a \in \mathcal{A}$ when true state is $y$, the **posterior expected loss** (Bayes risk) is:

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

#### Asymmetric Cost Matrix & Calibration (Ch. 5.2–5.3)
Suppose predicting $\hat{y}=1$ when $y=0$ (False Positive) costs $C_{\text{FP}}$, and predicting $\hat{y}=0$ when $y=1$ (False Negative) costs $C_{\text{FN}}$. Predict $\hat{y}=1$ iff $(1-p) C_{\text{FP}} < p C_{\text{FN}}$:

$$
p(y = 1 \mid \mathbf{x}) > \frac{C_{\text{FP}}}{C_{\text{FP}} + C_{\text{FN}}}
$$

Notice why **probability calibration** (e.g., Temperature Scaling, Brier Score, Expected Calibration Error) matters in production: a 0-1 accuracy classifier only needs the argmax right, whereas cost-sensitive decisions require *accurate probabilities* $p(y=1 \mid \mathbf{x})$.

### 3.5 Information Theory Foundations (Ch. 6)

- **Shannon Entropy:** $H(P) = -\sum_x p(x) \log p(x) \ge 0$ (expected code length under optimal code for $P$).
- **Cross-Entropy & KL Divergence:**

$$
H(P, Q) = -\sum_x p(x) \log q(x) = H(P) + D_{\text{KL}}(P \Vert Q), \qquad D_{\text{KL}}(P \Vert Q) = \sum_x p(x) \log \frac{p(x)}{q(x)} \ge 0
$$

- **Mutual Information:**

$$
I(X; Y) = D_{\text{KL}}\big(p(X, Y) \Vert p(X)p(Y)\big) = H(X) - H(X \mid Y) = H(Y) - H(Y \mid X) \ge 0
$$

with equality iff $X \perp Y$.
- **Data Processing Inequality (DPI):** For any Markov chain $X \to Y \to Z$, $I(X; Z) \le I(X; Y)$ (post-processing cannot create information about $X$).

### 3.6 Worked Numericals

#### Numerical 1: Beta-Binomial Updating & Posterior Predictive
Start with a $\text{Beta}(2, 2)$ prior on click-through rate $\theta$. You observe $6$ clicks in $10$ impressions. Compute the posterior distribution, posterior mean, posterior mode (MAP), and predictive probability of a click on impression 11.

**Solution:**
Posterior is $\text{Beta}(2 + 6,\; 2 + 4) = \text{Beta}(8, 6)$.
- **Posterior Mean = Predictive $P(\tilde{x}=1 \mid \mathcal{D})$:** $\frac{8}{8 + 6} = \frac{8}{14} \approx \mathbf{0.5714}$.
- **Posterior Mode (MAP):** $\frac{8 - 1}{8 + 6 - 2} = \frac{7}{12} \approx \mathbf{0.5833}$.

#### Numerical 2: Asymmetric Cost Thresholding
A fraud detector estimates $p(\text{fraud} \mid \mathbf{x}) = 0.08$. Blocking a legitimate card (FP) costs $\$10$, while missing a fraudulent transaction (FN) costs $\$200$. Should the system block the transaction?

**Solution:**
Optimal threshold:

$$
p^* = \frac{C_{\text{FP}}}{C_{\text{FP}} + C_{\text{FN}}} = \frac{10}{10 + 200} = \frac{10}{210} \approx \mathbf{0.0476}
$$

Since $0.08 > 0.0476$, the expected cost of letting it pass ($0.08 \times 200 = \$16$) exceeds the expected cost of blocking ($0.92 \times 10 = \$9.20$), so **block**.

---

## 4. Algorithms, Failure Modes & Edge Cases

### 4.1 Temperature Scaling for Calibration
Given uncalibrated logits $\mathbf{z} \in \mathbb{R}^C$, optimize a single scalar temperature $T > 0$ on a held-out validation set to minimize NLL of $\text{softmax}(\mathbf{z} / T)$. This preserves argmax accuracy while fixing overconfidence.

### 4.2 Failure Modes & Edge Cases

- **Pitfall 1 — MAP Is Not Reparameterization-Invariant:** Changing variables $\phi = g(\theta)$ multiplies the posterior density by $\left|\frac{d\theta}{d\phi}\right|$, shifting the mode. Posterior mean and posterior predictive integrals do *not* suffer from this.
- **Pitfall 2 — Accuracy vs. Calibration:** Deep nets with high accuracy can be severely overconfident (poor ECE / NLL), breaking asymmetric cost thresholds and reject options.
- **Pitfall 3 — Zero-Support KL Explosion:** $D_{\text{KL}}(P \Vert Q) = +\infty$ if there is any $x$ with $p(x) > 0$ and $q(x) = 0$ (mode-covering forward KL vs. mode-seeking reverse KL $D_{\text{KL}}(Q \Vert P)$).

---

## 5. Lab & Companion Walkthrough

- **PyTorch Verification Lab ([ch04_06_stats_info_pytorch.py](ch04_06_stats_info_pytorch.py)):** Implements Beta-Binomial conjugate updating, computes Bayes-optimal actions under asymmetric loss, and verifies $H(P, Q) = H(P) + D_{\text{KL}}(P \Vert Q)$ and mutual information identities.
- **Quiz & Solutions ([02-Quiz-and-Solutions.md](02-Quiz-and-Solutions.md)):** Worked problems on conjugate priors, Bayes risk minimization, ROC/calibration, and KL asymmetry.

---

## 6. Summary, Key Takeaways & Navigation

- **Conjugacy:** Conjugate priors turn Bayesian updating into simple pseudo-count addition ($\alpha + N_1, \beta + N_0$).
- **Decision Theory:** Optimal actions depend on the loss function—posterior mean for $L_2$, median for $L_1$, mode for 0-1, and cost-ratio threshold $\frac{C_{\text{FP}}}{C_{\text{FP}}+C_{\text{FN}}}$ for binary asymmetric costs.
- **Information Theory:** Minimizing cross-entropy equals minimizing KL divergence from the data distribution; the Data Processing Inequality bounds information loss in any pipeline.

**Checklist:**
- [ ] Derive optimal Bayes actions for $L_2$, $L_1$, $L_{01}$, and reject loss.
- [ ] Perform Beta-Binomial and Dirichlet-Multinomial conjugate updates.
- [ ] Run [ch04_06_stats_info_pytorch.py](ch04_06_stats_info_pytorch.py) to verify Beta-Binomial and Bayes risk calculations.

---

← [Previous: Ch 1–3 Probability & Distributions](../Ch01-03-Probability-and-Distributions/01-Chapter-Notes.md) | [Module Index](../README.md) | [Next: Ch 7–8 Linear Algebra & Optimization](../Ch07-08-LinearAlgebra-and-Optimization/01-Chapter-Notes.md) →
