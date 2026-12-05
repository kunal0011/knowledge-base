# Chapter 3: Interventions, Backdoor, Frontdoor & Doubly Robust Estimators

| Field | Details |
|---|---|
| **Module** | [Causal Inference — Pearl, Glymour & Jewell](../README.md) |
| **Book Chapters** | Chapter 3: The Effects of Interventions |
| **Prerequisites** | [Chapter 2 — d-Separation & Graphical Models](../Ch02-d-Separation-and-Graphical-Models/01-Chapter-Notes.md) |
| **Companion Lab** | [ch03_backdoor_frontdoor.py](ch03_backdoor_frontdoor.py) |
| **Solved Numericals** | [02-Solved-Numericals.md](02-Solved-Numericals.md) |
| **Key Concepts** | $do$-Operator, Mutilated Graph $G_{\overline{X}}$, Truncated Factorization, Backdoor Criterion, Frontdoor Criterion, IPW, AIPW (Doubly Robust) |

---

## 1. Chapter Overview & Visual Architecture

Once we can read conditional independencies from a DAG via d-separation ([Chapter 2](../Ch02-d-Separation-and-Graphical-Models/01-Chapter-Notes.md)), we can tackle Rung 2: predicting the effect of an **intervention** $P(Y \mid do(X=x))$ from purely observational data. This chapter derives the **Truncated Factorization**, **Backdoor Criterion**, **Frontdoor Criterion**, and **Doubly Robust (AIPW)** estimation — forming the foundation for individual-level counterfactuals in [Chapter 4](../Ch04-Counterfactuals-and-Mediation/01-Chapter-Notes.md) and $do$-calculus in [Chapter 5](../Ch05-Causal-ML-IV-and-Do-Calculus/01-Chapter-Notes.md).

```mermaid
flowchart LR
    Q["Causal Query<br/>P(Y given do(X = x))"] --> B{"Observed confounders Z<br/>block all backdoor paths?"}
    B -->|"Yes"| BD["Backdoor Adjustment<br/>OR / IPW / AIPW"]
    B -->|"No (Unobserved U)"| F{"Clean mediator M<br/>with no U -> M?"}
    F -->|"Yes"| FD["Frontdoor Formula<br/>(Chain X -> M -> Y)"]
    F -->|"No"| IV["Use IV / do-Calculus<br/>(Chapter 5)"]
```

---

## 2. Beginner Intuition ("Why This Exists")

How do we turn observational data into **randomized-trial answers** $P(Y \mid do(X=x))$?

An intervention $do(X = x)$ surgically removes all natural causes of $X$ (deleting incoming arrows to $X$ in the **mutilated graph** $G_{\overline{X}}$) and forces $X = x$. Whenever we can rewrite $P(Y \mid do(X=x))$ purely in terms of observational probabilities $P(\mathbf{V})$, we say the causal effect is **identifiable**.

In real-world datasets, treatment $X$ is rarely assigned at random: sicker patients take more medicine, and motivated users click more ads. Adjusting for confounders via **Backdoor Adjustment**, **Inverse Probability Weighting (IPW)**, or **Augmented IPW (AIPW)** simulates a randomized experiment, while the **Frontdoor Criterion** rescues identification even when an unobserved confounder $U$ directly biases $X$ and $Y$.

---

## 3. Core Mathematics & Derivations

### 3.1 Truncated Factorization (The $g$-Formula)

In a Markovian DAG, $P(\mathbf{v}) = \prod_i P(v_i \mid \text{pa}_i)$. Intervening $do(X = x)$ replaces $P(x \mid \text{pa}_X)$ with $\mathbb{I}(X = x)$, yielding:

$$
P(\mathbf{v} \mid do(X = x)) = \prod_{V_i \ne X} P(v_i \mid \text{pa}_i) \Big|_{X = x}.
$$

Summing over all non-$Y$ variables $\mathbf{S} = \mathbf{V} \setminus \{X, Y\}$ when $\mathbf{Z} = \text{Pa}_X$:

$$
P(y \mid do(X = x)) = \sum_{\mathbf{z}} P(y \mid x, \mathbf{z}) P(\mathbf{z}).
$$

### 3.2 Backdoor Criterion, Propensity Scores & AIPW (Doubly Robust)

If $\mathbf{Z}$ satisfies the **Backdoor Criterion** relative to $(X, Y)$ (no node in $\mathbf{Z}$ is a descendant of $X$, and $\mathbf{Z}$ blocks every path between $X$ and $Y$ that contains an arrow into $X$), then **conditional ignorability** holds: $(Y_0, Y_1) \perp\!\!\!\perp X \mid \mathbf{Z}$.

For $n$ i.i.d. observations $\{(\mathbf{Z}_i, X_i, Y_i)\}_{i=1}^n$ with covariate matrix $\mathbf{Z} \in \mathbb{R}^{n \times d}$, treatment vector $\mathbf{X} \in \{0, 1\}^n$, and outcome vector $\mathbf{Y} \in \mathbb{R}^n$:

1. **Outcome Regression (G-computation):** Let $\hat{\mu}_x(\mathbf{z}) \approx \mathbb{E}[Y \mid X=x, \mathbf{Z}=\mathbf{z}]$ produce predictions $\hat{\mathbf{\mu}}_1, \hat{\mathbf{\mu}}_0 \in \mathbb{R}^n$:

$$
\hat{\tau}_{\text{OR}} = \frac{1}{n}\sum_{i=1}^n \big(\hat{\mu}_1(\mathbf{Z}_i) - \hat{\mu}_0(\mathbf{Z}_i)\big).
$$

2. **Inverse Probability Weighting (IPW):** Let propensity score $e(\mathbf{z}) = P(X=1 \mid \mathbf{Z}=\mathbf{z}) \in (0, 1)$ (**positivity**), with $\hat{\mathbf{e}} \in (0, 1)^n$:

$$
\hat{\tau}_{\text{IPW}} = \frac{1}{n}\sum_{i=1}^n \left(\frac{X_i Y_i}{\hat{e}(\mathbf{Z}_i)} - \frac{(1 - X_i) Y_i}{1 - \hat{e}(\mathbf{Z}_i)}\right).
$$

3. **Augmented IPW (AIPW — Doubly Robust Estimator):**

$$
\hat{\tau}_{\text{AIPW}} = \frac{1}{n}\sum_{i=1}^n \left[\hat{\mu}_1(\mathbf{Z}_i) - \hat{\mu}_0(\mathbf{Z}_i) + \frac{X_i(Y_i - \hat{\mu}_1(\mathbf{Z}_i))}{\hat{e}(\mathbf{Z}_i)} - \frac{(1 - X_i)(Y_i - \hat{\mu}_0(\mathbf{Z}_i))}{1 - \hat{e}(\mathbf{Z}_i)}\right].
$$

**Double Robustness Theorem:** $\hat{\tau}_{\text{AIPW}}$ is consistent if **EITHER** the outcome model $\hat{\mu}_x(\mathbf{z})$ **OR** the propensity model $\hat{e}(\mathbf{z})$ is correctly specified.

### 3.3 Full Derivation of the Frontdoor Formula

Suppose $X \to M \to Y$ with unobserved confounder $X \leftarrow U \to Y$ (and no direct $X \to Y$ or $U \to M$ edge). Under $do(X = x)$:

$$
P(Y = y \mid do(X = x)) = \sum_m P(M = m \mid do(X = x)) \, P(Y = y \mid do(X = x), do(M = m)).
$$

1. Since there is no unblocked backdoor path between $X$ and $M$ (the path $X \leftarrow U \to Y \leftarrow M$ is blocked by the collider $Y$), $P(M = m \mid do(X = x)) = P(M = m \mid X = x)$.
2. $X$ only affects $Y$ through $M$, so $P(Y = y \mid do(X=x), do(M=m)) = P(Y = y \mid do(M=m))$.
3. Applying Backdoor Adjustment to $(M, Y)$ using $\mathbf{Z} = \{X\}$ (which blocks $M \leftarrow X \leftarrow U \to Y$):

$$
P(Y = y \mid do(M = m)) = \sum_{x'} P(Y = y \mid M = m, X = x') P(X = x').
$$

Combining steps (1)–(3) yields the **Frontdoor Formula**:

$$
P(Y = y \mid do(X = x)) = \sum_m P(M = m \mid X = x) \sum_{x'} P(Y = y \mid M = m, X = x') P(X = x').
$$

### 3.4 Step-by-Step "Trivial" Details Explained

1. **Why is AIPW consistent if ONLY $\hat{\mu}_x$ is right (even if $\hat{e}$ is completely wrong)?**
   Look at the residual term $\mathbb{E}\left[\frac{X(Y - \mu_1(\mathbf{Z}))}{\hat{e}(\mathbf{Z})}\right]$. By iterated expectations conditioned on $(X, \mathbf{Z})$, $\mathbb{E}[Y - \mu_1(\mathbf{Z}) \mid X=1, \mathbf{Z}] = \mu_1(\mathbf{Z}) - \mu_1(\mathbf{Z}) = 0$. So the IPW correction term vanishes in expectation, leaving $\mathbb{E}[\hat{\mu}_1(\mathbf{Z}) - \hat{\mu}_0(\mathbf{Z})] = \tau$.
2. **Why is AIPW consistent if ONLY $\hat{e}$ is right (even if $\hat{\mu}_x$ is completely wrong)?**
   Regroup the $X=1$ part as $\frac{X Y}{e(\mathbf{Z})} + \left(1 - \frac{X}{e(\mathbf{Z})}\right)\hat{\mu}_1(\mathbf{Z})$. Conditioned on $\mathbf{Z}$, $\mathbb{E}[X / e(\mathbf{Z}) \mid \mathbf{Z}] = \frac{e(\mathbf{Z})}{e(\mathbf{Z})} = 1$, so $\mathbb{E}[1 - X/e(\mathbf{Z}) \mid \mathbf{Z}] = 0$. The misspecified $\hat{\mu}_1(\mathbf{Z})$ drops out completely.
3. **Why does Positivity ($0 < P(X=1 \mid \mathbf{Z}=\mathbf{z}) < 1$) matter so much?**
   If some subgroup $\mathbf{z}$ *never* receives treatment ($e(\mathbf{z}) = 0$), then $1/e(\mathbf{z}) = \infty$ and no data exists to estimate $\mathbb{E}[Y \mid X=1, \mathbf{Z}=\mathbf{z}]$ without pure extrapolation.

---

## 4. Algorithms, Failure Modes & Edge Cases

### 4.1 Doubly Robust ATE Estimation Pipeline

1. Verify the Backdoor Criterion on the causal DAG to choose adjustment set $\mathbf{Z}$.
2. Fit propensity model $\hat{e}(\mathbf{z}) = \hat{P}(X=1 \mid \mathbf{Z}=\mathbf{z})$ and outcome models $\hat{\mu}_0(\mathbf{z}), \hat{\mu}_1(\mathbf{z})$ (using cross-fitting when flexible ML models are used).
3. Check overlap/positivity ($\hat{e}(\mathbf{Z}_i) \in [\epsilon, 1-\epsilon]$); trim or clip extreme propensities if needed.
4. Compute $\hat{\tau}_{\text{AIPW}}$ and its influence-function standard error.

### 4.2 Failure Modes & Edge Cases

- **Positivity / Overlap Violations:** Near-deterministic treatment assignment ($\hat{e}(\mathbf{z}) \to 0$ or $1$) causes IPW/AIPW weights $1/\hat{e}(\mathbf{z})$ to explode, inflating estimator variance dramatically.
- **Adjusting for Post-Treatment Descendants:** Conditioning on a descendant of $X$ violates the Backdoor Criterion, blocking causal pathways or opening collider paths.
- **M-Bias in Backdoor Sets:** Including a pre-treatment collider can open a backdoor path unless another node on that path is also conditioned on.
- **Frontdoor Leakage:** If the unobserved confounder $U$ also affects the mediator $M$ ($U \to M$), or if $X$ has a direct arrow $X \to Y$ bypassing $M$, the Frontdoor Formula is biased.

---

## 5. Lab & Companion Walkthrough

- **Python Lab ([ch03_backdoor_frontdoor.py](ch03_backdoor_frontdoor.py)):** Verifies discrete Backdoor Adjustment ($\text{ATE} = 2.8$), simulates $n = 40{,}000$ samples to demonstrate AIPW Double Robustness when *either* the outcome model or the propensity model is misspecified, and checks the Frontdoor Formula on smoking–tar–cancer data.
- **Solved Numericals ([02-Solved-Numericals.md](02-Solved-Numericals.md)):** Computes Backdoor Adjustment vs. IPW on a discrete 2-stratum example (Numerical 1) and works through the full Frontdoor calculation for Smoking $\to$ Tar $\to$ Cancer under unobserved confounding (Numerical 2).

---

## 6. Summary, Key Takeaways & Navigation

- **Interventions ($do$-Operator):** Replace the structural equation for $X$ with $X := x$ in the mutilated graph $G_{\overline{X}}$, yielding the Truncated Factorization.
- **Backdoor Criterion:** Conditioning on a non-descendant set $\mathbf{Z}$ that blocks all backdoor paths identifies $P(Y \mid do(X=x))$ via Outcome Regression, IPW, or AIPW.
- **Double Robustness:** AIPW remains consistent if *either* $\hat{\mu}_x(\mathbf{z})$ *or* $\hat{e}(\mathbf{z})$ is correctly specified, provided positivity holds.
- **Frontdoor Criterion:** Identifies causal effects even with unobserved confounding $X \leftarrow U \to Y$ when mediated through an unconfounded mechanism $X \to M \to Y$.

← [Previous: Ch 2 — d-Separation & Graphical Models](../Ch02-d-Separation-and-Graphical-Models/01-Chapter-Notes.md) | [Module Index](../README.md) | [Next: Ch 4 — Counterfactuals & Mediation](../Ch04-Counterfactuals-and-Mediation/01-Chapter-Notes.md) →
