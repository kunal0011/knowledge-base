# Chapter 5: Causal ML, Instrumental Variables (2SLS / LATE) & $do$-Calculus

| Field | Details |
|---|---|
| **Module** | [Causal Inference — Pearl, Glymour & Jewell](../README.md) |
| **Book Chapters** | Beyond the Primer: Instrumental Variables, $do$-Calculus & Double ML |
| **Prerequisites** | [Chapter 3 — Interventions, Backdoor & Frontdoor](../Ch03-Interventions-Backdoor-and-Frontdoor/01-Chapter-Notes.md), [Statistical Learning — Hastie & Tibshirani](../../AI-Statistical-Learning-Hastie-Tibshirani-ESL/README.md) |
| **Companion Lab** | [ch05_iv_dml.py](ch05_iv_dml.py) |
| **Solved Numericals** | [02-Solved-Numericals.md](02-Solved-Numericals.md) |
| **Key Concepts** | 2SLS, Wald Estimator, LATE (Compliers), 3 Rules of $do$-Calculus, Double Machine Learning (Neyman Orthogonality & Cross-Fitting) |

---

## 1. Chapter Overview & Visual Architecture

When unobserved confounders $U$ break the Backdoor Criterion and no clean mediator exists for the Frontdoor Criterion ([Chapter 3](../Ch03-Interventions-Backdoor-and-Frontdoor/01-Chapter-Notes.md)), we turn to **Instrumental Variables (IV / 2SLS / LATE)** and Pearl's **complete 3-rule $do$-Calculus**. In modern high-dimensional settings, **Double Machine Learning (DML)** combines Neyman-orthogonal scores with cross-fitting so flexible ML models can estimate causal effects at $\sqrt{n}$ rates without regularization bias.

```mermaid
flowchart LR
    Z["Instrument Z"] -->|"Relevance (Cov != 0)"| X["Treatment X"]
    X -->|"Causal Effect"| Y["Outcome Y"]
    U["Unobserved Confounder U"] --> X
    U --> Y
```

---

## 2. Beginner Intuition ("Why This Exists")

When an unobserved confounder $U$ breaks the Backdoor Criterion and no clean mediator exists for the Frontdoor Criterion, we have two remaining superpowers:

1. **Instrumental Variables (IV):** Exploit a natural or randomized encouragement $Z$ that nudges $X$ without directly touching $Y$ (except through $X$). The ratio of $Z$'s effect on $Y$ to $Z$'s effect on $X$ isolates the causal effect of $X$ on $Y$.
2. **$do$-Calculus:** A complete set of 3 syntactic graph-transformation rules proved by Pearl & Tian to derive *any* identifiable causal query $P(Y \mid do(X))$ from observational data whenever it is identifiable.
3. **Double Machine Learning (DML):** When controlling for high-dimensional confounders $\mathbf{W} \in \mathbb{R}^p$ with random forests or neural nets, naive plug-in ML suffers from regularization bias. Residualizing *both* $Y$ and $X$ (Frisch–Waugh–Lovell) makes the estimator insensitive to small nuisance errors.

---

## 3. Core Mathematics & Derivations

### 3.1 Two-Stage Least Squares (2SLS) Matrix Derivation

Given outcome vector $\mathbf{Y} \in \mathbb{R}^n$, endogenous treatment matrix $\mathbf{X} \in \mathbb{R}^{n \times k}$, and noise $\mathbf{\epsilon} \in \mathbb{R}^n$:

$$
\mathbf{Y} = \mathbf{X}\mathbf{\beta} + \mathbf{\epsilon}, \qquad \mathbb{E}[\mathbf{X}^\top \mathbf{\epsilon}] \ne \mathbf{0} \text{ (endogeneity / confounding)}.
$$

Suppose we have instrument matrix $\mathbf{Z} \in \mathbb{R}^{n \times m}$ ($m \ge k$) satisfying:

1. **Relevance:** $\text{rank}(\mathbb{E}[\mathbf{Z}^\top \mathbf{X}]) = k$ (strong first-stage correlation).
2. **Exogeneity / Exclusion:** $\mathbb{E}[\mathbf{Z}^\top \mathbf{\epsilon}] = \mathbf{0}$.

Project $\mathbf{X}$ onto the column space of $\mathbf{Z}$ via the orthogonal projection matrix $\mathbf{P}_Z = \mathbf{Z}(\mathbf{Z}^\top \mathbf{Z})^{-1}\mathbf{Z}^\top \in \mathbb{R}^{n \times n}$, giving first-stage fitted values $\hat{\mathbf{X}} = \mathbf{P}_Z \mathbf{X} \in \mathbb{R}^{n \times k}$:

$$
\hat{\mathbf{\beta}}_{\text{2SLS}} = (\hat{\mathbf{X}}^\top \hat{\mathbf{X}})^{-1} \hat{\mathbf{X}}^\top \mathbf{Y} = (\mathbf{X}^\top \mathbf{P}_Z \mathbf{X})^{-1} \mathbf{X}^\top \mathbf{P}_Z \mathbf{Y}.
$$

When $k = m = 1$ (scalar $X, Z$), this simplifies to the **Wald / IV ratio**:

$$
\hat{\beta}_{\text{IV}} = \frac{\text{Cov}(Z, Y)}{\text{Cov}(Z, X)}.
$$

### 3.2 LATE Theorem (Imbens & Angrist, 1994)

With binary instrument $Z \in \{0, 1\}$ and potential treatment $X(z) \in \{0, 1\}$, every individual belongs to one of 4 principal strata:

1. **Compliers:** $X(0)=0, X(1)=1$ (take treatment iff encouraged).
2. **Always-Takers:** $X(0)=1, X(1)=1$.
3. **Never-Takers:** $X(0)=0, X(1)=0$.
4. **Defiers:** $X(0)=1, X(1)=0$.

Assuming **Monotonicity** (no Defiers: $X(1) \ge X(0)$), the Wald ratio identifies the **Local Average Treatment Effect (LATE)** specifically on **Compliers**:

$$
\frac{\mathbb{E}[Y \mid Z=1] - \mathbb{E}[Y \mid Z=0]}{\mathbb{E}[X \mid Z=1] - \mathbb{E}[X \mid Z=0]} = \mathbb{E}[Y_1 - Y_0 \mid X(1) > X(0)].
$$

### 3.3 Deriving the Frontdoor Formula Step-by-Step with the 3 Rules of $do$-Calculus

Goal: express $P(y \mid do(x))$ in $X \to M \to Y$ with $X \leftarrow U \to Y$ without any $do$-operators:

1. Introduce $M$:

$$
P(y \mid do(x)) = \sum_m P(y \mid do(x), m) P(m \mid do(x)).
$$

2. **Rule 2 (Action/Observation Exchange)** on $P(m \mid do(x))$: in $G_{\underline{X}}$, $(M \perp\!\!\!\perp X)$ (no backdoor $X \leftarrow \dots \to M$), so $P(m \mid do(x)) = P(m \mid x)$.
3. **Rule 2** on $P(y \mid do(x), m)$: in $G_{\overline{X}\underline{M}}$, $(Y \perp\!\!\!\perp M \mid X)$, so $P(y \mid do(x), m) = P(y \mid do(x), do(m))$.
4. **Rule 3 (Action Deletion)** on $P(y \mid do(x), do(m))$: in $G_{\overline{X}\overline{M}}$, $(Y \perp\!\!\!\perp X \mid M)$, so $P(y \mid do(x), do(m)) = P(y \mid do(m))$.
5. Expand $P(y \mid do(m)) = \sum_{x'} P(y \mid do(m), x') P(x' \mid do(m))$, apply **Rule 2** ($P(y \mid do(m), x') = P(y \mid m, x')$) and **Rule 3** ($P(x' \mid do(m)) = P(x')$) to obtain the Frontdoor Formula.

### 3.4 Double Machine Learning (Neyman Orthogonality)

Given covariates $\mathbf{W} \in \mathbb{R}^{n \times p}$, outcome $\mathbf{Y} \in \mathbb{R}^n$, and treatment $\mathbf{X} \in \mathbb{R}^n$, define nuisance functions $\hat{g}(\mathbf{W}) = \hat{\mathbb{E}}[Y \mid \mathbf{W}]$ and $\hat{m}(\mathbf{W}) = \hat{\mathbb{E}}[X \mid \mathbf{W}]$. DML solves the **Neyman-orthogonal score**:

$$
\psi(D; \theta, \eta) = \big((Y - g(\mathbf{W})) - \theta(X - m(\mathbf{W}))\big)(X - m(\mathbf{W})),
$$

whose Gateaux derivative with respect to nuisance $\eta = (g, m)$ vanishes at the truth, giving $\sqrt{n}$-consistent estimation of $\theta$ even when $\hat{g}, \hat{m}$ converge at slower $n^{-1/4}$ ML rates:

$$
\hat{\theta}_{\text{DML}} = \frac{\sum_{i=1}^n (X_i - \hat{m}(\mathbf{W}_i))(Y_i - \hat{g}(\mathbf{W}_i))}{\sum_{i=1}^n (X_i - \hat{m}(\mathbf{W}_i))^2}.
$$

### 3.5 Step-by-Step "Trivial" Details Explained

1. **Why do Always-Takers and Never-Takers drop out of the LATE numerator?**
   By the Exclusion Restriction, $Z$ only affects $Y$ through $X$. For Always-Takers ($X(1)=X(0)=1$) and Never-Takers ($X(1)=X(0)=0$), $X$ does not change when $Z$ flips from $0$ to $1$, so $Y(Z=1) - Y(Z=0) = 0$. Only Compliers (and Defiers, ruled out by Monotonicity) contribute to $\mathbb{E}[Y \mid Z=1] - \mathbb{E}[Y \mid Z=0]$.
2. **Why is $G_{\overline{X}\underline{Z}}$ used in Rule 2 (action/observation exchange)?**
   Deleting outgoing edges from $Z$ ($G_{\underline{Z}}$) removes all *causal* paths from $Z$ to $Y$, leaving **only** backdoor/non-causal paths. If $Y \perp\!\!\!\perp Z \mid X, W$ in $G_{\overline{X}\underline{Z}}$, there is no unblocked confounding between $Z$ and $Y$, so observing $Z=z$ has the same effect as intervening $do(Z=z)$.
3. **Why does naive ML plug-in ($Y - \hat{g}(\mathbf{W})$ without residualizing $X$) fail?**
   Because regularization in $\hat{g}(\mathbf{W})$ leaves a bias of order $O(n^{-1/4})$ in $Y - \hat{g}(\mathbf{W})$ that correlates with $X$ through $\mathbf{W}$, making $\hat{\theta}$ biased and non-normal. Residualizing $X$ too makes the error a *product* of two $n^{-1/4}$ errors: $n^{-1/4} \times n^{-1/4} = n^{-1/2}$.

---

## 4. Algorithms, Failure Modes & Edge Cases

### 4.1 Cross-Fitted Double Machine Learning (DML)

1. Split the $n$ samples into $K$ folds $I_1, \dots, I_K$.
2. For each fold $k$, train $\hat{g}^{(-k)}(\mathbf{W})$ and $\hat{m}^{(-k)}(\mathbf{W})$ on all data *except* $I_k$.
3. Compute out-of-fold residuals $\tilde{Y}_i = Y_i - \hat{g}^{(-k)}(\mathbf{W}_i)$ and $\tilde{X}_i = X_i - \hat{m}^{(-k)}(\mathbf{W}_i)$ for $i \in I_k$.
4. Regress $\tilde{\mathbf{Y}}$ on $\tilde{\mathbf{X}}$ across all folds to obtain $\hat{\theta}_{\text{DML}} = \frac{\tilde{\mathbf{X}}^\top \tilde{\mathbf{Y}}}{\tilde{\mathbf{X}}^\top \tilde{\mathbf{X}}}$.

### 4.2 Failure Modes & Edge Cases

- **Weak Instruments:** When $\text{Cov}(Z, X) \approx 0$ (first-stage $F$-statistic $< 10$), the 2SLS denominator approaches zero, causing huge variance and finite-sample bias toward OLS.
- **Exclusion Restriction Violations:** If $Z$ has any direct path to $Y$ ($Z \to Y$) or shares an unobserved confounder with $Y$ ($Z \leftarrow U_2 \to Y$), $\hat{\beta}_{\text{IV}}$ is inconsistent and amplifies the bias by $1 / \text{Cov}(Z, X)$.
- **Overfitting Without Cross-Fitting in DML:** Evaluating $\hat{g}, \hat{m}$ in-sample on the same fold used to estimate $\theta$ reintroduces overfitting bias; sample splitting / cross-fitting is mandatory.

---

## 5. Lab & Companion Walkthrough

- **Python Lab ([ch05_iv_dml.py](ch05_iv_dml.py)):** Simulates $n = 50{,}000$ samples with unobserved confounding $U$ where naive OLS is biased ($> 3.2$) while the Wald/IV estimator recovers the true causal effect ($2.5$), and verifies Frisch–Waugh–Lovell / DML orthogonalization on non-linear confounding.
- **Solved Numericals ([02-Solved-Numericals.md](02-Solved-Numericals.md)):** Computes the Wald / IV estimator under unobserved confounding (Numerical 1) and demonstrates Frisch–Waugh–Lovell residualization algebra (Numerical 2).

---

## 6. Summary, Key Takeaways & Navigation

- **Instrumental Variables (2SLS / LATE):** Recovers causal effects despite unobserved confounding $U$ using an exogenous, relevant instrument $Z$, identifying LATE on Compliers under monotonicity.
- **$do$-Calculus:** Three complete graph-surgery rules (Insertion/Deletion of observations, Action/Observation exchange, Insertion/Deletion of actions) that derive any identifiable $do$-expression.
- **Double Machine Learning:** Combines Neyman-orthogonal scores with $K$-fold cross-fitting to achieve $\sqrt{n}$-consistent causal estimates using flexible ML nuisance models.

← [Previous: Ch 4 — Counterfactuals & Mediation](../Ch04-Counterfactuals-and-Mediation/01-Chapter-Notes.md) | [Module Index](../README.md)
