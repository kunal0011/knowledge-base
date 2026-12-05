# Chapter 3: Interventions, Backdoor, Frontdoor & Doubly Robust Estimators (Deep Dive)

## 1. Beginner Intuition
How do we turn observational data into **randomized-trial answers** $P(Y \mid do(X=x))$?
An intervention $do(X = x)$ surgically removes all natural causes of $X$ (deleting incoming arrows to $X$ in the **mutilated graph** $G_{\overline{X}}$) and forces $X = x$. Whenever we can rewrite $P(Y \mid do(X=x))$ purely in terms of observational probabilities $P(\mathbf{V})$, we say the causal effect is **identifiable**.

## 2. Core Mathematics

### 2.1 Truncated Factorization (The $g$-Formula)
In a Markovian DAG, $P(\mathbf{v}) = \prod_i P(v_i \mid \text{pa}_i)$. Intervening $do(X = x)$ replaces $P(x \mid \text{pa}_X)$ with $\mathbb{I}(X = x)$, yielding:
$$P(\mathbf{v} \mid do(X = x)) = \prod_{V_i \ne X} P(v_i \mid \text{pa}_i) \Big|_{X = x}.$$
Summing over all non-$Y$ variables $\mathbf{S} = \mathbf{V} \setminus \{X, Y\}$ when $\mathbf{Z} = \text{Pa}_X$:
$$P(y \mid do(X = x)) = \sum_{\mathbf{z}} P(y \mid x, \mathbf{z}) P(\mathbf{z}).$$

### 2.2 Backdoor Criterion, Propensity Scores & AIPW (Doubly Robust)
If $\mathbf{Z}$ satisfies the **Backdoor Criterion** relative to $(X, Y)$ (no descendants of $X$, blocks all paths into $X$), then **conditional ignorability** holds: $(Y_0, Y_1) \perp\!\!\!\perp X \mid \mathbf{Z}$.
1. **Outcome Regression (G-computation):** $\hat{\tau}_{\text{OR}} = \frac{1}{n}\sum_{i=1}^n \big(\hat{\mu}_1(\mathbf{Z}_i) - \hat{\mu}_0(\mathbf{Z}_i)\big)$, where $\hat{\mu}_x(\mathbf{z}) \approx \mathbb{E}[Y \mid X=x, \mathbf{Z}=\mathbf{z}]$.
2. **Inverse Probability Weighting (IPW):** Let propensity score $e(\mathbf{z}) = P(X=1 \mid \mathbf{Z}=\mathbf{z}) \in (0, 1)$ (**positivity**):
   $$\hat{\tau}_{\text{IPW}} = \frac{1}{n}\sum_{i=1}^n \left(\frac{X_i Y_i}{\hat{e}(\mathbf{Z}_i)} - \frac{(1 - X_i) Y_i}{1 - \hat{e}(\mathbf{Z}_i)}\right).$$
3. **Augmented IPW (AIPW — Doubly Robust Estimator):**
   $$\hat{\tau}_{\text{AIPW}} = \frac{1}{n}\sum_{i=1}^n \left[\hat{\mu}_1(\mathbf{Z}_i) - \hat{\mu}_0(\mathbf{Z}_i) + \frac{X_i(Y_i - \hat{\mu}_1(\mathbf{Z}_i))}{\hat{e}(\mathbf{Z}_i)} - \frac{(1 - X_i)(Y_i - \hat{\mu}_0(\mathbf{Z}_i))}{1 - \hat{e}(\mathbf{Z}_i)}\right].$$
   **Double Robustness Theorem:** $\hat{\tau}_{\text{AIPW}}$ is consistent if **EITHER** the outcome model $\hat{\mu}_x(\mathbf{z})$ **OR** the propensity model $\hat{e}(\mathbf{z})$ is correctly specified!

### 2.3 Full Derivation of the Frontdoor Formula
Suppose $X \to M \to Y$ with unobserved $X \leftarrow U \to Y$. Under $do(X=x)$:
$$P(Y = y \mid do(X = x)) = \sum_m P(M = m \mid do(X = x)) \, P(Y = y \mid do(X = x), do(M = m)).$$
1. Since there is no unblocked backdoor path $X \to M$ (collider $X \leftarrow U \to Y \leftarrow M$? No, $U$ doesn't point to $M$), $P(M = m \mid do(X = x)) = P(M = m \mid X = x)$.
2. $X$ only affects $Y$ through $M$, so $P(Y = y \mid do(X=x), do(M=m)) = P(Y = y \mid do(M=m))$.
3. Applying Backdoor Adjustment to $(M, Y)$ using $\mathbf{Z} = \{X\}$ (which blocks $M \leftarrow X \leftarrow U \to Y$!):
   $$P(Y = y \mid do(M = m)) = \sum_{x'} P(Y = y \mid M = m, X = x') P(X = x').$$
Combining (1)–(3) yields the Frontdoor Formula!

---

## 3. Step-by-Step "Trivial" Details Explained
1. **Why is AIPW consistent if ONLY $\hat{\mu}_x$ is right (even if $\hat{e}$ is completely wrong)?**
   Look at the residual term $\mathbb{E}\left[\frac{X(Y - \mu_1(\mathbf{Z}))}{\hat{e}(\mathbf{Z})}\right]$. By iterated expectations conditioned on $(X, \mathbf{Z})$, $\mathbb{E}[Y - \mu_1(\mathbf{Z}) \mid X=1, \mathbf{Z}] = \mu_1(\mathbf{Z}) - \mu_1(\mathbf{Z}) = 0$! So the IPW correction term vanishes in expectation, leaving $\mathbb{E}[\hat{\mu}_1(\mathbf{Z}) - \hat{\mu}_0(\mathbf{Z})] = \tau$.
2. **Why is AIPW consistent if ONLY $\hat{e}$ is right (even if $\hat{\mu}_x$ is completely wrong)?**
   Regroup the $X=1$ part as $\frac{X Y}{e(\mathbf{Z})} + \left(1 - \frac{X}{e(\mathbf{Z})}\right)\hat{\mu}_1(\mathbf{Z})$. Conditioned on $\mathbf{Z}$, $\mathbb{E}[X / e(\mathbf{Z}) \mid \mathbf{Z}] = \frac{e(\mathbf{Z})}{e(\mathbf{Z})} = 1$, so $\mathbb{E}[1 - X/e(\mathbf{Z}) \mid \mathbf{Z}] = 0$! The wrong $\hat{\mu}_1(\mathbf{Z})$ drops out completely!
3. **Why does Positivity ($0 < P(X=1 \mid \mathbf{Z}=\mathbf{z}) < 1$) matter so much?**
   If some subgroup $\mathbf{z}$ *never* receives treatment ($e(\mathbf{z}) = 0$), then $1/e(\mathbf{z}) = \infty$ and no data exists to estimate $\mathbb{E}[Y \mid X=1, \mathbf{Z}=\mathbf{z}]$ without pure extrapolation!
