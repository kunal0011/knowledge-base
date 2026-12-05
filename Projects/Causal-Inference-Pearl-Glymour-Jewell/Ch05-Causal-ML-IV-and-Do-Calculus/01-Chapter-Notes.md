# Chapter 5: Causal ML, Instrumental Variables (2SLS / LATE) & $do$-Calculus (Deep Dive)

## 1. Beginner Intuition
When an unobserved confounder $U$ breaks the Backdoor Criterion and no clean mediator exists for the Frontdoor Criterion, we have two remaining superpowers:
1. **Instrumental Variables (IV):** Exploit a natural or randomized encouragement $Z$ that nudges $X$ without directly touching $Y$.
2. **$do$-Calculus:** A complete set of 3 syntactic graph-transformation rules proved by Pearl & Tian to derive *any* identifiable causal query $P(Y \mid do(X))$ from observational data whenever it is identifiable!

## 2. Core Mathematics

### 2.1 Two-Stage Least Squares (2SLS) Matrix Derivation
Given outcome $\mathbf{Y} = \mathbf{X}\boldsymbol{\beta} + \boldsymbol{\epsilon}$ where $\mathbb{E}[\mathbf{X}^\top \boldsymbol{\epsilon}] \ne \mathbf{0}$ (endogeneity/confounding), and instruments $\mathbf{Z}$ satisfying:
1. **Relevance:** $\text{rank}(\mathbb{E}[\mathbf{Z}^\top \mathbf{X}]) = k$ (first-stage correlation).
2. **Exogeneity / Exclusion:** $\mathbb{E}[\mathbf{Z}^\top \boldsymbol{\epsilon}] = \mathbf{0}$.

Project $\mathbf{X}$ onto the column space of $\mathbf{Z}$ via $\mathbf{P}_Z = \mathbf{Z}(\mathbf{Z}^\top \mathbf{Z})^{-1}\mathbf{Z}^\top$, giving $\hat{\mathbf{X}} = \mathbf{P}_Z \mathbf{X}$:
$$\hat{\boldsymbol{\beta}}_{\text{2SLS}} = (\hat{\mathbf{X}}^\top \hat{\mathbf{X}})^{-1} \hat{\mathbf{X}}^\top \mathbf{Y} = (\mathbf{X}^\top \mathbf{P}_Z \mathbf{X})^{-1} \mathbf{X}^\top \mathbf{P}_Z \mathbf{Y}.$$
When $k = 1$ (scalar $X, Z$), this simplifies to $\frac{\text{Cov}(Z, Y)}{\text{Cov}(Z, X)}$.

### 2.2 LATE Theorem (Imbens & Angrist, 1994)
With binary instrument $Z \in \{0, 1\}$ and binary treatment $X(z) \in \{0, 1\}$, every individual belongs to one of 4 principal strata:
1. **Compliers:** $X(0)=0, X(1)=1$ (take treatment iff encouraged).
2. **Always-Takers:** $X(0)=1, X(1)=1$.
3. **Never-Takers:** $X(0)=0, X(1)=0$.
4. **Defiers:** $X(0)=1, X(1)=0$.

Assuming **Monotonicity** (no Defiers: $X(1) \ge X(0)$), the Wald ratio identifies the **Local Average Treatment Effect (LATE)** specifically on **Compliers**:
$$\frac{\mathbb{E}[Y \mid Z=1] - \mathbb{E}[Y \mid Z=0]}{\mathbb{E}[X \mid Z=1] - \mathbb{E}[X \mid Z=0]} = \mathbb{E}[Y_1 - Y_0 \mid X(1) > X(0)].$$

### 2.3 Deriving the Frontdoor Formula Step-by-Step with the 3 Rules of $do$-Calculus
Goal: express $P(y \mid do(x))$ in $X \to M \to Y$ with $X \leftarrow U \to Y$ without $do$:
1. Introduce $M$: $P(y \mid do(x)) = \sum_m P(y \mid do(x), m) P(m \mid do(x))$.
2. **Rule 2** on $P(m \mid do(x))$: in $G_{\underline{X}}$, $X \perp\!\!\!\perp M$ (no backdoor $X \leftarrow \dots \to M$), so $P(m \mid do(x)) = P(m \mid x)$.
3. **Rule 2** on $P(y \mid do(x), m)$: in $G_{\overline{X}\underline{M}}$, $(Y \perp\!\!\!\perp M \mid X)$, so $P(y \mid do(x), m) = P(y \mid do(x), do(m))$.
4. **Rule 3** on $P(y \mid do(x), do(m))$: in $G_{\overline{X}\overline{M}}$, $(Y \perp\!\!\!\perp X \mid M)$, so $P(y \mid do(x), do(m)) = P(y \mid do(m))$.
5. Expand $P(y \mid do(m)) = \sum_{x'} P(y \mid do(m), x') P(x' \mid do(m))$, apply **Rule 2** ($P(y \mid do(m), x') = P(y \mid m, x')$) and **Rule 3** ($P(x' \mid do(m)) = P(x')$) to obtain the Frontdoor Formula!

### 2.4 Double Machine Learning (Neyman Orthogonality)
To prevent ML regularization bias in $\hat{g}(\mathbf{W}) = \mathbb{E}[Y \mid \mathbf{W}]$ and $\hat{m}(\mathbf{W}) = \mathbb{E}[X \mid \mathbf{W}]$ from slowing convergence of $\hat{\theta}$, DML solves the **Neyman-orthogonal score**:
$$\psi(D; \theta, \eta) = \big((Y - g(\mathbf{W})) - \theta(X - m(\mathbf{W}))\big)(X - m(\mathbf{W})),$$
whose Gateaux derivative w.r.t. nuisance $\eta = (g, m)$ vanishes at the truth, giving $\sqrt{n}$-consistent estimation even when $\hat{g}, \hat{m}$ converge at $n^{-1/4}$ rates!

---

## 3. Step-by-Step "Trivial" Details Explained
1. **Why do Always-Takers and Never-Takers drop out of the LATE numerator?**
   By the Exclusion Restriction, $Z$ only affects $Y$ through $X$. For Always-Takers ($X(1)=X(0)=1$) and Never-Takers ($X(1)=X(0)=0$), $X$ does not change when $Z$ flips from $0$ to $1$, so $Y(Z=1) - Y(Z=0) = 0$! Only Compliers (and Defiers, ruled out by Monotonicity) contribute to $\mathbb{E}[Y \mid Z=1] - \mathbb{E}[Y \mid Z=0]$!
2. **Why is $G_{\overline{X}\underline{Z}}$ used in Rule 2 (action/observation exchange)?**
   Deleting outgoing edges from $Z$ ($G_{\underline{Z}}$) removes all *causal* paths from $Z$ to $Y$, leaving **only** backdoor/non-causal paths! If $Y \perp\!\!\!\perp Z \mid X, W$ in $G_{\overline{X}\underline{Z}}$, there is no unblocked confounding between $Z$ and $Y$, so observing $Z=z$ has the same effect as intervening $do(Z=z)$!
3. **Why does naive ML plug-in ($Y - \hat{g}(\mathbf{W})$ without residualizing $X$) fail?**
   Because regularization in $\hat{g}(\mathbf{W})$ leaves a bias of order $O(n^{-1/4})$ in $Y - \hat{g}(\mathbf{W})$ that correlates with $X$ through $\mathbf{W}$, making $\hat{\theta}$ biased and non-normal. Residualizing $X$ too makes the error a *product* of two $n^{-1/4}$ errors: $n^{-1/4} \times n^{-1/4} = n^{-1/2}$!
