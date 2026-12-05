# Chapter 1: Probability, Graphs, SCMs & Simpson's Paradox

| Field | Details |
|---|---|
| **Module** | [Causal Inference — Pearl, Glymour & Jewell](../README.md) |
| **Book Chapters** | Chapter 1: Preliminaries — Statistical and Causal Models |
| **Prerequisites** | [Probability — Blitzstein & Hwang](../../AI-Probability-Blitzstein-Hwang-Stat110/README.md), [Statistics — Wasserman](../../AI-Statistics-Wasserman-All-of-Statistics/README.md) |
| **Companion Lab** | [ch01_simpson_scm.py](ch01_simpson_scm.py) |
| **Solved Numericals** | [02-Solved-Numericals.md](02-Solved-Numericals.md) |
| **Key Concepts** | Ladder of Causation, Structural Causal Models (SCMs), Causal Markov Factorization, Simpson's Paradox, Chains/Forks/Colliders |

---

## 1. Chapter Overview & Visual Architecture

Purely observational statistics cannot distinguish cause from correlation because infinitely many different causal mechanisms can generate the exact same joint distribution $P(X, Y, Z)$. This chapter introduces **Structural Causal Models (SCMs)** and **Directed Acyclic Graphs (DAGs)** as the formal language that separates passive observation from active intervention and counterfactual imagination, setting the stage for d-separation in [Chapter 2](../Ch02-d-Separation-and-Graphical-Models/01-Chapter-Notes.md).

```mermaid
flowchart LR
    R1["Rung 1: Association<br/>P(Y given X = x)"] -->|"Add DAG + do-operator"| R2["Rung 2: Intervention<br/>P(Y given do(X = x))"]
    R2 -->|"Add Structural Equations F + P(U)"| R3["Rung 3: Counterfactuals<br/>P(Y_x' given X = x, Y = y)"]
```

---

## 2. Beginner Intuition ("Why This Exists")

Why can't pure statistics answer causal questions? Because **two completely different causal mechanisms can produce the exact same joint probability distribution $P(X, Y, Z)$**. Pearl formalizes this hierarchy into three strictly ordered levels (**The Ladder of Causation**):

1. **Rung 1 — Association (Seeing):** $P(Y \mid X = x)$. *"If I observe a customer bought toothpaste, what is the probability they also buy floss?"* Purely observational; answered by joint distributions and supervised ML predictors.
2. **Rung 2 — Intervention (Doing):** $P(Y \mid do(X = x))$. *"If I double the price of toothpaste, what happens to sales?"* Requires changing the data-generating mechanism; cannot be answered from Rung 1 without causal assumptions (a DAG).
3. **Rung 3 — Counterfactuals (Imagining):** $P(Y_{X=x'} = y' \mid X = x, Y = y)$. *"I took aspirin ($X=1$) and my headache went away ($Y=1$). Would my headache have gone away ($Y_{X=0}=1$) had I not taken aspirin?"* Compares what actually happened to a parallel world; requires **Structural Causal Models (SCMs)**, not just a DAG.

**Simpson's Paradox** is the canonical failure mode of Rung-1 thinking: a drug can look *harmful* in the aggregated population while being *beneficial* in every subgroup (men and women). Without knowing whether the third variable $Z$ is a **confounder** ($X \leftarrow Z \to Y$) or a **mediator** ($X \to Z \to Y$), you cannot even decide whether to aggregate or stratify!

---

## 3. Core Mathematics & Derivations

### 3.1 Formal Definition of a Structural Causal Model (SCM)

An SCM is a 4-tuple $M = (\mathbf{U}, \mathbf{V}, \mathbf{F}, P(\mathbf{U}))$:

- $\mathbf{U} = \{U_1, \dots, U_k\} \in \mathbb{R}^k$: **exogenous** (background) variables determined outside the model, with probability distribution $P(\mathbf{U})$.
- $\mathbf{V} = \{V_1, \dots, V_n\} \in \mathbb{R}^n$: **endogenous** variables determined inside the model.
- $\mathbf{F} = \{f_1, \dots, f_n\}$: deterministic **structural equations** mapping parents and noise to each endogenous variable:

$$
V_i := f_i(\text{Pa}_i, U_i), \qquad i = 1, \dots, n,
$$

where $\text{Pa}_i \subseteq \mathbf{V} \setminus \{V_i\}$ are the **causal parents** of $V_i$.

- **Markovian SCM:** When all $U_i$ are mutually independent ($P(\mathbf{U}) = \prod_{i=1}^n P(U_i)$) and the graph $G$ induced by $\text{Pa}_i \to V_i$ is acyclic (a **DAG**), the joint distribution satisfies the **Causal Markov Factorization**:

$$
P(v_1, \dots, v_n) = \prod_{i=1}^n P(v_i \mid \text{pa}_i).
$$

For a linear Gaussian SCM on $n$ endogenous variables $\mathbf{V} \in \mathbb{R}^n$ with lower-triangular weight matrix $\mathbf{B} \in \mathbb{R}^{n \times n}$ (in topological order) and exogenous noise $\mathbf{U} \in \mathbb{R}^n$ with diagonal covariance $\mathbf{\Sigma}_U = \text{diag}(\sigma_1^2, \dots, \sigma_n^2)$:

$$
\mathbf{V} = \mathbf{B}\mathbf{V} + \mathbf{U} \implies \mathbf{V} = (\mathbf{I} - \mathbf{B})^{-1}\mathbf{U}, \qquad \text{Cov}(\mathbf{V}) = (\mathbf{I} - \mathbf{B})^{-1}\mathbf{\Sigma}_U (\mathbf{I} - \mathbf{B})^{-\top}.
$$

### 3.2 Algebraic Condition for Simpson's Paradox

Let $X \in \{0, 1\}$ (treatment), $Y \in \{0, 1\}$ (recovery), and $Z \in \{0, 1\}$ (confounder). Define subgroup rates $p_{xz} = P(Y=1 \mid X=x, Z=z)$ and conditional weights $w_1 = P(Z=1 \mid X=1)$, $w_0 = P(Z=1 \mid X=0)$.

Even if treatment helps in **both** subgroups ($p_{11} > p_{01}$ and $p_{10} > p_{00}$), the aggregate rate can reverse ($P(Y=1 \mid X=1) < P(Y=1 \mid X=0)$):

$$
w_1 p_{11} + (1 - w_1) p_{10} < w_0 p_{01} + (1 - w_0) p_{00}.
$$

Why? If $Z=1$ represents *harder/sicker* cases ($p_{x1} < p_{x0}$) AND sicker patients take the drug far more often ($w_1 \gg w_0$), the heavy weight $w_1$ on the low rate $p_{11}$ pulls down the overall drug average.

### 3.3 The Three Elemental Junctions & Information Flow

Every path in a DAG is built from three 3-node motifs:

1. **Chain ($X \to Z \to Y$):** $X$ and $Y$ are marginally dependent, but $X \perp\!\!\!\perp Y \mid Z$ (conditioning on $Z$ **blocks** the flow).
2. **Fork ($X \leftarrow Z \to Y$):** $X$ and $Y$ are marginally dependent (due to common cause $Z$), and $X \perp\!\!\!\perp Y \mid Z$ (conditioning on $Z$ **blocks** the confounding flow).
3. **Collider ($X \to Z \leftarrow Y$):** $X$ and $Y$ are **marginally independent** ($X \perp\!\!\!\perp Y$), **but** conditioning on $Z$ (or a descendant of $Z$) makes them **dependent** ($X \not\!\perp\!\!\!\perp Y \mid Z$).

### 3.4 Step-by-Step "Trivial" Details Explained

1. **Why does $P(v_1, \dots, v_n) = \prod_i P(v_i \mid \text{pa}_i)$ hold in a Markovian SCM?**
   By the probability chain rule, for any topological ordering $V_1, \dots, V_n$ of the DAG, $P(v_1, \dots, v_n) = \prod_{i=1}^n P(v_i \mid v_1, \dots, v_{i-1})$. Because $V_i := f_i(\text{Pa}_i, U_i)$ and $U_i$ is independent of all predecessors' $U_j$ (and hence of all non-descendants given $\text{Pa}_i$), $V_i$ depends on $\{V_1, \dots, V_{i-1}\}$ **only** through $\text{Pa}_i$.
2. **Why is $Y := 2X$ asymmetric while $Y = 2X$ is symmetric?**
   In algebra, $Y = 2X$ is a passive constraint satisfied by $(X=3, Y=6)$. In an SCM, $Y := 2X$ means Nature computes $Y$ *from* $X$. Under $do(X = 3)$, $Y$ becomes $6$. Under $do(Y = 6)$, we **delete** the equation for $Y$ and replace it with $Y := 6$ — leaving $X$ completely untouched.
3. **Why can't we use a statistical test to decide whether $Z$ is a confounder or a mediator?**
   Notice that $X \to Z \to Y$ (chain), $X \leftarrow Z \leftarrow Y$ (reversed chain), and $X \leftarrow Z \to Y$ (fork) **all** satisfy the exact same single conditional independence $X \perp\!\!\!\perp Y \mid Z$. They are **Markov equivalent** — identical in all Rung-1 statistics, yet opposite in causal direction.

---

## 4. Algorithms, Failure Modes & Edge Cases

### 4.1 Resolving Simpson's Paradox via Causal Structure

1. Draw the causal DAG relating treatment $X$, outcome $Y$, and covariate $Z$.
2. If $Z$ is a **confounder** ($X \leftarrow Z \to Y$), stratify by $Z$ and re-weight using the marginal distribution $P(Z)$: $P(Y \mid do(X=x)) = \sum_z P(Y \mid X=x, Z=z)P(Z=z)$.
3. If $Z$ is a **mediator** ($X \to Z \to Y$, e.g., blood pressure lowered by a drug), use the **aggregated** (unstratified) total effect $P(Y \mid X=x)$.

### 4.2 Failure Modes & Edge Cases

- **Unobserved Confounding (Semi-Markovian SCMs):** If $U_i$ and $U_j$ are correlated (often drawn as a bidirected dashed arc $V_i \leftrightarrow V_j$), the Causal Markov Factorization over observed variables $\mathbf{V}$ alone fails.
- **Cyclic Feedback Loops:** Standard DAGs and topological factorization fail when simultaneous feedback exists ($X \rightleftarrows Y$) unless unrolled across time steps ($X_t \to Y_t \to X_{t+1}$).
- **Conditioning on a Mediator or Collider:** Adjusting for a post-treatment mediator blocks part of the causal effect you want to measure; adjusting for a collider opens a spurious path.

---

## 5. Lab & Companion Walkthrough

- **Python Lab ([ch01_simpson_scm.py](ch01_simpson_scm.py)):** Verifies the classic Simpson's Paradox drug-recovery table numerically (showing subgroup rates reverse upon aggregation and recovering the true causal effect via marginal $P(Z)$ weighting) and simulates a linear SCM to confirm analytical vs. Monte Carlo variances and covariances under $do(X=x)$ vs. $do(Y=y)$.
- **Solved Numericals ([02-Solved-Numericals.md](02-Solved-Numericals.md)):** Works through the exact arithmetic of Simpson's Paradox (Numerical 1) and computes $\text{Var}(X)$, $\text{Var}(Y)$, and $\text{Cov}(X, Y)$ in a linear SCM before and after intervention (Numerical 2).

---

## 6. Summary, Key Takeaways & Navigation

- **Three Rungs:** Association (Rung 1), Intervention (Rung 2), and Counterfactuals (Rung 3) are strictly ordered; Rung-1 data alone cannot answer Rung-2 or Rung-3 queries.
- **SCMs vs. Equations:** Structural assignments ($:=$) encode causal direction and asymmetry under the $do$-operator.
- **Simpson's Paradox:** Aggregation vs. stratification cannot be resolved by $p$-values; it requires knowing whether $Z$ is a confounder or a mediator.
- **Three Motifs:** Chains and forks are blocked by conditioning on the middle node; colliders are blocked *until* you condition on the middle node or its descendants.

[Module Index](../README.md) | [Next: Ch 2 — d-Separation & Graphical Models](../Ch02-d-Separation-and-Graphical-Models/01-Chapter-Notes.md) →
