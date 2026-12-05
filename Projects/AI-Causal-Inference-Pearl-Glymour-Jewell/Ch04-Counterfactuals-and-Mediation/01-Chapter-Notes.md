# Chapter 4: Counterfactuals, Probabilities of Causation & Mediation

| Field | Details |
|---|---|
| **Module** | [Causal Inference — Pearl, Glymour & Jewell](../README.md) |
| **Book Chapters** | Chapter 4: Counterfactuals and Their Applications |
| **Prerequisites** | [Chapter 3 — Interventions, Backdoor & Frontdoor](../Ch03-Interventions-Backdoor-and-Frontdoor/01-Chapter-Notes.md) |
| **Companion Lab** | [ch04_counterfactuals.py](ch04_counterfactuals.py) |
| **Solved Numericals** | [02-Solved-Numericals.md](02-Solved-Numericals.md) |
| **Key Concepts** | Abduction–Action–Prediction, PN / PS / PNS, Fréchet–Hoeffding Bounds, Monotonicity, ETT, CDE / NDE / NIE (Mediation Formula) |

---

## 1. Chapter Overview & Visual Architecture

Interventions in [Chapter 3](../Ch03-Interventions-Backdoor-and-Frontdoor/01-Chapter-Notes.md) operate on Rung 2 (population-level $do$-queries). This chapter ascends to **Rung 3: Counterfactuals**, where we condition on observed evidence for a specific unit and ask what *would have happened* under a different action. We formalize the **3-step Abduction–Action–Prediction algorithm**, bound and identify **Probabilities of Causation (PN, PS, PNS)**, and decompose total effects into **Natural Direct and Indirect Effects (NDE/NIE)**.

```mermaid
flowchart LR
    E["Observed Evidence E = e<br/>(Actual World)"] -->|"1. Abduction"| U["Posterior P(U given E = e)"]
    U -->|"2. Action: M -> M_x"| M["Mutilated SCM M_x<br/>(Counterfactual World)"]
    M -->|"3. Prediction"| CF["Counterfactual Query<br/>E[Y_x given E = e]"]
```

---

## 2. Beginner Intuition ("Why This Exists")

Interventions (Rung 2) tell us what happens on average if we treat a new population. **Counterfactuals (Rung 3)** tell us what would have happened to *this specific person* given what we already observed about them.

In law, medicine, and AI safety, we ask: *"Alice took the drug ($X=1$) and recovered ($Y=1$). Was the drug **necessary** for her recovery, or would she have recovered anyway?"* Because a DAG alone does not specify the functional form of $f_i$ or the noise distribution $P(\mathbf{U})$, Rung-3 queries require a full **Structural Causal Model (SCM)** — or structural assumptions like **monotonicity** to tighten partial-identification bounds.

---

## 3. Core Mathematics & Derivations

### 3.1 The 3-Step Counterfactual Algorithm (Formal)

Given an SCM $M = (\mathbf{U}, \mathbf{V}, \mathbf{F}, P(\mathbf{U}))$ with exogenous vector $\mathbf{U} \in \mathbb{R}^k$, endogenous vector $\mathbf{V} \in \mathbb{R}^n$, and observed evidence $\mathbf{E} = \mathbf{e}$:

1. **Abduction:** Update $P(\mathbf{U})$ using the observed evidence to compute the posterior $P(\mathbf{U} \mid \mathbf{E} = \mathbf{e})$ via Bayes' rule (or invert $\mathbf{F}$ directly when equations are deterministic and invertible).
2. **Action:** Form the mutilated SCM $M_x$ by replacing the structural equation $X := f_X(\text{Pa}_X, U_X)$ with the constant assignment $X := x$.
3. **Prediction:** Compute the counterfactual expectation under $M_x$ using the abducted posterior:

$$
\mathbb{E}[Y_x \mid \mathbf{E} = \mathbf{e}] = \mathbb{E}_{P(\mathbf{U} \mid \mathbf{E}=\mathbf{e})}\big[Y^{M_x}(\mathbf{U})\big].
$$

For a linear SCM $\mathbf{V} = \mathbf{B}\mathbf{V} + \mathbf{U}$ with $\mathbf{B} \in \mathbb{R}^{n \times n}$, Abduction recovers $\mathbf{u} = (\mathbf{I} - \mathbf{B})\mathbf{v}_{\text{obs}}$ exactly, and Prediction solves $(\mathbf{I} - \mathbf{B}_{x})\mathbf{v}_{\text{cf}} = \mathbf{u}_{\text{cf}}$ where row $X$ of $\mathbf{B}$ is zeroed and $u_X$ is replaced by $x$.

### 3.2 Probabilities of Causation (PN, PS, PNS) & Sharp Bounds

For binary $X, Y \in \{0, 1\}$:

- **Probability of Necessity (PN):** Given $X=1, Y=1$, would $Y$ have been $0$ had $X=0$?

$$
\text{PN} = P(Y_0 = 0 \mid X = 1, Y = 1).
$$

- **Probability of Sufficiency (PS):** Given $X=0, Y=0$, would $Y$ have been $1$ had $X=1$?

$$
\text{PS} = P(Y_1 = 1 \mid X = 0, Y = 0).
$$

- **Probability of Necessity & Sufficiency (PNS):** Probability a unit is a "responder" ($Y_1 = 1$ AND $Y_0 = 0$):

$$
\text{PNS} = P(Y_1 = 1, Y_0 = 0).
$$

- **Fréchet–Hoeffding Bounds (No Monotonicity):** Because $Y_1$ and $Y_0$ are never observed simultaneously for the same unit, PNS is only partially identifiable:

$$
\max\big(0,\, P(Y_1=1) - P(Y_0=1)\big) \le \text{PNS} \le \min\big(P(Y_1=1),\, P(Y_0=0)\big).
$$

- **Exact Identification Under Monotonicity ($Y_1 \ge Y_0$ — treatment never hurts anyone):**

$$
\text{PNS} = P(Y=1 \mid do(X=1)) - P(Y=1 \mid do(X=0)),
$$

$$
\text{PN} = \frac{P(Y=1) - P(Y=1 \mid do(X=0))}{P(X=1, Y=1)} \quad \xrightarrow{\text{no confounding}} \quad \frac{P(Y=1 \mid X=1) - P(Y=1 \mid X=0)}{P(Y=1 \mid X=1)}.
$$

### 3.3 Controlled vs. Natural Direct & Indirect Effects (Mediation Formula)

For treatment $X$, mediator $M$, and outcome $Y$:

- **Controlled Direct Effect (CDE):** Fix the mediator at $M = m$ for everyone:

$$
\text{CDE}(m) = \mathbb{E}[Y_{1, m} - Y_{0, m}].
$$

- **Natural Direct Effect (NDE):** Fix the mediator at each unit's *own* baseline $M_0$ while toggling $X$:

$$
\text{NDE} = \mathbb{E}[Y_{1, M_0} - Y_{0, M_0}].
$$

- **Natural Indirect Effect (NIE):** Hold $X = 0$ (or $X = 1$) and shift the mediator from $M_0$ to $M_1$:

$$
\text{NIE} = \mathbb{E}[Y_{0, M_1} - Y_{0, M_0}], \qquad \text{Total Effect} = \text{NDE} - \text{NIE}_{\text{rev}} \text{ (in linear models: } \text{TE} = \text{NDE} + \text{NIE}\text{)}.
$$

- **Mediation Formula (under sequential ignorability):**

$$
\text{NDE} = \sum_m \big(\mathbb{E}[Y \mid X=1, M=m] - \mathbb{E}[Y \mid X=0, M=m]\big) P(M=m \mid X=0),
$$

$$
\text{NIE} = \sum_m \mathbb{E}[Y \mid X=0, M=m]\big(P(M=m \mid X=1) - P(M=m \mid X=0)\big).
$$

### 3.4 Step-by-Step "Trivial" Details Explained

1. **Why can't randomized experiments (RCTs) identify PNS without monotonicity?**
   An RCT gives $P(Y_1=1)$ and $P(Y_0=1)$ separately (marginals), **not** the joint $P(Y_1=1, Y_0=0)$. For example, if $P(Y_1=1) = 0.5$ and $P(Y_0=1) = 0.5$, the ATE is $0$: either the drug did nothing for anyone ($\text{PNS} = 0$), OR the drug cured $50\%$ of people and killed the other $50\%$ ($\text{PNS} = 0.5$).
2. **Why does Monotonicity ($Y_1 \ge Y_0$) collapse the bounds to a point?**
   Monotonicity forbids the "hurt" group ($Y_1=0, Y_0=1$), setting $P(Y_1=0, Y_0=1) = 0$. Since $P(Y_1=1) - P(Y_0=1) = P(Y_1=1, Y_0=0) - P(Y_1=0, Y_0=1)$, setting the second term to $0$ makes $\text{PNS} = \text{ATE}$.
3. **Why is ETT ($\mathbb{E}[Y_1 - Y_0 \mid X=1]$) different from ATE ($\mathbb{E}[Y_1 - Y_0]$)?**
   Because the people who *chose* treatment ($X=1$) may have different baseline characteristics or treatment responsiveness than the people who avoided it ($X=0$).

---

## 4. Algorithms, Failure Modes & Edge Cases

### 4.1 Counterfactual Evaluation Algorithm

1. Given observed sample $\mathbf{v}_{\text{obs}}$, solve for exogenous noise $\mathbf{u}$ (deterministic inversion) or sample $\mathbf{u} \sim P(\mathbf{U} \mid \mathbf{E} = \mathbf{e})$ (stochastic SCM).
2. Mutate the structural equations $\mathbf{F} \to \mathbf{F}_x$ by clamping $X := x$.
3. Forward-propagate $\mathbf{u}$ through $\mathbf{F}_x$ in topological order to read off $Y_x(\mathbf{u})$.

### 4.2 Failure Modes & Edge Cases

- **Unidentifiable Counterfactuals from Observational + RCT Data Alone:** Different SCMs with identical Rung-1 and Rung-2 distributions can produce opposite Rung-3 counterfactuals (e.g., XOR vs. independent noise).
- **Monotonicity Violations:** If a treatment helps some patients and harms others, assuming $Y_1 \ge Y_0$ yields an invalid point estimate for PN/PNS; always report Fréchet–Hoeffding bounds when monotonicity is questionable.
- **Cross-World Confounding in Mediation:** NDE and NIE require *no treatment-induced mediator-outcome confounder* ($X \to W \to M, Y$ breaks sequential ignorability for NDE/NIE, though CDE remains identifiable).

---

## 5. Lab & Companion Walkthrough

- **Python Lab ([ch04_counterfactuals.py](ch04_counterfactuals.py)):** Implements the 3-step Abduction–Action–Prediction algorithm on a linear SCM (abducting $u_z = 2, u_y = 2$ to predict $Y_{X=2} = 22$) and runs a $10{,}000$-sample Monte Carlo simulation verifying $\text{NDE} + \text{NIE} = \text{TE}$ in linear mediation.
- **Solved Numericals ([02-Solved-Numericals.md](02-Solved-Numericals.md)):** Solves a step-by-step counterfactual query in a 3-variable linear SCM (Numerical 1) and derives NDE, NIE, and TE analytically for a linear mediation model (Numerical 2).

---

## 6. Summary, Key Takeaways & Navigation

- **3-Step Counterfactuals:** Abduction ($P(\mathbf{U} \mid \mathbf{E}=\mathbf{e})$) $\to$ Action ($M_x$) $\to$ Prediction ($\mathbb{E}[Y^{M_x}(\mathbf{U})]$).
- **Probabilities of Causation:** PN, PS, and PNS are generally only bounded (Fréchet–Hoeffding); **monotonicity** ($Y_1 \ge Y_0$) collapses them to point-identified formulas.
- **Mediation:** CDE fixes $M=m$ externally, whereas NDE/NIE use each unit's natural baseline $M_0$ and decompose the total effect under sequential ignorability.

← [Previous: Ch 3 — Interventions, Backdoor & Frontdoor](../Ch03-Interventions-Backdoor-and-Frontdoor/01-Chapter-Notes.md) | [Module Index](../README.md) | [Next: Ch 5 — Causal ML, IV & Do-Calculus](../Ch05-Causal-ML-IV-and-Do-Calculus/01-Chapter-Notes.md) →
