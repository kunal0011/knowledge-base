# Chapter 4: Counterfactuals, Probabilities of Causation & Mediation (Deep Dive)

## 1. Beginner Intuition
Interventions (Rung 2) tell us what happens on average if we treat a new population. **Counterfactuals (Rung 3)** tell us what would have happened to *this specific person* given what we already observed about them.
In law, medicine, and AI safety, we ask: *"Alice took the drug ($X=1$) and recovered ($Y=1$). Was the drug **necessary** for her recovery, or would she have recovered anyway?"*

## 2. Core Mathematics

### 2.1 The 3-Step Counterfactual Algorithm (Formal)
Given SCM $M = (\mathbf{U}, \mathbf{V}, \mathbf{F}, P(\mathbf{U}))$ and observed evidence $\mathbf{E} = \mathbf{e}$:
1. **Abduction:** Compute posterior $P(\mathbf{U} \mid \mathbf{E} = \mathbf{e})$ using Bayes' rule.
2. **Action:** Form mutilated SCM $M_x$ by replacing $X := f_X(\text{Pa}_X, U_X)$ with $X := x$.
3. **Prediction:** Compute $\mathbb{E}_{P(\mathbf{U} \mid \mathbf{E}=\mathbf{e})}[Y^{M_x}(\mathbf{U})]$.

### 2.2 Probabilities of Causation (PN, PS, PNS) & Sharp Bounds
For binary $X, Y \in \{0, 1\}$:
- **Probability of Necessity (PN):** Given $X=1, Y=1$, would $Y$ have been $0$ had $X=0$?
  $$\text{PN} = P(Y_0 = 0 \mid X = 1, Y = 1).$$
- **Probability of Sufficiency (PS):** Given $X=0, Y=0$, would $Y$ have been $1$ had $X=1$?
  $$\text{PS} = P(Y_1 = 1 \mid X = 0, Y = 0).$$
- **Probability of Necessity & Sufficiency (PNS):** Probability a unit is a "responder" ($Y_1 = 1$ AND $Y_0 = 0$):
  $$\text{PNS} = P(Y_1 = 1, Y_0 = 0).$$
- **Fréchet-Hoeffding Bounds (No Monotonicity):** Because $Y_1$ and $Y_0$ are never observed simultaneously, PNS is only partially identifiable:
  $$\max\big(0,\, P(Y_1=1) - P(Y_0=1)\big) \le \text{PNS} \le \min\big(P(Y_1=1),\, P(Y_0=0)\big).$$
- **Exact Identification Under Monotonicity ($Y_1 \ge Y_0$ — treatment never hurts anyone):**
  $$\text{PNS} = P(Y=1 \mid do(X=1)) - P(Y=1 \mid do(X=0)), \qquad \text{PN} = \frac{\text{PNS}}{P(X=1, Y=1) / \text{?}} \to \frac{P(Y_1=1) - P(Y_0=1)}{P(Y=1 \mid X=1)} \text{ (if no confounding)}.$$

### 2.3 Controlled vs. Natural Direct & Indirect Effects (Mediation Formula)
- **Controlled Direct Effect (CDE):** Fix mediator at $M = m$ for everyone: $\text{CDE}(m) = \mathbb{E}[Y_{1, m} - Y_{0, m}]$.
- **Natural Direct Effect (NDE):** Fix mediator at each unit's *own* baseline $M_0$: $\text{NDE} = \mathbb{E}[Y_{1, M_0} - Y_{0, M_0}]$.
- **Mediation Formula (under sequential ignorability):**
  $$\text{NDE} = \sum_m \big(\mathbb{E}[Y \mid X=1, M=m] - \mathbb{E}[Y \mid X=0, M=m]\big) P(M=m \mid X=0),$$
  $$\text{NIE} = \sum_m \mathbb{E}[Y \mid X=0, M=m]\big(P(M=m \mid X=1) - P(M=m \mid X=0)\big).$$

---

## 3. Step-by-Step "Trivial" Details Explained
1. **Why can't randomized experiments (RCTs) identify PNS without monotonicity?**
   An RCT gives $P(Y_1=1)$ and $P(Y_0=1)$ separately (marginals), **not** the joint $P(Y_1=1, Y_0=0)$! For example, if $P(Y_1=1) = 0.5$ and $P(Y_0=1) = 0.5$, the ATE is $0$: either the drug did nothing for anyone ($\text{PNS} = 0$), OR the drug cured $50\%$ of people and killed the other $50\%$ ($\text{PNS} = 0.5$)!
2. **Why does Monotonicity ($Y_1 \ge Y_0$) collapse the bounds to a point?**
   Monotonicity forbids the "hurt" group ($Y_1=0, Y_0=1$), setting $P(Y_1=0, Y_0=1) = 0$. Since $P(Y_1=1) - P(Y_0=1) = P(Y_1=1, Y_0=0) - P(Y_1=0, Y_0=1)$, setting the second term to $0$ makes $\text{PNS} = \text{ATE}$!
3. **Why is ETT ($\mathbb{E}[Y_1 - Y_0 \mid X=1]$) different from ATE ($\mathbb{E}[Y_1 - Y_0]$)?**
   Because the people who *chose* treatment ($X=1$) may respond differently to it than the people who avoided it ($X=0$).
