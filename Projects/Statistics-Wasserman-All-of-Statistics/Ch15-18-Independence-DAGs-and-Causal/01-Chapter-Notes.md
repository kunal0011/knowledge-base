# Chapters 15–18: Contingency Tables, DAGs & Causal Inference

> **Reference:** Wasserman, *All of Statistics*, Ch. 15–18  
> **Solved Numericals:** [02-Solved-Numericals.md](02-Solved-Numericals.md) | **Lab:** [ch15_18_causal_dags.py](ch15_18_causal_dags.py)

---

## 1. Contingency Tables & Independence (Chapter 15)

For an $I \times J$ table of observed counts $O_{ij}$ with row sums $R_i$, col sums $C_j$, and total $N$, under $H_0$ (independence) expected counts are $E_{ij} = \frac{R_i C_j}{N}$:

$$
\chi^2 = \sum_{i=1}^I \sum_{j=1}^J \frac{(O_{ij} - E_{ij})^2}{E_{ij}} \xrightarrow{d} \chi^2_{(I-1)(J-1)}
$$

---

## 2. Directed Graphical Models & d-Separation (Chapter 17)

A **DAG** factors a joint distribution via parents $\text{pa}(X_i)$: $p(x_1, \dots, x_d) = \prod_{i=1}^d p(x_i \mid x_{\text{pa}(i)})$.

### The Three Basic Triples (d-Separation Rules)
1. **Chain ($A \to B \to C$):** Conditioning on $B$ **blocks** the path ($A \perp C \mid B$).
2. **Fork / Common Cause ($A \leftarrow B \to C$):** Conditioning on $B$ **blocks** the path ($A \perp C \mid B$).
3. **Collider ($A \to B \leftarrow C$):** Unconditioned, $B$ **blocks** the path ($A \perp C$)! Conditioning on $B$ (or a descendant of $B$) **opens** the path ("explaining away": $A \not\perp C \mid B$)!

---

## 3. Causal Inference: Correlation $\neq$ Causation (Chapter 16)

### Potential Outcomes (Neyman–Rubin) & Confounding
Each unit has two potential outcomes: $Y(1)$ (if treated, $T=1$) and $Y(0)$ (if control, $T=0$). We only observe $Y = T \cdot Y(1) + (1 - T) \cdot Y(0)$.
- **Average Treatment Effect (ATE):** $\theta = \mathbb{E}[Y(1) - Y(0)]$.
- **Why $\mathbb{E}[Y \mid T=1] - \mathbb{E}[Y \mid T=0] \neq \text{ATE}$ in observational data:** Confounders $Z$ (e.g. age/severity) affect both $T$ and $Y$!
- **Back-Door Adjustment (Ignorability given $Z$):** If $(Y(0), Y(1)) \perp T \mid Z$:

$$
\mathbb{E}[Y \mid \operatorname{do}(T = t)] = \sum_z \mathbb{E}[Y \mid T = t, Z = z] \, P(Z = z)
$$

*(In **randomized experiments**, $T \perp (Y(0), Y(1))$ unconditionally, so $\mathbb{E}[Y \mid T=1] - \mathbb{E}[Y \mid T=0] = \text{ATE}$!)*

---

## 4. Step-by-Step "Trivial" Details Explained

- **Why are there $(I - 1)(J - 1)$ degrees of freedom in an $I \times J$ $\chi^2$ test?**
  Given fixed row totals $R_i$ and column totals $C_j$, once you fill in $(I - 1)(J - 1)$ inner cells, the last row and last column are **forced** by subtraction ($R_i - \sum_{j<J} O_{ij}$)!
- **Why does conditioning on a Collider ($A \to B \leftarrow C$) *open* a path?**
  *Everyday Example:* Suppose $A =$ "battery dead" and $C =$ "starter broken" are completely independent causes of $B =$ "car won't start". Before checking the car, knowing $A$ tells you nothing about $C$. Now you **observe $B$** (car won't start) and then learn the battery is *fine* ($\neg A$) — suddenly you know the starter *must* be broken ($C$)! Conditioning on the common effect $B$ created dependence between $A$ and $C$!
