# Chapter 1: Probability, Graphs, SCMs & Simpson's Paradox (Deep Dive)

## 1. Beginner Intuition: Pearl's Ladder of Causation
Why can't pure statistics answer causal questions? Because **two completely different causal mechanisms can produce the exact same joint probability distribution $P(X, Y, Z)$**. Pearl formalizes this as three strictly ordered levels (**The Ladder of Causation**):
1. **Rung 1 — Association (Seeing):** $P(Y \mid X = x)$. *"If I observe a customer bought toothpaste, what is the probability they also buy floss?"* Purely observational; answered by joint distributions and ML predictors.
2. **Rung 2 — Intervention (Doing):** $P(Y \mid do(X = x))$. *"If I double the price of toothpaste, what happens to sales?"* Requires changing the data-generating mechanism; cannot be answered from Rung 1 without causal assumptions (a DAG).
3. **Rung 3 — Counterfactuals (Imagining):** $P(Y_{X=x'} = y' \mid X = x, Y = y)$. *"I took aspirin ($X=1$) and my headache went away ($Y=1$). Would my headache have gone away ($Y_{X=0}=1$) had I not taken aspirin?"* Compares what actually happened to a parallel world; requires **Structural Causal Models (SCMs)**, not just a DAG.

---

## 2. Core Mathematics

### 2.1 Formal Definition of a Structural Causal Model (SCM)
An SCM is a 4-tuple $M = (\mathbf{U}, \mathbf{V}, \mathbf{F}, P(\mathbf{U}))$:
- $\mathbf{U} = \{U_1, \dots, U_k\}$: **exogenous** (background) variables determined outside the model, with probability distribution $P(\mathbf{U})$.
- $\mathbf{V} = \{V_1, \dots, V_n\}$: **endogenous** variables determined inside the model.
- $\mathbf{F} = \{f_1, \dots, f_n\}$: deterministic **structural equations**:
  $$V_i := f_i(\text{Pa}_i, U_i), \qquad i = 1, \dots, n,$$
  where $\text{Pa}_i \subseteq \mathbf{V} \setminus \{V_i\}$ are the **causal parents** of $V_i$.
- **Markovian SCM:** When all $U_i$ are mutually independent ($P(\mathbf{U}) = \prod_i P(U_i)$) and the graph $G$ induced by $\text{Pa}_i \to V_i$ is acyclic (a **DAG**), the joint distribution satisfies the **Causal Markov Factorization**:
  $$P(v_1, \dots, v_n) = \prod_{i=1}^n P(v_i \mid \text{pa}_i).$$

### 2.2 Algebraic Condition for Simpson's Paradox
Let $X \in \{0, 1\}$ (treatment), $Y \in \{0, 1\}$ (recovery), and $Z \in \{0, 1\}$ (confounder). Define subgroup rates $p_{xz} = P(Y=1 \mid X=x, Z=z)$ and weights $w_1 = P(Z=1 \mid X=1)$, $w_0 = P(Z=1 \mid X=0)$.
Even if treatment helps in **both** subgroups ($p_{11} > p_{01}$ and $p_{10} > p_{00}$), the aggregate rate can reverse ($P(Y=1 \mid X=1) < P(Y=1 \mid X=0)$):
$$w_1 p_{11} + (1 - w_1) p_{10} < w_0 p_{01} + (1 - w_0) p_{00}.$$
Why? If $Z=1$ represents *harder/sicker* cases ($p_{x1} < p_{x0}$) AND sicker patients take the drug far more often ($w_1 \gg w_0$), the heavy weight $w_1$ on the low rate $p_{11}$ pulls down the overall drug average!

### 2.3 The Three Elemental Junctions & Information Flow
Every path in a DAG is built from three 3-node motifs:
1. **Chain ($X \to Z \to Y$):** $X$ and $Y$ are marginally dependent, but $X \perp\!\!\!\perp Y \mid Z$ (conditioning on $Z$ **blocks** the flow).
2. **Fork ($X \leftarrow Z \to Y$):** $X$ and $Y$ are marginally dependent (due to common cause $Z$), and $X \perp\!\!\!\perp Y \mid Z$ (conditioning on $Z$ **blocks** the confounding flow).
3. **Collider ($X \to Z \leftarrow Y$):** $X$ and $Y$ are **marginally independent** ($X \perp\!\!\!\perp Y$), **but** conditioning on $Z$ (or a descendant of $Z$) makes them **dependent** ($X \not\!\perp\!\!\!\perp Y \mid Z$)!

---

## 3. Step-by-Step "Trivial" Details Explained
1. **Why does $P(v_1, \dots, v_n) = \prod_i P(v_i \mid \text{pa}_i)$ hold in a Markovian SCM?**
   By the probability chain rule, for any topological ordering $V_1, \dots, V_n$ of the DAG, $P(v_1, \dots, v_n) = \prod_{i=1}^n P(v_i \mid v_1, \dots, v_{i-1})$. Because $V_i := f_i(\text{Pa}_i, U_i)$ and $U_i$ is independent of all predecessors' $U_j$ (and hence of all non-descendants given $\text{Pa}_i$), $V_i$ depends on $\{V_1, \dots, V_{i-1}\}$ **only** through $\text{Pa}_i$!
2. **Why is $Y := 2X$ asymmetric while $Y = 2X$ is symmetric?**
   In algebra, $Y = 2X$ is a passive constraint satisfied by $(X=3, Y=6)$. In an SCM, $Y := 2X$ means Nature computes $Y$ *from* $X$. Under $do(X = 3)$, $Y$ becomes $6$. Under $do(Y = 6)$, we **delete** the equation for $Y$ and replace it with $Y := 6$ — leaving $X$ completely untouched!
3. **Why can't we use a statistical test to decide whether $Z$ is a confounder or a mediator?**
   Look at $X \to Z \to Y$ (mediator) vs. $X \leftarrow Z \to Y$ (fork) vs. $Z \to X \to Y$ (wait: if $Z \to X \to Y$ has no $Z \to Y$, $X \perp\!\!\!\perp Y \mid Z$? No, $Z$ and $Y$ are independent given $X$). More importantly, $X \to Z \to Y$ and $X \leftarrow Z \leftarrow Y$ and $X \leftarrow Z \to Y$ **all** satisfy the exact same single conditional independence $X \perp\!\!\!\perp Y \mid Z$! They are **Markov equivalent** — identical in all Rung-1 statistics, yet opposite in causal direction!
