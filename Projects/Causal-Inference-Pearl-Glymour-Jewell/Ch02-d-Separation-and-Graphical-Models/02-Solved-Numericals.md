# Chapter 2: Solved Numericals

## Numerical 1: Checking d-Separation on a 5-Node DAG
Consider DAG: $Z_1 \to X$, $Z_1 \to Z_2$, $Z_3 \to Z_2$, $Z_3 \to Y$, $Z_2 \to X$, $Z_2 \to Y$, and $X \to Y$.
Check whether $\mathbf{Z} = \{Z_1, Z_2\}$ blocks all non-causal (backdoor) paths from $X$ to $Y$:
1. $X \leftarrow Z_2 \to Y$: Fork at $Z_2 \in \mathbf{Z} \implies$ **blocked**.
2. $X \leftarrow Z_1 \to Z_2 \to Y$: $Z_1, Z_2 \in \mathbf{Z} \implies$ **blocked**.
3. $X \leftarrow Z_2 \leftarrow Z_3 \to Y$: Fork at $Z_2 \in \mathbf{Z} \implies$ **blocked**.
4. $X \leftarrow Z_1 \to Z_2 \leftarrow Z_3 \to Y$: Collider at $Z_2 \in \mathbf{Z}$ **opens** $Z_1 - Z_2 - Z_3$, **Wait:** $Z_1 \in \mathbf{Z}$ blocks the chain $X \leftarrow Z_1 \to Z_2$! So the whole path is **still blocked**!
Thus $\{Z_1, Z_2\}$ blocks all backdoor paths! (Whereas conditioning on $\{Z_2\}$ *alone* would open path 4!)

## Numerical 2: Quantifying Berkson's Paradox
Let $T \sim \text{Bernoulli}(0.5)$ and $A \sim \text{Bernoulli}(0.5)$ independently. Define collider $S = \mathbb{I}(T + A \ge 1)$ (selected if at least one is $1$).
- Marginally: $P(T=1) = 0.5$ and $P(T=1 \mid A=1) = 0.5$ (independent!).
- Conditioned on $S = 1$ (3 equally likely outcomes: $(1,0), (0,1), (1,1)$):
  - $P(T=1 \mid S=1) = 2/3 = 0.6667$.
  - $P(T=1 \mid S=1, A=1) = 1/2 = 0.5000$ (lower!).
  - $P(T=1 \mid S=1, A=0) = 1/1 = 1.0000$.
  Conditioning on $S=1$ induces negative dependence: $\text{Cov}(T, A \mid S=1) = \frac{1}{3} - \frac{2}{3}\cdot\frac{2}{3} = -\frac{1}{9} < 0$.
