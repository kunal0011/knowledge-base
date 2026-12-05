# Chapter 5: Solved Numericals

## Numerical 1: Edmonds-Karp Max-Flow with Backward Residual Edge
Network: $s \to a$ (cap $1$), $s \to b$ (cap $1$), $a \to b$ (cap $1$), $a \to t$ (cap $1$), $b \to t$ (cap $1$).
1. Augment $1$ along $s \to a \to b \to t$: flow $= 1$. Residual graph now has backward edge $b \to a$ (cap $1$).
2. Augment $1$ along $s \to b \to a \to t$ (using backward edge $b \to a$!): flow $= 1 + 1 = 2$.
3. No more $s \to t$ paths in residual graph. Min-cut $(\{s\}, \{a, b, t\})$ has capacity $1 + 1 = 2 = \text{Max-Flow}$.

## Numerical 2: 2-Approximation for Vertex Cover
Graph edges: $(1,2), (2,3), (3,4), (4,1)$ (a 4-cycle):
- Pick edge $(1,2)$ $\implies$ add $\{1, 2\}$, remove incident edges $(1,2), (2,3), (4,1)$.
- Remaining edge $(3,4)$ $\implies$ add $\{3, 4\}$.
- Output cover $\{1, 2, 3, 4\}$ (size $4$); optimal cover is $\{1, 3\}$ (size $2$). Ratio $= 4 / 2 = 2.0 \le 2$.
