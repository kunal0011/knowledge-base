# Chapters 16–18: Solved Numericals

## Numerical 1: Exact Partition Function & Probabilities on a 2-Spin Energy Model
Consider two binary spins $x_1, x_2 \in \{-1, +1\}$ with energy $E(x_1, x_2) = -J x_1 x_2$ and $J = 1.0$:
- States $(+1,+1)$ and $(-1,-1)$ have $E = -1 \implies e^{-E} = e^1 = 2.71828$.
- States $(+1,-1)$ and $(-1,+1)$ have $E = +1 \implies e^{-E} = e^{-1} = 0.36788$.
- Partition function: $Z = 2(2.71828) + 2(0.36788) = 6.17232$.
- Probability of aligned state $(+1, +1)$: $p(+1,+1) = \frac{2.71828}{6.17232} = 0.44040$.
- Positive vs. negative phase gradient for $\ln p(+1,+1)$ w.r.t. $J$:
  $-\frac{\partial E(+1,+1)}{\partial J} = +1$; $\mathbb{E}_p[-\frac{\partial E}{\partial J}] = \mathbb{E}_p[x_1 x_2] = 2(0.44040)(1) + 2(0.05960)(-1) = 0.76159$.
  So $\frac{\partial \ln p(+1,+1)}{\partial J} = 1 - 0.76159 = 0.23841$.

## Numerical 2: RBM Conditional Probability & Block Gibbs Step
Let $\mathbf{v} = [1, 0]^\top$, $\mathbf{c} = [0.0, -0.5]^\top$, $\mathbf{W} = \begin{bmatrix} 1.0 & -1.0 \\ 0.5 & 2.0 \end{bmatrix}$:
- Hidden logits: $\mathbf{c} + \mathbf{W}^\top \mathbf{v} = [0.0 + 1.0,\; -0.5 - 1.0]^\top = [1.0, -1.5]^\top$.
- $P(h_1 = 1 \mid \mathbf{v}) = \sigma(1.0) = 0.73106$.
- $P(h_2 = 1 \mid \mathbf{v}) = \sigma(-1.5) = 0.18243$.
