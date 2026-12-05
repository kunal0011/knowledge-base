# Chapters 9–10: Solved Numericals

## Numerical 1: Valid vs. Same 1D Cross-Correlation
Input $\mathbf{x} = [1, 2, 3, 4, 5]$, kernel $\mathbf{k} = [1, 0, -1]$:
- **Valid** ($P=0$, length $5 - 3 + 1 = 3$):
  $[1(1)+2(0)+3(-1),\; 2(1)+3(0)+4(-1),\; 3(1)+4(0)+5(-1)] = [-2, -2, -2]$.
- **Same** ($P=1$, padded $\tilde{\mathbf{x}} = [0, 1, 2, 3, 4, 5, 0]$, length $5$):
  $[-2, -2, -2, -2, 4]$.

## Numerical 2: Exponential Decay vs. Explosion in Vanilla RNN
Suppose scalar recurrent weight $w = 0.8$ (vanishing) vs. $w = 1.25$ (exploding) over $T = 20$ steps (ignoring nonlinearity):
- $w = 0.8$: $w^{20} = 0.8^{20} = 0.01153$ (signal shrinks by $\approx 87\times$).
- $w = 1.25$: $w^{20} = 1.25^{20} = 86.736$ (signal explodes by $\approx 87\times$).

## Numerical 3: One Step of a Scalar LSTM Cell
Let $c^{(0)} = 2.0$, candidate $\tilde{c}^{(1)} = 0.5$, forget gate $f^{(1)} = 0.9$, input gate $g^{(1)} = 0.2$, output gate $q^{(1)} = 0.8$:
1. New cell state: $c^{(1)} = 0.9(2.0) + 0.2(0.5) = 1.8 + 0.1 = 1.9$.
2. Hidden state: $h^{(1)} = 0.8 \cdot \tanh(1.9) = 0.8 \cdot 0.95624 = 0.76499$.
3. Gradient of cell state across this step: $\frac{\partial c^{(1)}}{\partial c^{(0)}} = f^{(1)} = 0.9$.
