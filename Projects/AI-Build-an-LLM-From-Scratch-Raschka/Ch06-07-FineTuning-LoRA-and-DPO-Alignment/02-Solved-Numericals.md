# Chapters 6–7: Solved Numericals

## Numerical 1: Prompt-Masked SFT Cross-Entropy Loss
Suppose a sequence has 4 target positions with predicted probabilities for the true next tokens:
`probs = [0.20, 0.10, 0.50, 0.80]`, where positions `0, 1` are **prompt** (`mask = -100`) and positions `2, 3` are **response**:
- Unmasked SFT loss (only positions 2 and 3):
  $$\mathcal{L}_{\text{SFT}} = -\frac{\ln(0.50) + \ln(0.80)}{2} = -\frac{-0.69315 - 0.22314}{2} = 0.45815.$$

## Numerical 2: LoRA Weight Merging
Let $\mathbf{W}_0 = \begin{bmatrix} 1.0 & 0.0 \\ 0.0 & 1.0 \end{bmatrix}$, $r = 1$, $\alpha = 2$ (scale $\frac{\alpha}{r} = 2$), $\mathbf{B} = \begin{bmatrix} 0.5 \\ -0.5 \end{bmatrix}$, $\mathbf{A} = \begin{bmatrix} 0.2 & 0.4 \end{bmatrix}$:
- $\Delta \mathbf{W} = 2 \begin{bmatrix} 0.5 \\ -0.5 \end{bmatrix} \begin{bmatrix} 0.2 & 0.4 \end{bmatrix} = \begin{bmatrix} 0.2 & 0.4 \\ -0.2 & -0.4 \end{bmatrix}$.
- $\mathbf{W}_{\text{merged}} = \mathbf{W}_0 + \Delta \mathbf{W} = \begin{bmatrix} 1.2 & 0.4 \\ -0.2 & 0.6 \end{bmatrix}$.
- For $\mathbf{x} = [1.0, 2.0]^\top$: $\mathbf{W}_0 \mathbf{x} + 2\mathbf{B}(\mathbf{A}\mathbf{x}) = [1, 2]^\top + [1.0, -1.0]^\top = [2.0, 1.0]^\top = \mathbf{W}_{\text{merged}}\mathbf{x}$.
