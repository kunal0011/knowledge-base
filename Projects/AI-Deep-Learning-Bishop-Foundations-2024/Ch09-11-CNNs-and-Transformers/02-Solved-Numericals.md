# Chapters 9–11: Solved Numericals

## Numerical 1: Conv2D Output Dimensions & Parameter Count
Input tensor: $32 \times 32 \times 3$ (RGB). Conv layer: $16$ filters of size $5 \times 5$, stride $S = 1$, padding $P = 2$:
- Output height/width: $H_{\text{out}} = \lfloor (32 + 2(2) - 5)/1 \rfloor + 1 = 32$ ("same" padding).
- Output shape: $32 \times 32 \times 16$.
- Parameters: $(5 \times 5 \times 3 + 1) \times 16 = 76 \times 16 = 1216$ (weights + biases).

## Numerical 2: Scaled Dot-Product Attention by Hand
Let $N = 2$ tokens, $d_k = 4$, $\sqrt{d_k} = 2$:
$$\mathbf{Q} = \begin{bmatrix} 2 & 0 & 0 & 0 \\ 0 & 2 & 0 & 0 \end{bmatrix}, \quad \mathbf{K} = \begin{bmatrix} 1 & 0 & 0 & 0 \\ 0 & 1 & 0 & 0 \end{bmatrix}, \quad \mathbf{V} = \begin{bmatrix} 10 & 0 \\ 0 & 20 \end{bmatrix}.$$
1. $\mathbf{Q}\mathbf{K}^\top = \begin{bmatrix} 2 & 0 \\ 0 & 2 \end{bmatrix}$.
2. Scale by $1/\sqrt{d_k} = 1/2$: $\mathbf{S} = \begin{bmatrix} 1 & 0 \\ 0 & 1 \end{bmatrix}$.
3. Row-wise softmax: $\frac{e^1}{e^1 + 1} = 0.73106$, $\frac{1}{e^1 + 1} = 0.26894$.
   $$\mathbf{A} = \begin{bmatrix} 0.73106 & 0.26894 \\ 0.26894 & 0.73106 \end{bmatrix}.$$
4. Output $\mathbf{A}\mathbf{V} = \begin{bmatrix} 7.3106 & 5.3788 \\ 2.6894 & 14.6212 \end{bmatrix}$.

## Numerical 3: Causal Masking on Token 1
With causal mask ($M_{0,1} = -\infty$), row $0$ of $\mathbf{S}$ becomes $[1, -\infty] \implies \text{softmax} = [1.0, 0.0]$, so token $0$ outputs $\mathbf{v}_0 = [10, 0]$ without seeing token $1$.
