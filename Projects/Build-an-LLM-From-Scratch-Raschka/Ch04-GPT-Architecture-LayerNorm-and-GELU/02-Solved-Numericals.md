# Chapter 4: Solved Numericals

## Numerical 1: Exact Parameter Count of GPT-2 Small (124M)
Config: $|V| = 50{,}257$, $C = 1024$, $L = 12$ layers, $d = 768$, $d_{\text{ff}} = 3072$:
- Token + Pos embeddings $= 38{,}597{,}376 + 786{,}432 = 39{,}383{,}808$.
- $12$ blocks $= 12 \times 7{,}087{,}872 = 85{,}054{,}464$, final LN $= 1{,}536$.
- Total weight-tied $= 124{,}439{,}808 \approx 124.4\text{M}$.

## Numerical 2: MoE Top-2 Routing & Auxiliary Load-Balancing Loss
Suppose $E = 4$ experts, $k = 2$, and a batch of $T = 2$ tokens has router probabilities:
- Token 1: $\mathbf{p}_1 = [0.60, 0.25, 0.10, 0.05] \implies$ Top-2: experts $\{0, 1\}$, renormalized gates $[0.60/0.85, 0.25/0.85] = [0.70588, 0.29412]$.
- Token 2: $\mathbf{p}_2 = [0.50, 0.30, 0.15, 0.05] \implies$ Top-2: experts $\{0, 1\}$, renormalized gates $[0.625, 0.375]$.
Check auxiliary loss ($\alpha = 0.01$, Top-1 fraction $f_i$ from primary expert $\{0, 0\}$: $\mathbf{f} = [1.0, 0.0, 0.0, 0.0]$):
- Mean probs $\mathbf{P} = [0.55, 0.275, 0.125, 0.05]$.
- $\mathcal{L}_{\text{aux}} = 0.01 \times 4 \times (1.0(0.55) + 0) = 0.0220$ (vs. uniform minimum $0.01$!).

## Numerical 3: Mixtral-Style MoE Active vs. Total Parameters
Suppose $L = 32$, $d = 4096$, $E = 8$ SwiGLU experts ($d_{\text{ff}} = 14336$), $k = 2$ active, plus shared GQA attention ($4 d^2 \cdot \text{ratio} \approx 41.9\text{M}$/layer):
- Per expert FFN: $3 \times 4096 \times 14336 = 176{,}160{,}768$ ($\sim 176.2\text{M}$).
- Total FFN across $8$ experts & $32$ layers: $32 \times 8 \times 176.16\text{M} = 45.10\text{B}$.
- Active FFN ($k=2$): $32 \times 2 \times 176.16\text{M} = 11.27\text{B}$ ($4\times$ less compute than total FFN!).
