# Chapter 5: Solved Numericals

## Numerical 1: Initial Loss & Perplexity
For GPT-2 vocabulary $|V| = 50{,}257$:
- Random-init expected loss: $\ln(50{,}257) = 10.8249$, $\text{PPL} = e^{10.8249} = 50{,}257$.
- After pretraining, if validation cross-entropy reaches $\mathcal{L} = 2.90$, then $\text{PPL} = e^{2.90} = 18.174$.

## Numerical 2: Temperature Scaling + Top-$k$ + Top-$p$ Filtering
Suppose 4-token logits are $\mathbf{z} = [4.0, 2.0, 1.0, 0.0]$:
- **At $\tau = 1.0$:** $\mathbf{p} = \text{softmax}([4, 2, 1, 0]) = [0.83095, 0.11246, 0.04137, 0.01522]$.
- **At $\tau = 0.5$:** $\mathbf{z}/0.5 = [8, 4, 2, 0] \implies \mathbf{p} = [0.97940, 0.01794, 0.00243, 0.00033]$ (much sharper!).
- **Top-$p = 0.90$ at $\tau = 1.0$:** Sorted probs: $0.83095$ (cum $0.831 < 0.90$), add $0.11246$ (cum $0.943 \ge 0.90$) $\implies$ keep top $2$ tokens and renormalize: $[0.88079, 0.11921, 0, 0]$.
