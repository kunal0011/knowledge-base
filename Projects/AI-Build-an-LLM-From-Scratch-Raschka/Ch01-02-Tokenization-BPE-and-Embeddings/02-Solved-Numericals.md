# Chapters 1–2: Solved Numericals

## Numerical 1: Tracing BPE Merges by Hand
Suppose our corpus has words (with counts): `"low"` ($\times 5$), `"lower"` ($\times 2$), `"newest"` ($\times 6$), `"widest"` ($\times 3$).
Start with character tokens:
- `l o w` ($\times 5$), `l o w e r` ($\times 2$), `n e w e s t` ($\times 6$), `w i d e s t` ($\times 3$).
1. **Step 1:** `(e, s)` appears $9$ times, `(s, t)` appears $9$ times $\implies$ merge `(e, s) -> es`.
2. **Step 2:** `(es, t)` appears $9$ times $\implies$ merge `(es, t) -> est`.

## Numerical 2: RoPE Relative Offset & NTK Base Scaling
Let $d_h = 4$, original $\text{base} = 10{,}000$, $s = 4$ (extending $4\text{k} \to 16\text{k}$):
- Original frequencies: $\theta_0 = 10000^0 = 1.0$, $\theta_1 = 10000^{-2/4} = 0.01$.
- NTK-scaled base: $\text{base}' = 10000 \cdot 4^{4/(4-2)} = 10000 \cdot 4^2 = 160{,}000$.
- New frequencies: $\theta'_0 = 1.0$ (local syntax preserved!), $\theta'_1 = 160000^{-0.5} = 0.0025 = \theta_1 / 4$ (long-range period stretched $4\times$!).

## Numerical 3: ALiBi Head Slopes & Linear Bias
For $H = 8$ heads, slopes are $m_h = 2^{-8h/8} = 2^{-h}$ for $h = 1, \dots, 8$:
- Head 1 slope $= 2^{-1} = 0.5$; Head 8 slope $= 2^{-8} = 1/256 \approx 0.003906$.
- If raw dot-product logit between token $m=10$ and $n=6$ (distance $4$) is $3.0$:
  - Head 1 biased logit $= 3.0 - 0.5(4) = 1.0$.
  - Head 8 biased logit $= 3.0 - 0.003906(4) = 2.98438$.
