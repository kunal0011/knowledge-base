# Chapter 9: Solved Numericals

## Numerical 1: Gemma 3 (5:1 SWA + Global) KV-Cache Memory Savings
Suppose $L = 30$ layers, $T = 65{,}536$ ($64\text{k}$) tokens, local window $W = 1024$, and each full-context layer needs $M_{\text{full}}$ bytes per token-layer:
- **All-Global Baseline:** $30 \times 65{,}536 = 1{,}966{,}080$ token-slots cached per request.
- **Gemma 3 (5 global + 25 local):**
  $5 \times 65{,}536 + 25 \times 1024 = 327{,}680 + 25{,}600 = 353{,}280$ token-slots.
- **Memory reduction:** $\frac{1{,}966{,}080}{353{,}280} = 5.565\times$ smaller KV-cache!

## Numerical 2: Combinatorial Expert Capacity — Coarse vs. Fine-Grained MoE
- **Coarse MoE (Mixtral: $E=8, k=2$):** $\binom{8}{2} = \frac{8 \times 7}{2} = 28$ combinations.
- **Fine-Grained MoE (DeepSeek-V3: $E=256, k=8$):** $\binom{256}{8} \approx 4.10 \times 10^{14}$ combinations!

## Numerical 3: QK-Norm Logit Variance Control
Suppose unnormalized $\mathbf{q}, \mathbf{k} \in \mathbb{R}^{64}$ drift to scale $3.0$ (variance $9$ per coordinate):
- Unnormalized dot-product std: $\sqrt{64 \times 9 \times 9} / \sqrt{64} = 9.0$ (huge logits, saturated softmax!).
- With **QK-Norm** ($\text{RMSNorm}(\mathbf{q}), \text{RMSNorm}(\mathbf{k})$ with $\gamma = 1$): each coordinate has unit mean-square, restoring dot-product std to $1.0$!
