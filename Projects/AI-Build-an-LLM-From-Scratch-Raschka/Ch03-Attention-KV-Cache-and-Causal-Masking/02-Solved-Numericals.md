# Chapter 3: Solved Numericals

## Numerical 1: KV-Cache Comparison — MHA vs. GQA vs. MQA vs. MLA
Model config: $L = 32$ layers, $H_q = 32$ heads, $d_h = 128$ ($H_q d_h = 4096$), $T = 4096$, $B = 1$, `bf16` ($2$ bytes):
- **MHA ($H_{kv}=32$):** $2 \times 32 \times (32 \times 128) \times 4096 \times 2 = 2{,}048\text{ MiB}$ ($2.0\text{ GiB}$).
- **GQA ($H_{kv}=8$):** $4\times$ smaller $= 512\text{ MiB}$.
- **MQA ($H_{kv}=1$):** $32\times$ smaller $= 64\text{ MiB}$.
- **MLA ($d_c = 512$, decoupled RoPE $d_r = 64$):** Cache $d_c + d_r = 576$ floats/token/layer (instead of $2 \times 4096 = 8192$):
  $\frac{576}{8192} = 7.03\%$ of MHA $\implies 144\text{ MiB}$ ($14.2\times$ smaller than MHA, even smaller than GQA-8!).

## Numerical 2: MLA Matrix Absorption Equivalence Check
Let $\mathbf{q} \in \mathbb{R}^{1 \times d_h}$, $\mathbf{c} \in \mathbb{R}^{1 \times d_c}$, and up-projection $\mathbf{W}^{UK} \in \mathbb{R}^{d_c \times d_h}$.
- Unabsorbed (standard): $\mathbf{k} = \mathbf{c} \mathbf{W}^{UK}$, score $= \mathbf{q} \mathbf{k}^\top = \mathbf{q} (\mathbf{W}^{UK})^\top \mathbf{c}^\top$.
- Absorbed (inference): precompute $\tilde{\mathbf{q}} = \mathbf{q} (\mathbf{W}^{UK})^\top \in \mathbb{R}^{1 \times d_c}$, then score $= \tilde{\mathbf{q}} \mathbf{c}^\top$ — identical scalar, never materializing $\mathbf{k}$!

## Numerical 3: Linear Attention Re-Association ($O(T^2 d)$ vs $O(T d^2)$)
For $T = 8192$ and $d = 64$:
- Quadratic $\big(\phi(\mathbf{Q})\phi(\mathbf{K})^\top\big)\mathbf{V}$: $2 T^2 d \approx 8.59 \times 10^9$ FLOPs.
- Linear $\phi(\mathbf{Q})\big(\phi(\mathbf{K})^\top \mathbf{V}\big)$: $2 T d^2 \approx 6.71 \times 10^7$ FLOPs ($128\times$ fewer FLOPs!).
