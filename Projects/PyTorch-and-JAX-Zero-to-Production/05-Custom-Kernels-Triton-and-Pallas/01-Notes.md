# Module 05: Custom Kernels (Triton & Pallas), GPU Memory Hierarchy, and Roofline Analysis

> **Module:** PyTorch & JAX — Zero to Production Systems  
> **Companion Lab:** [lab05_roofline_tiling.py](lab05_roofline_tiling.py)

---

## 1. Intuition & Engineering Motivation

Why do engineers write **custom GPU/TPU kernels** in **Triton** (PyTorch) or **Pallas** (JAX) instead of relying solely on `torch.compile` / XLA?
1. **Complex Tiled Algorithms:** Compilers excel at fusing elementwise chains (`gelu + add + mul`), but algorithms like **FlashAttention-2/3**, **Ring Attention**, **PagedAttention**, and **quantized dequant-on-the-fly MatMuls** (`INT4 * BF16`) require explicit **SRAM tiling** and **online reductions** so intermediate $T \times T$ or unpacked weight matrices *never touch HBM*!
2. **Hardware Roofline Awareness:** Understanding **Arithmetic Intensity** tells you immediately whether a kernel is bottlenecked by Tensor Core FLOPs or HBM memory bandwidth—preventing wasted optimization effort.

---

## 2. GPU Memory Hierarchy & Roofline Model

```mermaid
flowchart TB
    HBM["GPU HBM3 (80 GB, 3.35 TB/s) — High Latency (~400 cycles), Bottleneck for Memory-Bound Ops"]
    L2["L2 Cache (50 MB on H100)"]
    SRAM["On-Chip Shared Memory / SRAM (256 KB per SM, ~20+ TB/s, ~20 cycles)"]
    REG["Registers (Fastest, per-thread)"]
    TC["Tensor Cores (989 TFLOP/s bf16)"]
    HBM <-->|"Coalesced 128-byte transactions"| L2
    L2 <-->|"Triton tl.load / Pallas BlockSpec"| SRAM
    SRAM <--> REG
    REG <--> TC
```

### 2.1 The Roofline Equation
Attainable performance $\text{Perf}$ (FLOP/s) is capped by the minimum of compute ceiling and bandwidth ceiling:

$$
\text{Perf} = \min\Big(\text{Peak Compute},\;\; \text{Arithmetic Intensity} \times \text{Peak Bandwidth}\Big)
$$

where $\text{Arithmetic Intensity (AI)} = \frac{\text{Total FLOPs}}{\text{Total HBM Bytes Transferred}}$.
- **H100 SXM Ridge Point:** $\frac{989 \text{ TFLOP/s}}{3.35 \text{ TB/s}} \approx \mathbf{295\text{ FLOPs/byte}}$.
- **Memory-Bound ($\text{AI} < 295$):** Vector add ($\text{AI} = 0.17$), RMSNorm ($\text{AI} \approx 1$), Softmax ($\text{AI} \approx 1.5$), LLM Decode GEMV ($B=1$, $\text{AI} \approx 1$). Speedup comes **only** from reducing HBM bytes (fusion, quantization, FlashAttention).
- **Compute-Bound ($\text{AI} > 295$):** Large `GEMM` ($M, N, K \ge 512$), Prefill Attention, Conv2d.

---

## 3. Fused Kernel Patterns: Triton (PyTorch) vs. Pallas (JAX)

### 3.1 Fused RMSNorm in Triton (1 HBM Read, 1 HBM Write)
Standard PyTorch RMSNorm launches 5+ kernels (`pow`, `mean`, `add`, `rsqrt`, `mul`, `mul`). A Triton kernel loads each row `x` once into SRAM, computes `rsqrt(mean(x^2) + eps) * w` in registers, and stores `y` once:
```python
import triton
import triton.language as tl

@triton.jit
def rmsnorm_fwd_kernel(X_ptr, W_ptr, Y_ptr, stride_row, N: tl.constexpr, eps: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    x = tl.load(X_ptr + row * stride_row + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=0) / N
    y = x * tl.rsqrt(var + eps) * w
    tl.store(Y_ptr + row * stride_row + cols, y, mask=mask)
```

### 3.2 JAX Pallas Kernel (`BlockSpec` for GPU & TPU)
Pallas uses **explicit `BlockSpec` index maps** to tell the compiler how to slice global HBM/TPU-HBM tensors into on-chip SRAM/VMEM tiles:
```python
from jax.experimental import pallas as pl
import jax.numpy as jnp

def rmsnorm_pallas_kernel(x_ref, w_ref, y_ref, eps=1e-6):
    x = x_ref[...].astype(jnp.float32)
    w = w_ref[...].astype(jnp.float32)
    y = x * jax.lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + eps) * w
    y_ref[...] = y.astype(y_ref.dtype)
```

### 3.3 Online Softmax & FlashAttention Tiling
Instead of writing the $T \times T$ score matrix $S = QK^T/\sqrt{d}$ to HBM, FlashAttention tiles $Q$ in outer/inner loops against blocks $(K_j, V_j)$ in SRAM, updating running max $m$, normalizer $d$, and output accumulator $O$:

$$
m_{\text{new}} = \max(m, \max(S_{ij})), \qquad \alpha = e^{m - m_{\text{new}}}, \qquad P_{ij} = e^{S_{ij} - m_{\text{new}}}
$$

$$
d_{\text{new}} = \alpha d + \text{rowsum}(P_{ij}), \qquad O_{\text{new}} = \alpha O + P_{ij} V_j
$$

At the end of the $K, V$ loop, divide $O$ by $d_{\text{new}}$ once! Result: **$O(T)$ HBM memory** instead of $O(T^2)$, and $2\text{--}4\times$ faster wall-clock!

---

## 4. Worked Numericals & Module 05 Quiz

### Numerical 1: FlashAttention HBM Memory Savings
For batch $B = 8$, heads $H = 32$, sequence length $T = 8192$, `bf16` (`2 bytes`):
- **Standard Attention $S, P$ matrices:** $2 \times B \times H \times T^2 \times 2 = 2 \times 8 \times 32 \times 8192^2 \times 2 \approx \mathbf{68.7\text{ GB}}$ (nearly fills an 80 GB H100 just for attention scores!).
- **FlashAttention:** Stores only $O$ and log-sum-exp vector $L$ ($B \times H \times T$ floats) $\approx \mathbf{0.54\text{ GB}}$ ($128\times$ less HBM!).

### Question 1
If a `bf16` matrix multiplication has dimensions $M = 1, N = 4096, K = 4096$ (single-token LLM decoding), what is its approximate Arithmetic Intensity (FLOPs/byte) on H100, and is it compute-bound or memory-bound?
- (A) $\text{AI} \approx 1365$, compute-bound
- (B) **$\text{AI} \approx 1$ FLOP/byte, severely memory-bandwidth bound** (since $2NK$ FLOPs require loading $2NK$ bytes of `bf16` weights!)
- (C) $\text{AI} \approx 295$, at the ridge point
- (D) $\text{AI} = 0$

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
For $M=1$, $W \in \mathbb{R}^{4096 \times 4096}$ has $16.78\text{M}$ weights ($33.55\text{ MB}$ in `bf16`), and $y = xW$ performs $2 \times 4096^2 = 33.55\text{ MFLOPs}$. Ratio $= \frac{33.55\text{ MFLOPs}}{33.55\text{ MB}} = 1.0\text{ FLOP/byte} \ll 295$!

</details>

---

### Question 2
In Triton, why is every `tl.load` and `tl.store` paired with a `mask = offsets < N` argument?
- (A) Because Triton requires `BLOCK_SIZE` to be a power of 2, so when `N` is not a multiple of `BLOCK_SIZE`, the mask prevents out-of-bounds GPU memory reads/writes on the final tile.
- (B) To enable automatic mixed precision.
- (C) To trigger graph breaks in TorchDynamo.
- (D) To transpose the tensor in SRAM.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(A)**

**Step-by-Step Explanation:**
Triton vectorizes over power-of-2 block sizes (`tl.arange(0, BLOCK_SIZE)`). Masking guards the tail elements cleanly without branching per thread.

</details>
