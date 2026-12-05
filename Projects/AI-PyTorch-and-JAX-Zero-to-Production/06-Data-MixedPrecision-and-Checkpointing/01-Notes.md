# Module 06: Data Pipelines, Mixed Precision (`bf16`/`fp8`), and Activation Checkpointing

> **Module:** PyTorch & JAX — Zero to Production Systems  
> **Companion Lab:** [lab06_mixed_precision_checkpoint.py](lab06_mixed_precision_checkpoint.py)

---

## 1. Intuition & Engineering Motivation

Training at production scale fails in two silent ways:
1. **I/O & CPU Preprocessing Bottleneck:** Your 8$\times$ H100 node costs \$30/hour, yet `nvidia-smi` shows 15% GPU utilization because `DataLoader` is doing single-threaded JPEG decoding or random small-file disk seeks.
2. **Activation VRAM Explosion:** Even if weights fit in 80 GB, saving every intermediate activation (`Q, K, V, Softmax, FFN_hidden, LayerNorm`) for $B=16, T=4096, L=80$ requires **hundreds of GBs** of VRAM!

This module covers **high-throughput data loading**, **Mixed Precision (`bf16` / `fp8`)**, and **Activation Checkpointing (`remat`)**.

---

## 2. Production Data Pipelines (PyTorch vs. JAX)

```mermaid
flowchart LR
    Disk["Sequential Shards (.tar WebDataset / ArrayRecord)"] -->|"Async Prefetch"| Workers["Multi-Process Workers (num_workers=8, persistent_workers=True)"]
    Workers -->|"Pinned Host RAM (pin_memory=True)"| DMA["Async CUDA Stream (non_blocking=True)"]
    DMA --> GPU["GPU Compute (Overlapped with Next Batch!)"]
```

### 2.1 PyTorch `DataLoader` Checklist
- **`num_workers > 0` + `persistent_workers=True`:** Keeps worker processes alive across epochs (avoids slow fork/spawn overhead).
- **`pin_memory=True` + `tensor.to(device, non_blocking=True)`:** Allocates CPU batches in page-locked memory so the GPU's DMA engine transfers data asynchronously *while* the GPU computes the previous step.
- **Avoid Random File Reads at Scale:** Reading 10M individual `.jpg` or `.txt` files kills POSIX metadata IOPS; pack into sequential `.tar` shards (**WebDataset** / **Mosaic StreamingDataset**).

### 2.2 JAX `Grain` Deterministic Pipelines
In multi-host TPU/GPU training, if a job preempts at step `42,500`, you must resume from the **exact** data sample without repeating or skipping batches. **Google Grain** provides deterministic, stateless, index-based shuffling and lightweight JSON/checkpoint state resumption (`grain.DataLoader`).

---

## 3. Mixed Precision (`fp16` vs. `bf16` vs. `fp8`)

| Format | Bit Layout (`S/E/M`) | Max Representable | Min Normal | Precision (`ulp` at 1.0) | Production Use |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`fp32`** | `1 / 8 / 23` | $3.4 \times 10^{38}$ | $1.2 \times 10^{-38}$ | $1.2 \times 10^{-7}$ | Master weights, Adam states, reductions |
| **`fp16`** | `1 / 5 / 10` | **$65{,}504$** | $6.1 \times 10^{-5}$ | $9.8 \times 10^{-4}$ | Legacy GPUs (V100/T4); needs `GradScaler` |
| **`bf16`** | `1 / 8 / 7` | **$3.4 \times 10^{38}$** | $1.2 \times 10^{-38}$ | $7.8 \times 10^{-3}$ | **Default on A100/H100/TPU** (no `GradScaler`!) |
| **`fp8` (E4M3 / E5M2)** | `1/4/3` & `1/5/2` | $448$ / $57{,}344$ | — | Coarse | H100/B200 **2$\times$ Tensor Core FLOPs** (`TransformerEngine`) |

### 3.1 Why Master Weights Must Stay in `fp32`
Suppose weight $w = 1.0$ in `bf16` (spacing between representable numbers near $1.0$ is $2^{-7} \approx 0.0078$). If an optimizer update is $\Delta w = -0.0001$, adding $-0.0001$ to `1.0` in `bf16` rounds right back to `1.0` (**swamping / zero progress**)! Keeping **master weights** in `fp32` accumulates tiny updates accurately, then casts to `bf16` for forward/backward `GEMM`s.

---

## 4. Activation Checkpointing (`checkpoint` / `jax.remat`)

```mermaid
flowchart LR
    L1["Block 1 (Saved Input)"] -->|"Forward"| L2["Inner Ops (Discarded!)"] --> L3["Block 2 (Saved Input)"]
    L3 -->|"Backward reaches Block 1"| Re["Recompute Inner Ops from Saved Input -> Compute Grads"]
```

- **PyTorch:** `torch.utils.checkpoint.checkpoint(layer, x, use_reentrant=False)` (always pass `use_reentrant=False`—required for DDP/FSDP, `torch.compile`, and `autograd.grad`!).
- **JAX:** `jax.checkpoint(layer)` (also supports `policy=jax.checkpoint_policies.dots_with_no_batch_dims_saveable` to save *only* expensive MatMuls while recomputing cheap activations!).

---

## 5. Worked Numericals & Module 06 Quiz

### Numerical 1: Activation Memory Reduction with Checkpointing
A 64-layer Transformer has $2\text{ GB}$ of intermediate activations per layer ($\mathbf{128\text{ GB}}$ total—OOM on 80 GB GPU!).
With **per-layer Activation Checkpointing**, we store only 1 input tensor per layer ($\approx 0.1\text{ GB} \times 64 = 6.4\text{ GB}$) plus 1 active layer's $2\text{ GB}$ during backward $\implies \mathbf{8.4\text{ GB}}$ total ($15\times$ VRAM reduction for 1 extra forward pass!).

### Question 1
Why does **`bf16`** eliminate the need for `GradScaler` loss scaling compared to **`fp16`**?
- (A) Because `bf16` has **8 exponent bits** (identical dynamic range to `fp32`, up to $3.4 \times 10^{38}$), preventing gradient underflow/overflow, whereas `fp16` only has 5 exponent bits (max $65{,}504$).
- (B) Because `bf16` has higher mantissa precision than `fp32`.
- (C) Because `bf16` runs on CPU.
- (D) Because `bf16` stores 32 bits per number.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(A)**

**Step-by-Step Explanation:**
`fp16`'s 5-bit exponent underflows small gradients ($< 6 \times 10^{-5}$) to zero unless scaled up by `GradScaler`. `bf16` trades 3 mantissa bits for the full 8-bit `fp32` exponent, making it a drop-in range replacement.

</details>

---

### Question 2
In PyTorch, why is `use_reentrant=False` strongly recommended for `torch.utils.checkpoint.checkpoint`?
- (A) It disables backward passes.
- (B) It integrates cleanly with `torch.compile`, FSDP, `autograd.grad`, and RNG state preservation without silent hook/autograd bugs from the legacy reentrant implementation.
- (C) It skips recomputation completely.
- (D) It only checkpoints biases.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
The legacy `use_reentrant=True` mode required dummy `requires_grad=True` inputs and broke with `torch.autograd.grad` and FSDP; `use_reentrant=False` uses saved-tensors hooks cleanly.

</details>
