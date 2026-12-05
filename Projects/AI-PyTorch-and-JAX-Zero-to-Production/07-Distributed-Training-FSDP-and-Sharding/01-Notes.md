# Module 07: Distributed Training at Scale (DDP, FSDP/ZeRO, 3D Parallelism, and `jax.sharding` / GSPMD)

> **Module:** PyTorch & JAX — Zero to Production Systems  
> **Companion Lab:** [lab07_distributed_sharding_math.py](lab07_distributed_sharding_math.py)

---

## 1. Intuition & Memory Math: Why Distributed Sharding Is Mandatory

Training a 70B LLM in Mixed-Precision AdamW requires **16 bytes per parameter** in standard Data Parallelism (DDP):
- `bf16` weights ($2\text{B}$) + `bf16` grads ($2\text{B}$) + `fp32` master weights ($4\text{B}$) + `fp32` Adam $m_t, v_t$ ($8\text{B}$) $= \mathbf{1,120\text{ GB}}$!
No single GPU (80 GB H100) can hold it. We must shard across **Data**, **Layers (Pipeline)**, and **Tensors (Intra-layer)**—and understand the exact collective communication costs.

---

## 2. Collective Primitives & Bandwidth Costs

| Collective | What It Does | Ring Algorithm Data Transferred ($M$ bytes, $N$ GPUs) | Used In |
| :--- | :--- | :--- | :--- |
| **`AllReduce`** | Sums tensors across $N$ GPUs; every GPU gets full sum | $2 \frac{N-1}{N} M$ | DDP, Tensor Parallelism |
| **`ReduceScatter`** | Sums tensors, then shards $1/N$ to each GPU | $\frac{N-1}{N} M$ | FSDP / ZeRO-2 & ZeRO-3 backward |
| **`AllGather`** | Gathers $1/N$ shards from each GPU into full tensor | $\frac{N-1}{N} M$ | FSDP / ZeRO-3 forward & backward |
| **`AllToAll`** | Personalized scatter/gather (each GPU sends distinct chunk to each) | $\frac{N-1}{N} M$ | **Mixture-of-Experts (MoE)** token dispatch! |

*(Notice: `AllReduce` = `ReduceScatter` + `AllGather`!)*

---

## 3. PyTorch Distributed Stack (`DDP` $\to$ `FSDP` $\to$ `3D Parallelism`)

```mermaid
flowchart TB
    subgraph FSDP["PyTorch FSDP / ZeRO-3 Layer Lifecycle"]
        S1["Idle: Only 1/N Param Shard in VRAM"] -->|"Forward: AllGather weights (overlapped with prev layer!)"| S2["Full Layer Weights -> Compute Forward"]
        S2 -->|"Immediately Free non-local weights"| S3["Backward: AllGather weights -> Compute Grads"]
        S3 -->|"ReduceScatter Grads -> 1/N Grad Shard"| S4["AdamW updates local 1/N Param + Opt Shard"]
    end
```

### 3.1 Comparing Parallelism Axes (3D Parallelism)
1. **Data Parallelism (`DDP` / `FSDP`):**
   - `DDP` buckets gradients and overlaps `AllReduce` with backward compute; scales to millions of tokens/sec when the model fits on 1 GPU.
   - `FSDP` (`FSDP2` / `fully_shard` per-parameter DTensor sharding) shards weights, grads, and optimizer states across $N_d$ GPUs ($\frac{16\Psi}{N_d}$ bytes/GPU!).
2. **Tensor Parallelism (Megatron-LM, Intra-Node NVLink):**
   - Splits individual `Linear` matrices across $K$ GPUs on fast NVLink (900 GB/s): **Column-Parallel** first MLP layer (`X @ [A1 | A2]`, 0 comm) $\to$ activation $\to$ **Row-Parallel** second MLP layer (`[Z1, Z2] @ [B1; B2]`, **1 `AllReduce`**). Only **2 `AllReduce`s per Transformer layer**!
3. **Pipeline Parallelism (Inter-Node):**
   - Places layers $1\dots L/P$ on node 1, etc. Uses **1F1B (One-Forward-One-Backward)** micro-batch scheduling to keep pipeline bubble fraction small: $\text{Bubble} = \frac{P - 1}{M + P - 1}$ ($M$ micro-batches).

---

## 4. JAX SPMD: `jax.sharding.Mesh` + `PartitionSpec` + GSPMD

Instead of wrapping models in `DDP`/`FSDP` classes, JAX uses **Single-Program Multiple-Data (SPMD)** over a logical $N$-D **Device Mesh**:
```python
import jax
from jax.sharding import Mesh, PartitionSpec as P, NamedSharding

devices = jax.devices()  # e.g., 32 TPUs/GPUs
mesh = Mesh(np.array(devices).reshape(8, 4), axis_names=("dp", "tp"))

# Batch sharded along 'dp'; MLP hidden dim sharded along 'tp' (Megatron!)
x_sharding = NamedSharding(mesh, P("dp", None))
w1_sharding = NamedSharding(mesh, P(None, "tp"))   # Column-parallel!
w2_sharding = NamedSharding(mesh, P("tp", None))   # Row-parallel!

# XLA GSPMD automatically inserts AllReduce / AllGather / ReduceScatter!
```
**Why JAX SPMD is Beloved for Frontier Pre-training:** Changing from pure FSDP (`P("dp", None)`) to 2D FSDP+TP (`P("dp", "tp")`) requires **changing only the `PartitionSpec` strings**—zero model code rewrite!

---

## 5. Worked Numericals & Module 07 Quiz

### Numerical 1: 3D Parallelism Topology & Memory
You train a **70B LLM** on **512 H100 GPUs** (64 nodes $\times$ 8 GPUs/node) using `TP=8` (intra-node NVLink), `PP=4`, and `FSDP=16` ($8 \times 4 \times 16 = 512$).
- Each `TP` group holds $1/8$ of each layer; each `PP` stage holds $1/4$ of the layers; `FSDP=16` shards optimizer+params across 16 replicas!
- Static state per GPU: $\frac{70 \times 10^9 \times 16}{512} = \mathbf{2.19\text{ GB/GPU}}$, leaving $> 75\text{ GB}$ per GPU for long-context activations!

### Question 1
In **Megatron-style Tensor Parallelism**, why is the first MLP linear layer **Column-Parallel** and the second linear layer **Row-Parallel**?
- (A) Because Column-Parallel produces partitioned outputs `[Z1 | Z2]` that pass through elementwise `GeLU` with **zero communication**, and Row-Parallel consumes `[Z1, Z2]` directly to produce partial sums requiring only **1 `AllReduce`** at the end!
- (B) Because Row-Parallel cannot run on GPUs.
- (C) To double the number of `AllReduce` calls.
- (D) Because `GeLU` is linear.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(A)**

**Step-by-Step Explanation:**
Elementwise nonlinearities (`GeLU`, `SiLU`) commute with column partitioning ($\text{GeLU}([Z_1 \mid Z_2]) = [\text{GeLU}(Z_1) \mid \text{GeLU}(Z_2)]$), avoiding an extra `AllGather` before the activation!

</details>

---

### Question 2
In Pipeline Parallelism with $P = 4$ stages and $M = 16$ micro-batches, what is the approximate **pipeline bubble fraction** $\frac{P - 1}{M + P - 1}$?

<details>
<summary>Show Solution</summary>

**Correct Answer:** **`3/19` ($\approx 15.8\%$)**

**Step-by-Step Explanation:**
$\frac{4 - 1}{16 + 4 - 1} = \frac{3}{19} \approx 15.8\%$. Increasing micro-batches $M \gg P$ shrinks the bubble!

</details>
