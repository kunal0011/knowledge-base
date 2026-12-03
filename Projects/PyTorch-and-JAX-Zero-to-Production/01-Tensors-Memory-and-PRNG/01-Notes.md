# Module 01: Tensor Internals, Memory Layout, Broadcasting, and Functional Purity

> **Module:** PyTorch & JAX — Zero to Production Systems  
> **Companion Lab:** [lab01_tensors_strides.py](lab01_tensors_strides.py)

---

## 1. Intuition & Real-World Engineering Motivation

Why do senior ML systems engineers care about **tensor strides, contiguity, and functional purity**?
1. **Silent Copies Kill GPU Throughput:** Calling `.reshape()` or `.permute()` carelessly inside a Transformer attention loop can trigger hidden `cudaMemcpy` device-to-device copies on 100 MB activation tensors, saturating HBM bandwidth and stalling Tensor Cores.
2. **Distributed & Compiled Execution Requires Purity:** In PyTorch, mutating a tensor in place (`x += 1`) can silently corrupt `autograd` version counters (`RuntimeError: one of the variables needed for gradient computation has been modified by an inplace operation`). In JAX, arrays may be **sharded across 256 TPUs/GPUs**; mutating an array in place or relying on hidden global RNG state makes parallel XLA compilation impossible.

Understanding **PyTorch's Storage/Stride model** and **JAX's Immutable Sharded Array + `PRNGKey` model** is the foundation for writing bug-free, zero-overhead ML systems.

---

## 2. PyTorch Tensor Internals: Storage, Stride, Offset, and Views

### 2.1 Logical Tensor vs. Physical `UntypedStorage`
Every `torch.Tensor` consists of two parts:
1. **Physical Memory (`UntypedStorage`):** A flat, 1D contiguous array of raw bytes on CPU RAM or GPU HBM.
2. **Metadata Header (`TensorImpl`):** Tiny struct storing `shape`, `stride`, `storage_offset`, `dtype`, `device`, and `requires_grad`.

```mermaid
flowchart LR
    subgraph Storage["Physical 1D Storage (float32 x 6)"]
        S["[0]: 10 | [1]: 20 | [2]: 30 | [3]: 40 | [4]: 50 | [5]: 60"]
    end
    subgraph T1["Tensor A: shape=(2,3), stride=(3,1), offset=0"]
        V1["A[i,j] -> idx = 0 + 3*i + 1*j"]
    end
    subgraph T2["Tensor A.T: shape=(3,2), stride=(1,3), offset=0"]
        V2["Zero-copy! A.T[i,j] -> idx = 0 + 1*i + 3*j"]
    end
    subgraph T3["Slice A[:, 1:]: shape=(2,2), stride=(3,1), offset=1"]
        V3["Zero-copy! idx = 1 + 3*i + 1*j"]
    end
    Storage --> T1
    Storage --> T2
    Storage --> T3
```

### 2.2 Exact Stride Addressing Formula
Given `storage_offset` $o$ and `stride` $(s_0, s_1, \dots, s_{k-1})$, element $A[i_0, \dots, i_{k-1}]$ lives at 1D index:

$$
\text{idx}(i_0, \dots, i_{k-1}) = o + \sum_{d=0}^{k-1} i_d \cdot s_d
$$

- **C-Contiguous (Row-Major):** Last dimension moves by $1$ ($s_{k-1} = 1$), and $s_d = \prod_{m=d+1}^{k-1} D_m$.
- **Channels-Last (`NHWC`) in Vision CNNs:** Tensor shape logically stays `(N, C, H, W)` in PyTorch APIs, *but* strides are reordered to `(H*W*C, 1, W*C, C)` (`x.to(memory_format=torch.channels_last)`), allowing cuDNN Tensor Cores to read all $C$ channels of a pixel contiguously!

### 2.3 Zero-Copy Views vs. Copies (`view`, `reshape`, `contiguous`, `clone`)
| Operation | Zero-Copy? | Shares Storage? | When It Fails / Copies |
| :--- | :---: | :---: | :--- |
| `x.transpose(0, 1)` / `x.permute(...)` | Yes | Yes | Never fails; swaps `stride` tuple in $O(1)$. |
| `x.view(new_shape)` | Yes | Yes | Fails with `RuntimeError` if tensor strides are incompatible (non-contiguous). |
| `x.reshape(new_shape)` | Maybe | Maybe | Returns a view if stride-compatible; otherwise allocates a contiguous copy. |
| `x.expand(new_shape)` | Yes | Yes | Sets expanded size-1 dimension stride to **`0`**! |
| `x.repeat(k, ...)` | No | No | Physically duplicates memory $k$ times (avoid when `expand` works!). |
| `x.contiguous()` | No-op if contiguous | Only if already contiguous | Allocates new contiguous buffer if `not x.is_contiguous()`. |
| `x.clone()` | No | No | Always allocates fresh storage (keeps autograd history!). |

### 2.4 Broadcasting Rules (PyTorch & JAX Identical Semantics)
Two shapes are broadcast-compatible if, **aligning from the trailing (rightmost) dimension**:
1. Dimensions are equal, OR
2. One of them is `1`, OR
3. One tensor has fewer dimensions (implicitly padded with `1`s on the left).

In PyTorch, broadcasting sets the size-1 dimension's stride to **`0`**, consuming zero extra RAM/VRAM until an elementwise kernel writes an output.

---

## 3. JAX `Array` Internals: Immutability, Functional Updates & `PRNGKey`

### 3.1 Why `jax.Array` Is Strictly Immutable
In JAX, an array `x` is a mathematical value that XLA may place in CPU RAM, GPU HBM, or shard across 1,000 TPUs.
- **No In-Place Mutation:** `x[0] = 5` raises `TypeError: '<class jaxlib.xla_extension.ArrayImpl>' object does not support item assignment`.
- **Functional Update Syntax (`.at[...]`):**
  - `y = x.at[0].set(5.0)`
  - `y = x.at[idx].add(1.0)` (automatically handles duplicate indices atomically—essential for scatter-add in GNNs & embeddings!)
- **Zero-Overhead Inside `jax.jit`:** Even though `x.at[0].set(5.0)` is semantically a pure copy, XLA's **buffer donation / alias analysis** (`donate_argnums`) reuses `x`'s physical buffer in place whenever `x` is no longer referenced!

### 3.2 Explicit `PRNGKey` Splitting Tree
```mermaid
flowchart TD
    Root["key = jax.random.key(42)"] --> Split1["k_init, k_train = jax.random.split(key, 2)"]
    Split1 --> Init["k_init -> split(k_init, L) for L layers"]
    Split1 --> Step0["k_train -> fold_in(k_train, step)"]
    Step0 --> Drop["k_drop -> Dropout mask"]
    Step0 --> Batch["k_batch -> Mini-batch shuffle"]
```

- **Rule 1 — Never Reuse a Key:** Calling `jax.random.normal(key)` twice with the *same* `key` returns the **exact same random numbers**!
- **Rule 2 — `split` vs `fold_in`:** Use `jax.random.split(key, num)` for parallel branches, and `jax.random.fold_in(key, step)` inside training loops/scans to derive a unique deterministic key per iteration step.

---

## 4. Side-by-Side Production Code: PyTorch vs. JAX

```python
# ==================== PyTorch 2.x ====================
import torch

# 1. Channels-last memory format for Tensor Core CNN speedups
img = torch.randn(32, 64, 56, 56).to(memory_format=torch.channels_last)
assert not img.is_contiguous()
assert img.is_contiguous(memory_format=torch.channels_last)

# 2. Avoiding accidental copy with expand vs repeat
bias = torch.randn(1, 1, 128)
b_exp = bias.expand(32, 512, 128)   # stride=(0, 0, 1), 0 extra bytes!

# 3. Scatter-add (functional vs in-place)
out = torch.zeros(5, 4)
idx = torch.tensor([0, 2, 0])
src = torch.ones(3, 4)
out.index_add_(0, idx, src)         # out[0] == 2.0, out[2] == 1.0

# ==================== JAX ====================
import jax
import jax.numpy as jnp

# 1. Pure scatter-add via .at[].add()
out_jax = jnp.zeros((5, 4)).at[idx].add(src)

# 2. Vectorized independent random keys across a batch (vmap over keys!)
key = jax.random.key(0)
batch_keys = jax.random.split(key, 32)  # shape (32,) keys
# jax.vmap(lambda k: jax.random.normal(k, (16,)))(batch_keys)
```

---

## 5. Worked Numericals

### Numerical 1: Complex View/Slice Stride & Address Calculation
Given `A = torch.arange(60).reshape(3, 4, 5)`, compute `A`'s initial strides, and then find the `shape`, `stride`, `storage_offset`, and value at `B[1, 1, 2]` for `B = A[1:, ::-1, ::2]` (reverse dim 1 via `torch.flip` or slice; in PyTorch negative step slicing isn't allowed directly, so take `B = A[1:, 1:4, ::2]`).

**Solution:**
1. `A` has `shape=(3, 4, 5)` $\implies$ `stride = (4*5, 5, 1) = (20, 5, 1)`, `offset = 0`.
2. Slice `1:` on dim 0 $\implies$ size `2`, offset `+= 1 * 20 = 20`.
3. Slice `1:4` on dim 1 $\implies$ size `3`, offset `+= 1 * 5 = 5` (total offset `25`), stride `5`.
4. Slice `::2` on dim 2 $\implies$ indices `{0, 2, 4}` (size `3`), stride `1 * 2 = 2`.
5. Thus `B` has `shape=(2, 3, 3)`, `stride=(20, 5, 2)`, `offset=25`.
6. Value at `B[1, 1, 2]`: $25 + 1(20) + 1(5) + 2(2) = 25 + 20 + 5 + 4 = \mathbf{54}$ (which equals `A[2, 2, 4] = 2(20) + 2(5) + 4 = 54`!).

### Numerical 2: Broadcasting Output Shape & Memory
Suppose `X` has shape `(32, 1, 64, 1)` and `Y` has shape `(16, 1, 128)` in `float32` (`4 bytes`). What is the broadcast output shape, and how many MB does the output tensor allocate?

**Solution:**
Align from right:
- `X`: `(32,  1, 64,   1)`
- `Y`: `( 1, 16,  1, 128)`
- Output shape: `(32, 16, 64, 128)`.
- Elements: $32 \times 16 \times 64 \times 128 = 2^5 \times 2^4 \times 2^6 \times 2^7 = 2^{22} = 4{,}194{,}304$.
- Memory (`4 bytes`): $2^{22} \times 4 = 2^{24}\text{ bytes} = 16\text{ MiB}$.

---

## 6. Common Pitfalls & Module 01 Quiz

- **Pitfall 1 — Broadcasting Bug `(N,) + (N, 1)`:** Adding a `(N,)` 1D loss vector to a `(N, 1)` column tensor silently broadcasts to `(N, N)`! Always assert shapes or `squeeze`/`unsqueeze` explicitly.
- **Pitfall 2 — `PRNGKey` Reuse in JAX:** Passing the same `key` to two dropout layers creates *identical* dropout masks! Always `split` or `fold_in`.

### Question 1
What is the `stride` of a tensor `y = x.expand(64, 128)` created from `x` of shape `(1, 128)`?
- (A) `(128, 1)`
- (B) `(0, 1)`
- (C) `(1, 0)`
- (D) `(64, 128)`

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
Expanding a size-1 dimension sets its stride to **`0`** so every row index `0..63` reads from the same row in storage with zero memory allocation.

</details>

---

### Question 2
In JAX, why is `x = x.at[0].set(1.0)` inside `@jax.jit` typically **just as fast** as PyTorch's in-place `x[0] = 1.0`?
- (A) Because JAX silently converts `.at[].set()` into Python lists.
- (B) Because XLA's buffer aliasing / donation reuses `x`'s physical memory buffer in place whenever the old `x` is dead after that line.
- (C) Because JAX arrays live on CPU.
- (D) Because `.at[].set()` skips writing to memory.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
Pure functional semantics apply at the Python/jaxpr level; at compile time, XLA performs liveness analysis (and `donate_argnums` for function arguments) to mutate dead buffers in place with zero extra copy.

</details>

---

### Question 3 (Numerical)
A tensor `A` has `shape=(4, 5, 6)`, contiguous `stride=(30, 6, 1)`, and `storage_offset=0`. You slice `B = A[2:, 1:4, ::3]`. What are `B`'s `storage_offset` and `stride`?

<details>
<summary>Show Solution</summary>

**Correct Answer:** **`storage_offset = 66`, `stride = (30, 6, 3)`**

**Step-by-Step Explanation:**
`offset = 2 * 30 + 1 * 6 + 0 * 1 = 60 + 6 = 66`. Stride on dim 2 multiplies by step `3`: `(30, 6, 3)`.

</details>
