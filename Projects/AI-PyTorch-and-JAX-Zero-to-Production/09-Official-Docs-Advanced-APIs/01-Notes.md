# Module 09: Official PyTorch 2.x & JAX Docs Deep Dive (Missing Production APIs)

> **Official References:**
> - PyTorch 2.x Docs: `torch.nn.attention.flex_attention`, `torch.library.custom_op`, `torch.nested`, `torch.cuda.memory`, `torch.distributed.tensor` (`DTensor`)
> - JAX Docs: `jax.lax` (`cond`, `while_loop`, `scan`, `associative_scan`), `jax.experimental.shard_map`, `jax.debug`, `jax.pure_callback`
> **Companion Lab:** [lab09_flex_scan_custom_op.py](lab09_flex_scan_custom_op.py)

---

## 1. PyTorch 2.x Official Docs Deep Dive

### 1.1 `FlexAttention` (`torch.nn.attention.flex_attention`, PyTorch 2.5+)
Previously, if you needed anything beyond standard causal FlashAttention (e.g., **Sliding Window**, **Document/Packed Sequence Masking**, **ALiBi**, **Soft-Capping**, **Prefix-LM**), you had to write a custom CUDA/Triton kernel or fall back to slow $O(T^2)$ eager attention!
**`FlexAttention`** lets you write arbitrary `score_mod` and `mask_mod` functions in **pure Python**, and `torch.compile` lowers them into a **fused FlashAttention Triton kernel** with **block-sparsity skipping** (`create_block_mask`)!

```python
from torch.nn.attention.flex_attention import flex_attention, create_block_mask

def sliding_window_causal(b, h, q_idx, kv_idx):
    return (q_idx >= kv_idx) & (q_idx - kv_idx <= 1024)

def alibi_score_mod(score, b, h, q_idx, kv_idx):
    return score - 0.5 * (q_idx - kv_idx)  # Compiled directly into SRAM!

block_mask = create_block_mask(sliding_window_causal, B=None, H=None, Q_LEN=8192, KV_LEN=8192)
out = torch.compile(flex_attention)(q, k, v, score_mod=alibi_score_mod, block_mask=block_mask)
```

### 1.2 Registering Custom Ops for `torch.compile` & `torch.export` (`torch.library.custom_op`)
If you call a custom Triton/C++ kernel directly inside `torch.compile(..., fullgraph=True)`, TorchDynamo hits a **graph break**!
In PyTorch 2.4+, register it cleanly with `@torch.library.custom_op` + `@register_fake` (meta shape inference) + `register_autograd`:

```python
@torch.library.custom_op("mylib::fused_scale_relu", mutates_args=())
def fused_scale_relu(x: torch.Tensor, scale: float) -> torch.Tensor:
    return torch.relu(x * scale)

@fused_scale_relu.register_fake
def _(x: torch.Tensor, scale: float) -> torch.Tensor:
    return torch.empty_like(x)  # Zero-compute shape/dtype contract for Dynamo/Export!
```

### 1.3 `torch.nested` (Jagged Tensors) & CUDA Memory Allocator
- **Jagged Tensors (`torch.nested.nested_tensor(..., layout=torch.jagged)`):** Pack variable-length sequences `[seq_len_1, seq_len_2, ...]` without wasting FLOPs or VRAM on `<PAD>` tokens!
- **CUDA Caching Allocator (`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`):** PyTorch caches freed GPU blocks to avoid slow `cudaMalloc` calls. Variable sequence lengths cause **memory fragmentation** (plenty of free VRAM in small chunks, yet OOM on a large allocation!). Setting `expandable_segments:True` uses virtual memory mapping to stitch non-contiguous physical pages together, and `torch.cuda.memory._record_memory_history()` exports a **Memory Snapshot** flamegraph to pinpoint leaks!

---

## 2. JAX Official Docs Deep Dive

### 2.1 JAX Control Flow & `jax.lax.associative_scan` (Parallel Prefix Scan)
Because `@jax.jit` traces with abstract `ShapedArray` values, Python `if`/`while`/`for` cannot branch on runtime array values:
| Python Construct | JAX Primitive (`jax.lax`) | Differentiable? | Key Production Use Case |
| :--- | :--- | :---: | :--- |
| `if cond: f(x) else: g(x)` | `jax.lax.cond(cond, f, g, x)` | Yes | Mixture-of-Experts / conditional routing |
| `for i in range(N):` | `jax.lax.scan(step_fn, carry, xs)` | Yes | Sequential RNN / RL rollout loops |
| `while cond(c): c = body(c)` | `jax.lax.while_loop(cond, body, c)` | Forward-only (use `scan` for grad!) | Iterative convergence / Newton loops |
| Linear Recurrence $h_t = a_t h_{t-1} + b_t$ | **`jax.lax.associative_scan(fn, elems)`** | Yes | **Parallel $O(\log T)$ State-Space Models (Mamba / S4 / LRU)!** |

**Why `associative_scan` Is Magic:** A linear recurrence $h_t = a_t h_{t-1} + b_t$ looks sequential ($O(T)$ steps), *but* composing affine maps $(a_2, b_2) \circ (a_1, b_1) = (a_2 a_1,\; a_2 b_1 + b_2)$ is **associative**! `jax.lax.associative_scan` evaluates all $T$ steps in **$O(\log T)$ parallel depth** on GPU/TPU!

### 2.2 `jax.experimental.shard_map` (`shard_map`)
While `jax.jit` + `NamedSharding` (**GSPMD**) automatically inserts collectives, sometimes you want **explicit per-chip control** (e.g., **Ring Attention** passing $K, V$ blocks around a ring of GPUs, or custom **MoE `lax.all_to_all`**):

```python
from jax.experimental.shard_map import shard_map
from jax.sharding import PartitionSpec as P

# Inside shard_map, `x_local` has shape (B // N_dp, D) and you can call `jax.lax.ppermute` / `jax.lax.psum`!
# f_sharded = shard_map(fn, mesh=mesh, in_specs=P("dp", None), out_specs=P("dp", None))
```

### 2.3 Debugging & Host Callbacks Inside `jax.jit`
- **`jax.debug.print("loss={}", loss)`:** Prints live runtime values *inside* a `@jax.jit`-compiled XLA kernel without breaking compilation!
- **`jax.pure_callback(host_fn, result_shape_dtype, x)`:** Calls arbitrary NumPy/SciPy CPU code from inside `jax.jit` (with explicit abstract output shape).

---

## 3. Worked Numericals & Module 09 Quiz

### Numerical 1: `jax.lax.associative_scan` Depth vs. `lax.scan`
For sequence length $T = 4096$ in a Mamba / Linear RNN layer:
- **`jax.lax.scan`:** $4096$ sequential steps.
- **`jax.lax.associative_scan`:** $\log_2(4096) = \mathbf{12}$ parallel tree steps (**$341\times$ shallower critical path!**).

### Question 1
Why does `torch.library.custom_op` require a companion `@op.register_fake` function in PyTorch 2.x?
- (A) To compute gradients automatically without backward code.
- (B) To tell TorchDynamo / `torch.export` the exact **output shape, dtype, and device** from abstract metadata inputs *without* executing the real GPU kernel during tracing.
- (C) To quantize the custom op to INT4.
- (D) To disable CUDA Graphs.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
During `torch.compile` / `torch.export` tracing, PyTorch passes `FakeTensor`s (metadata only, no GPU data). `@register_fake` lets the compiler propagate shapes/dtypes cleanly without a graph break.

</details>

---

### Question 2
Which JAX primitive evaluates a linear recurrence $h_t = a_t h_{t-1} + b_t$ across $T$ tokens in **$O(\log T)$** parallel depth instead of $O(T)$ sequential steps?
- (A) `jax.lax.while_loop`
- (B) **`jax.lax.associative_scan`**
- (C) `jax.lax.cond`
- (D) `jax.debug.print`

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
Because affine composition $(a_2, b_2) \circ (a_1, b_1) = (a_2 a_1, a_2 b_1 + b_2)$ is associative, Blelloch parallel prefix scan computes all $T$ hidden states in $O(\log T)$ depth.

</details>
