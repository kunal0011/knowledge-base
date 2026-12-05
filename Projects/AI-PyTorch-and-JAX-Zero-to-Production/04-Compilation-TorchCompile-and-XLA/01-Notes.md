# Module 04: Compilation & Graph Capture (`torch.compile` / TorchInductor vs. `jax.jit` / XLA)

> **Module:** PyTorch & JAX — Zero to Production Systems  
> **Companion Lab:** [lab04_compile_fusion.py](lab04_compile_fusion.py)

---

## 1. Intuition: Escaping the Python Interpreter & HBM Bandwidth Wall

In Eager Python (`y = torch.sin(x) + torch.cos(x) * 2.0`), every single operator incurs:
1. **Python/C++ Dispatch Overhead:** ~5–15 microseconds per op (slower than the GPU math itself for small tensors!).
2. **HBM Round-Trip Traffic:** `sin` reads `x` from HBM and writes `t1` to HBM; `cos` reads `x` and writes `t2`; `mul` reads `t2` and writes `t3`; `add` reads `t1, t3` and writes `y`!

**Graph Compilation** (`torch.compile` in PyTorch 2.x; `@jax.jit` in JAX) captures the whole block, **fuses** elementwise/reduction ops into **one single GPU/TPU kernel**, eliminates Python dispatch, and schedules memory reuse statically!

---

## 2. Under the Hood: `torch.compile` vs. `jax.jit` Pipelines

```mermaid
flowchart TB
    subgraph TorchCompile["PyTorch 2.x: torch.compile Stack"]
        D1["Python Bytecode"] --> D2["TorchDynamo (PEP 523 Frame Eval)"]
        D2 -->|"Guards pass -> FX Graph"| D3["AOTAutograd (Joint Forward + Backward FX)"]
        D2 -.->|"Unsupported Python -> Graph Break"| D2B["Eager Python Fallback"]
        D3 -->|"Min-Cut Partitioner"| D4["TorchInductor (Loop Fusion + Triton / C++ Codegen)"]
    end
    subgraph JAXJit["JAX: @jax.jit + XLA Stack"]
        J1["Python Function"] --> J2["Abstract Tracing (ShapedArray)"]
        J2 --> J3["jaxpr (Closed Pure Functional IR)"]
        J3 --> J4["StableHLO (Portable MLIR Dialect)"]
        J4 --> J5["XLA Compiler (Fusion, Buffer Aliasing, Collective Overlap)"]
    end
```

### 2.1 How TorchDynamo Works (Guards & Graph Breaks)
- **Guards:** TorchDynamo inspects the Python frame's bytecode and generates fast C++ **guards** (e.g., `x.shape == (32, 128)`, `x.dtype == float32`, `x.device == cuda:0`). On subsequent calls, if all guards pass, it jumps straight to the compiled Triton binary!
- **Graph Breaks:** If Dynamo hits `print(x)`, `x.item()`, `if x.sum() > 0:`, or an unsupported third-party C library, it **splits** the graph into before/after subgraphs and runs that line in Eager Python. Too many graph breaks destroy fusion speedups!
- **Diagnostics:** Run `TORCH_LOGS="graph_breaks,recompiles"` or `torch._dynamo.explain(fn)(x)` in CI, and use `fullgraph=True` on performance-critical blocks!

### 2.2 How `jax.jit` Works (`ShapedArray`, `static_argnums`, `donate_argnums`)
- **`ShapedArray` Tracers:** When `jit(fn)(x)` runs the first time, JAX replaces `x` with an abstract tracer knowing only `(shape, dtype)`. It records primitive ops into a **jaxpr**, lowers to **StableHLO**, and compiles via **XLA**.
- **`static_argnums` / `static_argnames`:** Hyperparameters like `is_training: bool` or `num_heads: int` that control Python `if` branches or shapes must be marked static (`@partial(jax.jit, static_argnums=(1,))`). Changing a static arg triggers recompilation!
- **`donate_argnums`:** Tells XLA it may overwrite input buffers (e.g., `params, opt_state` in `train_step`) with the output buffers, cutting peak VRAM in half for state updates!

### 2.3 Compilation Modes & CUDA Graphs
- `torch.compile(model, mode="reduce-overhead")`: Wraps the compiled kernels in **CUDA Graphs**—recording the entire sequence of GPU kernel launches once and replaying them in **1 CPU syscall**, eliminating CPU launch latency for small-batch inference!
- `torch.compile(model, mode="max-autotune")`: Benchmarks multiple Triton tile sizes and cuBLAS/CUTLASS MatMul configs to pick the fastest kernel (slower initial compile, fastest steady-state).

---

## 3. Worked Numericals & Module 04 Quiz

### Numerical 1: Recompilation Budget with Bucketing
An NLP service receives sequences of arbitrary length $T \in [1, 2048]$.
- **Without bucketing:** Up to **2,048** separate XLA/Inductor compilations ($\sim 10\text{ s}$ each $\implies$ hours of stalls!).
- **With power-of-2 bucketing** (`{64, 128, 256, 512, 1024, 2048}`): At most **6** compiled graphs in cache, with worst-case padding waste $< 2\times$!

### Question 1
What does **AOTAutograd's Min-Cut Partitioner** inside `torch.compile` decide automatically?
- (A) Which tensors to quantize to INT4.
- (B) Which cheap intermediate activations (like `gelu` or `silu` outputs) to **recompute** during backward instead of saving in HBM—automatically balancing memory bandwidth vs. VRAM!
- (C) Which GPUs to place on NVLink.
- (D) How many `DataLoader` workers to spawn.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
AOTAutograd traces the joint forward+backward graph and runs a min-cut max-flow algorithm to find the smallest activation cut to save from forward to backward, recomputing cheap elementwise ops on the fly inside fused backward Triton kernels!

</details>

---

### Question 2
In JAX, what is the purpose of `donate_argnums=(0,)` in `@partial(jax.jit, donate_argnums=(0,)) def train_step(state, batch):`?
- (A) It deletes `state` after 1 epoch.
- (B) It gives XLA permission to **alias and reuse** `state`'s input memory buffers for the returned `new_state`, avoiding allocating a second copy of weights and optimizer states in HBM!
- (C) It shares `state` across the internet.
- (D) It disables `jax.grad`.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
Without `donate_argnums`, pure functional updates on a 50 GB `TrainState` would momentarily require 100 GB of HBM to hold both old and new states. Buffer donation lets XLA overwrite the old `state` buffers safely in place.

</details>
