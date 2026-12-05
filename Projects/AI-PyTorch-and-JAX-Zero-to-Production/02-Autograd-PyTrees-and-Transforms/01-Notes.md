# Module 02: Autograd Engines, PyTrees, and Functional Transforms (`vmap`, `grad`, `jvp`, `vjp`)

> **Module:** PyTorch & JAX — Zero to Production Systems  
> **Companion Lab:** [lab02_autograd_vmap.py](lab02_autograd_vmap.py)

---

## 1. Intuition & Engineering Motivation

Differentiation is the heart of deep learning—but **how** a framework differentiates determines what algorithms you can write cleanly and fast:
- Standard `loss.backward()` in PyTorch computes **one** gradient averaged over the entire mini-batch. What if you need **per-example gradients** (for Differential Privacy `DP-SGD` clipping), **exact Jacobians** (for Neural ODEs / Normalizing Flows / Physics-Informed NNs), or **Hessian-Vector Products** (for TRPO Conjugate Gradient or second-order curvature)?
- Naive Python `for` loops over batch items are $100\times$ too slow on GPUs. Both **JAX** (`jax.grad`, `jax.vmap`, `jax.jvp`, `jax.vjp`, `jax.lax.scan`) and **PyTorch 2.x** (`torch.func`) solve this by making differentiation and vectorization **composable functional transformations**.

---

## 2. Dynamic Tape (`torch.autograd`) vs. Functional Transforms (`jax` & `torch.func`)

```mermaid
flowchart TB
    subgraph Tape["PyTorch Dynamic Tape (torch.autograd)"]
        T1["Forward: x -> mm -> relu -> loss"] -->|"Records grad_fn nodes"| T2["loss.backward()"]
        T2 -->|"Walks reverse DAG, frees buffers"| T3["Accumulates into p.grad (+=)"]
    end
    subgraph Func["JAX & torch.func Composable Transforms"]
        F1["Pure fn(params, x)"] -->|"grad(fn)"| F2["Per-sample grad fn"]
        F2 -->|"vmap(..., in_dims=(None, 0))"| F3["Batched per-sample grads (1 fused kernel!)"]
        F3 -->|"jit / compile"| F4["XLA / Inductor fused machine code"]
    end
```

### 2.1 Custom `torch.autograd.Function` vs. `jax.custom_vjp`
When you wrap a custom CUDA/Triton kernel (e.g., FlashAttention) or need **Straight-Through Estimators (STE)** for discrete quantization/VQ-VAE, you must define the forward and backward rules manually:
- **PyTorch:** Subclass `torch.autograd.Function` with `@staticmethod def forward(ctx, x)` (call `ctx.save_for_backward(...)`) and `@staticmethod def backward(ctx, grad_out)`.
- **JAX:** Decorate with `@jax.custom_vjp` and register `def fwd(x): return y, residuals` and `def bwd(residuals, grad_out): return (grad_x,)`.

### 2.2 Forward-Mode (`jvp`) vs. Reverse-Mode (`vjp`) Mechanics
For $\mathbf{y} = f(\mathbf{x})$ with $\mathbf{x} \in \mathbb{R}^P, \mathbf{y} \in \mathbb{R}^M$ and Jacobian $J = \frac{\partial \mathbf{y}}{\partial \mathbf{x}} \in \mathbb{R}^{M \times P}$:
1. **JVP (Forward-Mode):** Given primal $\mathbf{x}$ and tangent $\mathbf{v} \in \mathbb{R}^P$, computes $(\mathbf{y},\; J\mathbf{v})$ in **1 forward pass** with **no saved activations** ($O(1)$ extra memory!).
2. **VJP (Reverse-Mode):** Given primal $\mathbf{x}$ and cotangent $\mathbf{u} \in \mathbb{R}^M$, computes $(\mathbf{y},\; \mathbf{u}^T J)$ by saving forward intermediates and running **1 backward pass**.
3. **Rule of Thumb:**
   - Use **`jacrev`** (stacks $M$ VJPs) when $M \ll P$ (e.g., scalar loss $M = 1$).
   - Use **`jacfwd`** (stacks $P$ JVPs) when $P \ll M$ (e.g., 3D coordinates $\to$ 1M-pixel image).
   - Use **`jvp(grad(f), (x,), (v,))`** (forward-over-reverse) for exact **Hessian-Vector Products** $H\mathbf{v}$ in $O(1)$ passes!

### 2.3 PyTrees & `jax.lax.scan`
- **PyTrees:** Any nested tree of Python `dict`, `list`, `tuple` whose leaves are arrays.
  - `jax.tree_util.tree_map(fn, tree1, tree2)` applies `fn` to every leaf simultaneously (e.g., SGD weight update, gradient norm clipping, EMA target updates!).
  - PyTorch has `torch.utils._pytree` and `torch.optim._foreach_*` multi-tensor kernels.
- **`jax.lax.scan` (Fast Compiled Loops):** A Python `for t in range(1000):` unrolls 1,000 copies of the loop body into the XLA graph (slow compile, huge HLO!). `jax.lax.scan(step_fn, carry, xs)` compiles the body **once** and loops natively inside XLA!

---

## 3. Side-by-Side Production Code: Custom STE & `vmap(grad)`

```python
# --- PyTorch: Straight-Through Estimator (STE) for Quantization ---
import torch

class RoundSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return torch.round(x)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output  # Pass gradient straight through!

# --- JAX: Equivalent Custom VJP for STE ---
import jax
import jax.numpy as jnp

@jax.custom_vjp
def jax_round_ste(x):
    return jnp.round(x)

def _fwd(x): return jnp.round(x), ()
def _bwd(_, g): return (g,)
jax_round_ste.defvjp(_fwd, _bwd)
```

---

## 4. Worked Numericals

### Numerical 1: Memory & Pass Count of `jacfwd` vs. `jacrev`
A neural radiance field (NeRF) maps 3D position + 2D view angle ($P = 5$ inputs) to RGB+density across $M = 10{,}000$ ray points simultaneously? Wait: for a single ray point $P = 5 \to M = 4$, `jacfwd` takes $5$ passes vs `jacrev` $4$ passes; for a batched camera pose optimization with $P = 6$ (SE(3) pose) $\to M = 480 \times 640 = 307{,}200$ pixels:
- `jacfwd` needs **$6$ forward passes** (0 activation memory!).
- `jacrev` needs **$307{,}200$ backward passes**!

### Numerical 2: DP-SGD Per-Example Gradient Clipping Shape
A batch of $B = 32$ examples passes through a Linear layer `W` of shape `(128, 64)`. What is the shape of `per_sample_grads["W"]` from `vmap(grad)`?
**Solution:** `(32, 128, 64)` — one full `(128, 64)` gradient matrix per batch item, which you clip individually to norm $C$ before averaging!

---

## 5. Common Pitfalls & Module 02 Quiz

- **Pitfall 1 — In-Place Ops Breaking PyTorch Autograd:** `h.relu_()` or `x[0] = 0` after `x` was saved by another op increments `x._version`, crashing `.backward()`. Use out-of-place ops when tensors are needed by downstream/saved layers.
- **Pitfall 2 — Python `for` Loops Inside `jax.jit`:** Unrolling 500 RL rollout steps in a Python loop causes 5-minute XLA compile times; always use `jax.lax.scan`.

### Question 1
Which composition computes an exact **Hessian-Vector Product** $H\mathbf{v} = \nabla^2 f(\mathbf{x})\mathbf{v}$ with the lowest memory and $O(1)$ pass cost?
- (A) `jacrev(jacrev(f))(x) @ v`
- (B) `jvp(grad(f), (x,), (v,))` (Forward-over-Reverse)
- (C) `vmap(grad(f))(x)`
- (D) Finite differences on `f`

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
Forward-over-reverse differentiates $\nabla f(\mathbf{x})$ in direction $\mathbf{v}$ without storing a second-order tape or materializing the $P \times P$ Hessian matrix (unlike A, which takes $O(P^2)$ memory and $O(P)$ passes!).

</details>

---

### Question 2
Why should long fixed-length loops (e.g., 1,000 RNN/RL steps) inside `jax.jit` be written with `jax.lax.scan` instead of a Python `for` loop?
- (A) Python `for` loops are illegal in Python 3.
- (B) A Python `for` loop unrolls 1,000 copies of the graph into XLA (massive compile time/memory), whereas `lax.scan` compiles the loop body **once**.
- (C) `lax.scan` automatically runs on CPU.
- (D) `lax.scan` disables gradients.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
`jax.lax.scan` emits a single `while` HLO op in XLA, keeping compile time $O(1)$ in sequence length and enabling automatic gradient checkpointing across steps.

</details>
