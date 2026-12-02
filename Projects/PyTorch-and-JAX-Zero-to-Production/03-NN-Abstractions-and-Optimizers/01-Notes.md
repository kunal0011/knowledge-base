# Module 03: Neural Network Abstractions (`nn.Module` vs. Flax NNX / Equinox & Optax)

> **Module:** PyTorch & JAX — Zero to Production Systems  
> **Companion Lab:** [lab03_nn_modules.py](lab03_nn_modules.py)

---

## 1. Intuition & Engineering Motivation

Writing raw matrix multiplications works for 2-layer MLPs, but breaks down at 100-layer Transformers with LoRA adapters, weight tying, EMA shadow weights, BatchNorm running stats, and AdamW parameter groups.
- **PyTorch (`torch.nn.Module`):** Solves this with **Stateful OOP**. Parameters, buffers, and submodules form a hierarchy (`model.named_parameters()`), hooks inspect/modify activations without editing source code, and `torch.optim` mutates weights in place.
- **JAX (`Flax Linen`, `Flax NNX`, `Equinox`, `Optax`):** Must keep transformations (`jit`, `grad`, `vmap`) **pure**, so model state is explicitly separated from computation—either via `params` PyTrees (`Flax Linen`), PyTree dataclasses (`Equinox`), or the modern **`Flax NNX`** (`nnx.split` / `nnx.update`) that bridges PyTorch-style OOP ergonomics with JAX purity!

---

## 2. Stateful OOP vs. Functional / Split-State Architectures

```mermaid
flowchart LR
    subgraph PyTorch["PyTorch nn.Module (Stateful OOP)"]
        M["model = Transformer()"] -->|"forward(x)"| L["loss.backward()"]
        L -->|"mutates .grad"| O["optimizer.step()"]
        O -->|"mutates params in place"| M
    end
    subgraph JAX_NNX["JAX Flax NNX + Optax (Split-State Functional)"]
        N["model = Transformer(rngs=nnx.Rngs(0))"] -->|"nnx.split(model)"| SP["graphdef, state"]
        SP -->|"jit(train_step)"| UP["grad + optax.adamw -> new_state"]
        UP -->|"nnx.update(model, new_state)"| N
    end
```

### 2.1 PyTorch `nn.Module` Power Features for Production
1. **Parameters vs. Buffers:**
   - `nn.Parameter(tensor)`: Tracked by `model.parameters()` and updated by `optimizer.step()`.
   - `self.register_buffer("name", tensor, persistent=True)`: Tracked by `.to(device)` and `state_dict()`, **not** updated by optimizer (ideal for RoPE `cos`/`sin` tables, causal masks, BatchNorm `running_mean`). Set `persistent=False` for huge recomputable caches you don't want bloated inside checkpoint files!
2. **Forward & Backward Hooks (`register_forward_hook`):**
   Attach callbacks to any layer at runtime to extract embeddings, compute activation norms for `NaN` debugging, or inject **Activation Patching / Steering** in mechanistic interpretability without modifying the model class!
3. **Weight Tying:** Sharing `lm_head.weight = tok_emb.weight` in PyTorch is a single pointer assignment—autograd automatically **sums** gradients from both uses! (In JAX/Flax, tie weights functionally inside `__call__` using `self.tok_emb.embedding.T`.)
4. **Weight-Decay Filtering:** Production optimizers separate 2D+ matrices (`weight_decay=0.1`) from 1D biases and LayerNorm/RMSNorm scales (`weight_decay=0.0`).

### 2.2 JAX Ecosystem: `Optax` + `Flax NNX` / `Equinox`
- **Optax Composable Chains:**
  ```python
  tx = optax.chain(
      optax.clip_by_global_norm(1.0),
      optax.adamw(learning_rate=optax.warmup_cosine_decay_schedule(
          init_value=0.0, peak_value=3e-4, warmup_steps=2000, decay_steps=100000
      ), weight_decay=0.1, mask=decay_mask_fn),
  )
  ```
- **Multi-Step Gradient Accumulation in Optax:** Simply wrap with `optax.MultiSteps(tx, every_k_schedule=4)`—no manual `loss / accum_steps` scaling bugs!

---

## 3. Side-by-Side Code: PyTorch `nn.Module` vs. JAX `Flax NNX`

```python
# --- PyTorch ---
import torch
import torch.nn as nn

class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        rms = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return x * rms * self.weight

# --- JAX (Flax NNX) ---
from flax import nnx
import jax.numpy as jnp

class JaxRMSNorm(nnx.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        self.eps = eps
        self.weight = nnx.Param(jnp.ones((dim,)))

    def __call__(self, x):
        rms = jax.lax.rsqrt(jnp.mean(x ** 2, axis=-1, keepdims=True) + self.eps)
        return x * rms * self.weight.value
```

---

## 4. Worked Numericals & Module 03 Quiz

### Numerical 1: Parameter Count with Weight Tying
A Transformer has `vocab_size = 32,000`, `d_model = 4,096`. How many parameters are saved by tying `tok_emb.weight` and `lm_head.weight`?
**Solution:** $32{,}000 \times 4{,}096 = \mathbf{131{,}072{,}000}$ parameters ($\approx 262\text{ MB}$ in `bf16`!).

### Question 1
Why should `weight_decay` in AdamW be set to `0.0` for 1D LayerNorm/RMSNorm scale parameters (`gamma`) and bias vectors?
- (A) Because 1D parameters have negligible capacity to overfit, and decaying `gamma` toward 0 shrinks residual-branch scales or breaks normalization invariance.
- (B) Because PyTorch throws an error if `weight_decay > 0` on 1D tensors.
- (C) Because `weight_decay` only works on `int8` tensors.
- (D) Because biases are stored as buffers.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(A)**

**Step-by-Step Explanation:**
Biases and norm gain vectors (`ndim < 2`) contain $< 0.1\%$ of parameters and do not overfit; decaying norm gains toward zero collapses signal magnitude through deep residual blocks.

</details>

---

### Question 2
In PyTorch, what is the memory & performance benefit of `optimizer.zero_grad(set_to_none=True)` over `optimizer.zero_grad(set_to_none=False)`?
- (A) It skips launching a `memset(0)` GPU kernel over every gradient tensor and releases gradient buffers until the next backward pass (saving up to $1\times$ model size in peak memory).
- (B) It halves the learning rate.
- (C) It fuses AdamW into one Triton kernel.
- (D) It clears `state_dict()`.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(A)**

**Step-by-Step Explanation:**
`set_to_none=True` (default in modern PyTorch) frees `.grad` pointers instead of writing zeros to HBM, avoiding `memset` overhead and reducing peak VRAM before the next forward pass.

</details>
