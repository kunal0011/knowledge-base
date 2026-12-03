# PyTorch & JAX: Zero to Production Systems

> **Scope:** Complete, production-oriented mastery of **PyTorch (2.x)** and **JAX** side-by-side—covering tensor internals, autograd/PyTrees, neural network frameworks, graph compilation (`torch.compile` vs `jax.jit`/XLA), custom GPU/TPU kernels (Triton vs Pallas), mixed precision & data pipelines, distributed 3D/SPMD training (FSDP vs `jax.sharding`), and production serving (Quantization, PagedAttention, Continuous Batching, Export & Profiling).

---

## Module Curriculum (Basic $\to$ Advanced $\to$ Production)

| Module | Topic | PyTorch & JAX Focus | Lab |
| :--- | :--- | :--- | :--- |
| **01** | [Tensors, Memory Strides & Functional Purity](01-Tensors-Memory-and-PRNG/01-Notes.md) | `Tensor` storage/strides/views vs `jax.Array` immutability & `PRNGKey` splitting | [lab01_tensors_strides.py](01-Tensors-Memory-and-PRNG/lab01_tensors_strides.py) |
| **02** | [Autograd, PyTrees & Functional Transforms](02-Autograd-PyTrees-and-Transforms/01-Notes.md) | `autograd` & `torch.func` vs `jax.grad`, `vmap`, `jvp`/`vjp`, `lax.scan`, PyTrees | [lab02_autograd_vmap.py](02-Autograd-PyTrees-and-Transforms/lab02_autograd_vmap.py) |
| **03** | [NN Abstractions & Optimizer Pipelines](03-NN-Abstractions-and-Optimizers/01-Notes.md) | `nn.Module` & hooks vs Flax NNX / Equinox & Optax functional chains | [lab03_nn_modules.py](03-NN-Abstractions-and-Optimizers/lab03_nn_modules.py) |
| **04** | [Compilation & Graph Capture (`compile` / `jit`)](04-Compilation-TorchCompile-and-XLA/01-Notes.md) | TorchDynamo, FX, AOTAutograd, Inductor vs `jax.jit`, `jaxpr`, StableHLO, XLA | [lab04_compile_fusion.py](04-Compilation-TorchCompile-and-XLA/lab04_compile_fusion.py) |
| **05** | [Custom Kernels (Triton & Pallas) & Roofline](05-Custom-Kernels-Triton-and-Pallas/01-Notes.md) | HBM vs SRAM tiling, Online Softmax, Triton kernels vs JAX Pallas `BlockSpec` | [lab05_roofline_tiling.py](05-Custom-Kernels-Triton-and-Pallas/lab05_roofline_tiling.py) |
| **06** | [Data Pipelines, Mixed Precision & Checkpointing](06-Data-MixedPrecision-and-Checkpointing/01-Notes.md) | `DataLoader`/WebDataset vs Grain, `bf16`/`fp8`, Activation Checkpointing (`remat`) | [lab06_mixed_precision_checkpoint.py](06-Data-MixedPrecision-and-Checkpointing/lab06_mixed_precision_checkpoint.py) |
| **07** | [Distributed Training (DDP, FSDP, TP, GSPMD)](07-Distributed-Training-FSDP-and-Sharding/01-Notes.md) | Collectives, ZeRO/FSDP, 3D Parallelism vs `jax.sharding.Mesh` & GSPMD | [lab07_distributed_sharding_math.py](07-Distributed-Training-FSDP-and-Sharding/lab07_distributed_sharding_math.py) |
| **08** | [Production Serving, Quantization & Profiling](08-Production-Serving-Quantization-and-Ops/01-Notes.md) | INT8/INT4 Quantization, KV Cache, PagedAttention, `torch.export`, Orbax, Profiling | [lab08_production_quant_kv.py](08-Production-Serving-Quantization-and-Ops/lab08_production_quant_kv.py) |
| **09** | [Official Docs Deep Dive: FlexAttention, `custom_op`, `associative_scan`, `shard_map`](09-Official-Docs-Advanced-APIs/01-Notes.md) | PyTorch 2.5+ `FlexAttention`, `torch.library.custom_op`, `nested`, `expandable_segments`, JAX `lax` & `shard_map` | [lab09_flex_scan_custom_op.py](09-Official-Docs-Advanced-APIs/lab09_flex_scan_custom_op.py) |
| **10** | [Frontier Scaling Playbook & Canonical Systems Books](10-Frontier-Scaling-Playbook-and-Books/01-Notes.md) | *How to Scale Your Model* ($T_{\text{math}}$ vs $T_{\text{comms}}$), MFU, Ring Attention, MoE `AllToAll`, Book Guide | [lab10_scaling_comms_math.py](10-Frontier-Scaling-Playbook-and-Books/lab10_scaling_comms_math.py) |

---

## Core Philosophy: PyTorch vs. JAX Mental Model

| Dimension | PyTorch (2.x) | JAX |
| :--- | :--- | :--- |
| **Execution Paradigm** | Eager-first OOP + opt-in compiler (`torch.compile`) | Pure functional transformations (`jit`, `grad`, `vmap`, `pmap`) |
| **State & Mutability** | Mutable tensors (`x.add_(1)`) & stateful `nn.Module` | Strictly immutable `jax.Array`; explicit state passing |
| **Randomness** | Global hidden RNG state (`torch.manual_seed`) | Explicit splittable `jax.random.PRNGKey` (reproducible under parallelism) |
| **Hardware Dominance** | NVIDIA GPUs (CUDA + Triton ecosystem) | Google TPUs & multi-host GPU clusters (XLA + GSPMD) |
| **Production Sweet Spot** | Dynamic models, custom CUDA/Triton, vLLM/PyTorch serving | Massive TPU/GPU SPMD pre-training (Gemini, Grok, AlphaFold) |
