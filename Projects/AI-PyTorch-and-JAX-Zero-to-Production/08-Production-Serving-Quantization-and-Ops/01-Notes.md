# Module 08: Production Systems — Quantization, Serving (vLLM / JetStream), Export, and Profiling

> **Module:** PyTorch & JAX — Zero to Production Systems  
> **Companion Lab:** [lab08_production_quant_kv.py](lab08_production_quant_kv.py)

---

## 1. End-to-End Production Inference Architecture

Training optimizes **tokens/sec/GPU** (throughput, large batch sizes). Production serving optimizes **two conflicting SLAs**:
1. **TTFT (Time-To-First-Token):** Prefill latency (compute-bound over prompt tokens $T_p$).
2. **ITL / TPOT (Inter-Token Latency / Time-Per-Output-Token):** Decode latency (memory-bandwidth bound per generated token).

```mermaid
flowchart LR
    Req["Incoming Requests (Prompt + Max Tokens)"] --> Sched["Continuous Batching Scheduler (vLLM / JetStream)"]
    Sched -->|"Chunked Prefill"| Pre["Prefill Phase (Compute-Bound -> TTFT)"]
    Sched -->|"Iteration-Level Decode"| Dec["Decode Phase (Memory-BW-Bound -> ITL)"]
    Pre <-->|"Allocate 16-token Pages"| KV["PagedAttention Block Table (Zero Fragmentation + Prefix Cache)"]
    Dec <--> KV
    Dec -->|"Verify K+1 tokens in 1 pass"| Spec["Speculative Decoding (Draft Model / Medusa / Eagle)"]
```

---

## 2. Quantization (INT8, INT4, NF4, AWQ, GPTQ, FP8)

### 2.1 Symmetric vs. Affine Quantization Math
- **Symmetric (Weights):** $q = \text{round}\big(\text{clip}(w / s, -2^{b-1}, 2^{b-1}-1)\big)$ where $s = \frac{\max |w|}{2^{b-1}-1}$, dequantized via $\hat{w} = s \cdot q$. (Fastest: no zero-point offset in MatMul!).
- **Asymmetric / Affine (Activations / KV Cache):** $q = \text{round}\big(\text{clip}(x / s + z, 0, 2^b - 1)\big)$, $\hat{x} = s(q - z)$.
- **Group-Wise Quantization (`group_size=128`):** Instead of 1 scale per entire matrix, store 1 `fp16` scale per 128 consecutive weights—preventing a single outlier weight from crushing precision across the whole row!
- **AWQ (Activation-Aware Weight Quantization):** Protects the top $0.1\%\text{--}1\%$ salient weight channels (those multiplied by large activations) by scaling them up before INT4 rounding, achieving near-lossless 4-bit LLMs.

---

## 3. Serving Engine Breakthroughs

1. **KV Caching & PagedAttention (vLLM):**
   - Standard contiguous KV pre-allocation wastes $60\text{--}80\%$ of VRAM on internal fragmentation (`max_seq_len` reservation).
   - **PagedAttention** splits KV cache into non-contiguous fixed-size blocks (e.g., 16 tokens/block) via a virtual block table—enabling near-100% VRAM utilization and **Automatic Prefix Caching** (multiple users sharing a 4K-token system prompt share the exact same physical KV pages!).
2. **Continuous (Iteration-Level) Batching:**
   - Completed requests exit immediately at `<EOS>` and new requests enter on the very next decode step, boosting serving throughput $5\text{--}10\times$.
3. **Speculative Decoding (Lossless Acceleration):**
   - A tiny draft model (e.g., 0.5B) generates $\gamma = 4$ tokens autoregressively, and the 70B target model scores all $\gamma + 1 = 5$ positions in **one** parallel forward pass, using rejection sampling to guarantee the **exact** target distribution!
4. **Disaggregated Prefill / Decode:**
   - Separates compute-bound Prefill nodes from bandwidth-bound Decode nodes so long-prompt prefills never stall active streaming users' ITL!

---

## 4. Model Export, Checkpointing & Production Profiling

| Capability | PyTorch 2.x Production Stack | JAX Production Stack |
| :--- | :--- | :--- |
| **AOT Graph Export** | `torch.export.export(model, (x,))` $\to$ `ExecuTorch` (mobile/edge) / `AOTInductor` (C++ `.so` zero-Python serving!) | `jax.export.export(jit_fn)(...)` $\to$ **StableHLO** artifact for C++ / TF-Serving |
| **Checkpointing** | `torch.distributed.checkpoint` (DCP) async sharded safetensors | **Orbax** (`ocp.AsyncCheckpointer`) async multi-host GCS/S3 checkpointing |
| **Profiling** | `torch.profiler.profile` $\to$ **Perfetto / Chrome Trace** (CUDA kernel gaps, CPU dispatch stalls, NCCL wait times) | `jax.profiler.trace` $\to$ **TensorBoard XProf** (TPU MXU utilization, HLO step-time breakdown) |

### Production Reliability Checklist
- **Detect Silent `NaN` / Loss Spikes:** Log global gradient norm (`grad_norm`) and activation `amax` every step; if `grad_norm > threshold` or `loss` spikes, skip the step or roll back to the last Orbax/DCP checkpoint.
- **Deterministic Regression Tests:** Pin `torch.use_deterministic_algorithms(True)` (in CI) and compare exported `AOTInductor` / `StableHLO` outputs against eager Python within `atol=1e-4`.

---

## 5. Worked Numericals & Module 08 Quiz

### Numerical 1: Concurrent Users Supported by Paged KV Cache
An 80 GB H100 holds a 70B INT4 model ($\approx 38\text{ GB}$ weights), leaving **$40\text{ GB}$** for KV Cache.
Suppose GQA ($n_{\text{kv}} = 8, d_{\text{head}} = 128, L = 80$, `bf16` = 2 bytes) uses:

$$
\text{KV per token} = 2 \times 80 \times 8 \times 128 \times 2 = 327{,}680\text{ bytes} = 320\text{ KiB/token}
$$

At average sequence length $T = 2048$ tokens: $\text{KV per request} = 2048 \times 320\text{ KiB} = 640\text{ MiB}$.
Total concurrent requests $= \frac{40 \times 1024\text{ MiB}}{640\text{ MiB}} = \mathbf{64\text{ concurrent sequences}}$!

### Question 1
Why does **Speculative Decoding** preserve the **exact** output probability distribution of the large target model while achieving $2\text{--}3\times$ speedup?
- (A) Because it uses rejection sampling on the parallel-verified draft tokens, accepting aligned tokens and resampling from $\text{norm}(\max(0, p_{\text{target}} - q_{\text{draft}}))$ on rejection.
- (B) Because it averages the draft and target logits.
- (C) Because it quantizes the target model to 1 bit.
- (D) Because it skips attention layers.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(A)**

**Step-by-Step Explanation:**
Verifying $\gamma$ draft tokens in 1 parallel forward pass costs almost the same memory-bandwidth time as decoding 1 token, and rejection sampling guarantees mathematically that every accepted/resampled token is drawn from the exact $p_{\text{target}}$ distribution!

</details>

---

### Question 2
In `torch.profiler`, you see large empty gaps between CUDA kernels on the GPU stream timeline while CPU thread 0 is busy in Python. What is the bottleneck, and how do you fix it?
- (A) GPU Tensor Cores are too slow; use `fp8`.
- (B) **CPU Python dispatch / launch overhead** (CPU-bound!); fix with `torch.compile(mode="reduce-overhead")` (CUDA Graphs) or `C++/AOTInductor` export.
- (C) HBM memory is full.
- (D) `DataLoader` has too many workers.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
Gaps between GPU kernels indicate the GPU finished its work faster than Python could enqueue the next kernel (**CPU-bound launch latency**). CUDA Graphs (`reduce-overhead`) or `AOTInductor` eliminates Python dispatch overhead.

</details>
