# Module 10: Frontier Scaling Playbook & Canonical Systems Books (*How to Scale Your Model*, Huyen, Stevens)

> **Books & Playbooks:**
> - Austin et al. (Google DeepMind, 2025), *How to Scale Your Model: A Systems View of LLMs on TPUs* (JAX / SPMD Scaling Bible)
> - Eli Stevens, Luca Antiga & Thomas Viehmann, *Deep Learning with PyTorch* (Manning)
> - Grigory Sapunov, *Deep Learning with JAX* (Manning)
> - Chip Huyen, *Designing Machine Learning Systems* & *AI Engineering* (O'Reilly)
> **Companion Lab:** [lab10_scaling_comms_math.py](lab10_scaling_comms_math.py)

---

## 1. The Frontier Scaling Law of Hardware ($T_{\text{math}}$ vs. $T_{\text{comms}}$)

In *How to Scale Your Model* (Google DeepMind), every distributed training decision boils down to comparing **Compute Time** ($T_{\text{math}}$) against **Communication Time** ($T_{\text{comms}}$). Because modern accelerators overlap async collectives with MatMuls:

$$
T_{\text{step}} \approx \max\big(T_{\text{math}},\; T_{\text{comms}}\big)
$$

You achieve peak **MFU (Model FLOPs Utilization)** iff **$T_{\text{math}} \ge T_{\text{comms}}$** (communication is completely hidden behind compute!).

### 1.1 Exact Roofline Condition for Data & Tensor Parallelism
Consider a dense MLP layer with matrix $W \in \mathbb{R}^{D \times F}$ processing $B$ tokens in `bf16` (`2 bytes`):
1. **Compute Time ($T_{\text{math}}$):** $2 B D F$ FLOPs divided by chip peak FLOPs $C$ (e.g., H100 $= 989 \times 10^{12}$ FLOP/s; TPU v5p $= 459 \times 10^{12}$ FLOP/s).
2. **FSDP `AllGather` Time ($T_{\text{comms}}$):** Transfers $2 D F$ bytes over inter-chip link bandwidth $W_{\text{net}}$ (ignoring $1 - 1/N$).
3. **Compute-Bound Threshold ($T_{\text{math}} \ge T_{\text{comms}}$):**

$$
\frac{2 B D F}{C} \ge \frac{2 D F}{W_{\text{net}}} \implies B \ge \frac{C}{W_{\text{net}}} = \text{Hardware Ridge Point!}
$$

- **On H100 NVLink (900 GB/s bidirectional, 450 GB/s unidir):** $B_{\text{crit}} \approx \frac{989 \text{ TFLOP/s}}{450 \text{ GB/s}} \approx 2{,}200$ tokens (Wait: per-layer FSDP over 400 Gbps / 50 GB/s InfiniBand needs $B_{\text{per\_gpu}} \ge \frac{989 \times 10^{12}}{50 \times 10^9} \approx \mathbf{19{,}780}$ tokens per GPU to hide unsharded `AllGather`—or overlap via Tensor Parallelism!).
- **On TPU v5p ($C = 459\text{ TFLOP/s}$, ICI $\sim 450\text{ GB/s}$):** $B_{\text{crit}} \approx \mathbf{1{,}020}$ tokens (and for intra-chip MatMul vs. HBM, $\text{AI} = \frac{459}{2.76} \approx \mathbf{166}$ FLOPs/byte!).

---

## 2. Context Parallelism (Ring Attention) & MoE `AllToAll`

```mermaid
flowchart LR
    GPU0["GPU 0: Q_0, K_0, V_0"] -->|"Send K_0,V_0"| GPU1["GPU 1: Q_1, K_1, V_1"]
    GPU1 -->|"Send K_1,V_1"| GPU2["GPU 2: Q_2, K_2, V_2"]
    GPU2 -->|"Send K_2,V_2"| GPU3["GPU 3: Q_3, K_3, V_3"]
    GPU3 -->|"Send K_3,V_3"| GPU0
```

- **Context Parallelism (Ring Attention, Liu et al., 2023):** When sequence length reaches $T = 128\text{K}\text{--}1\text{M}$ tokens, even activations/KV for *one* sequence exceed 80 GB! Split $Q, K, V$ along the **sequence dimension** across $P$ GPUs, and rotate $K, V$ blocks around a ring using Online Softmax while computing local attention blocks (`T_math` hides `T_comms`!).
- **Mixture-of-Experts (MoE) `AllToAll`:** Routes each token to Top-$k$ experts across GPUs using `AllToAll`. Requires **capacity factor** / **auxiliary load-balancing loss** (or auxiliary-loss-free bias in DeepSeek-V3) so one hot expert doesn't straggle the whole cluster!

---

## 3. Popular Books Roadmap (Where to Go Deeper)

| Book | Authors | Best For |
| :--- | :--- | :--- |
| ***How to Scale Your Model*** | Austin et al. (Google DeepMind) | Exact TPU/GPU roofline math, FSDP/TP/PP/CP overlap, JAX SPMD |
| ***Deep Learning with PyTorch*** | Stevens, Antiga, Viehmann | PyTorch internals, C++ extensions, datasets, deployment |
| ***Deep Learning with JAX*** | Grigory Sapunov | Pure functional JAX, PyTrees, `vmap`/`jit`/`scan`, Flax/Optax |
| ***Designing ML Systems*** & ***AI Engineering*** | Chip Huyen | Production serving, data flywheels, evals, RAG, monitoring, SLAs |

---

## 4. Worked Numericals & Module 10 Quiz

### Numerical 1: Model FLOPs Utilization (MFU) Calculation
A 70B dense Transformer trains with batch size $2\text{M}$ tokens/step across $1{,}024$ H100 GPUs ($989\text{ TFLOP/s}$ `bf16` peak each). Each step takes $2.0$ seconds. Compute **MFU** using $6 N D$ training FLOPs.

**Solution:**
1. Total training FLOPs per step: $6 \times (70 \times 10^9) \times (2 \times 10^6) = 8.4 \times 10^{17}$ FLOPs.
2. Achieved cluster FLOP/s: $\frac{8.4 \times 10^{17}}{2.0\text{ s}} = 4.2 \times 10^{17}$ FLOP/s ($420\text{ PFLOP/s}$).
3. Theoretical peak cluster FLOP/s: $1{,}024 \times 989 \times 10^{12} \approx 1.0127 \times 10^{18}$ FLOP/s.
4. $\text{MFU} = \frac{4.2 \times 10^{17}}{1.0127 \times 10^{18}} \approx \mathbf{41.5\%}$ (healthy production MFU is $35\%\text{--}55\%$!).

### Question 1
In **Ring Attention (Context Parallelism)** over $P$ GPUs, which dimension of the input tensor `(B, T, H, d_head)` is sharded across the $P$ GPUs?
- (A) Head dimension `H`
- (B) **Sequence length dimension `T`** (each GPU holds $T / P$ tokens of $Q, K, V$ and rotates $K, V$ chunks around the ring)
- (C) Hidden head dimension `d_head`
- (D) Vocabulary size

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
Sharding along `T` splits long 128K–1M contexts across $P$ GPUs, allowing FlashAttention's Online Softmax to accumulate exact global attention as $K, V$ blocks circulate asynchronously around the ring.

</details>
