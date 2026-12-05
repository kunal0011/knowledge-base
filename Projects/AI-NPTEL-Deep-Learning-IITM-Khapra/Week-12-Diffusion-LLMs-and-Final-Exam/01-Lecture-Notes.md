# Week 12: Diffusion Models (DDPM), Modern LLMs (LoRA, KV Cache, FlashAttention), and Final Synthesis

> **Course:** Deep Learning (IIT Madras — Prof. Mitesh Khapra NPTEL Style)  
> **Prerequisites:** [Week 10: Transformers](../Week-10-Attention-and-Transformers/01-Lecture-Notes.md), [Week 11: VAEs & GANs](../Week-11-Generative-VAEs-and-GANs/01-Lecture-Notes.md)  
> **Companion Lab:** [week12_ddpm_lora_pytorch.py](week12_ddpm_lora_pytorch.py)

---

## 1. Intuition & Motivation (101 Story)

GANs generate crisp images, but suffer from training instability and mode collapse. VAEs are stable, but often produce blurry images because a single-step Gaussian decoder struggles to capture sharp high-frequency details.
**Denoising Diffusion Probabilistic Models (DDPM — Ho et al., 2020)** take a physics-inspired approach:
- **Forward Process:** Slowly destroy a clean image $\mathbf{x}_0$ over $T = 1000$ tiny steps by adding Gaussian noise until $\mathbf{x}_T \sim \mathcal{N}(0, I)$ is pure static.
- **Reverse Process:** Train a neural network $\boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t)$ to **predict the noise** added at step $t$, and step backwards $t = T \to 0$ to sculpt pure static into a photorealistic image!

Meanwhile, on the **Large Language Model (LLM)** frontier, scaling Transformers to 70B+ parameters created two engineering bottlenecks:
1. **Inference Speed:** Autoregressive generation recomputes $K, V$ for all past tokens at every step $\to$ solved by **KV Caching**.
2. **Fine-Tuning Memory:** Updating all 70B weights requires hundreds of GBs of optimizer states $\to$ solved by **LoRA (Low-Rank Adaptation)**, freezing $W_0$ and training tiny rank-$r$ adapters $\Delta W = BA$!

---

## 2. Key Idea & Geometric Interpretation

### 2.1 Diffusion as Iterative Score Matching
Because each forward step adds tiny Gaussian noise, the reverse conditional $q(\mathbf{x}_{t-1} \mid \mathbf{x}_t, \mathbf{x}_0)$ is also **exact Gaussian**! Predicting the noise $\boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t)$ is mathematically equivalent to learning the **score function** $\nabla_{\mathbf{x}_t} \log p(\mathbf{x}_t)$, guiding noisy samples along the probability gradient back onto the data manifold.

### 2.2 LoRA: Low Intrinsic Rank of Fine-Tuning
Aghajanyan et al. (2021) and Hu et al. (2021) showed that pre-trained LLMs have a very low **intrinsic dimension**: the weight update $\Delta W \in \mathbb{R}^{d \times k}$ needed for downstream adaptation lives in a low-rank subspace ($r \ll \min(d, k)$, e.g., $r = 8$ or $16$). Factoring $\Delta W = BA$ reduces trainable parameters by $100\times\text{--}1000\times$ and **merges into $W_0$** ($W_{\text{merged}} = W_0 + \frac{\alpha}{r}BA$) for **zero inference latency**!

---

## 3. Mathematical Formulation & Complete Derivations

### 3.1 DDPM Forward Closed-Form Marginal $q(\mathbf{x}_t \mid \mathbf{x}_0)$
Define noise schedule $\beta_1, \dots, \beta_T \in (0, 1)$, and let $\alpha_t = 1 - \beta_t$ and $\bar{\alpha}_t = \prod_{s=1}^t \alpha_s$.
One forward step is:

$$
\mathbf{x}_t = \sqrt{\alpha_t}\,\mathbf{x}_{t-1} + \sqrt{1 - \alpha_t}\,\boldsymbol{\epsilon}_{t-1}, \qquad \boldsymbol{\epsilon}_{t-1} \sim \mathcal{N}(0, I)
$$

Let's unroll $\mathbf{x}_{t-1}$ one step back:

$$
\begin{aligned}
\mathbf{x}_t &= \sqrt{\alpha_t}\Big(\sqrt{\alpha_{t-1}}\,\mathbf{x}_{t-2} + \sqrt{1 - \alpha_{t-1}}\,\boldsymbol{\epsilon}_{t-2}\Big) + \sqrt{1 - \alpha_t}\,\boldsymbol{\epsilon}_{t-1} \\
&= \sqrt{\alpha_t \alpha_{t-1}}\,\mathbf{x}_{t-2} + \sqrt{\alpha_t(1 - \alpha_{t-1})}\,\boldsymbol{\epsilon}_{t-2} + \sqrt{1 - \alpha_t}\,\boldsymbol{\epsilon}_{t-1}
\end{aligned}
$$

Using the property that the sum of two independent zero-mean Gaussians $\mathcal{N}(0, \sigma_1^2 I) + \mathcal{N}(0, \sigma_2^2 I)$ is $\mathcal{N}(0, (\sigma_1^2 + \sigma_2^2) I)$:

$$
\sigma_{\text{total}}^2 = \alpha_t(1 - \alpha_{t-1}) + (1 - \alpha_t) = \alpha_t - \alpha_t \alpha_{t-1} + 1 - \alpha_t = 1 - \alpha_t \alpha_{t-1}
$$

By induction down to $t = 0$:

$$
q(\mathbf{x}_t \mid \mathbf{x}_0) = \mathcal{N}\big(\mathbf{x}_t;\; \sqrt{\bar{\alpha}_t}\,\mathbf{x}_0,\; (1 - \bar{\alpha}_t)I\big) \implies \mathbf{x}_t = \sqrt{\bar{\alpha}_t}\,\mathbf{x}_0 + \sqrt{1 - \bar{\alpha}_t}\,\boldsymbol{\epsilon}, \quad \boldsymbol{\epsilon} \sim \mathcal{N}(0, I)
$$

This closed form lets us jump directly to *any* random timestep $t \sim \text{Uniform}(\{1, \dots, T\})$ in $O(1)$ during training and optimize the **Simple DDPM Loss**:

$$
\mathcal{L}_{\text{simple}}(\theta) = \mathbb{E}_{t, \mathbf{x}_0, \boldsymbol{\epsilon}}\Big[\big\|\boldsymbol{\epsilon} - \boldsymbol{\epsilon}_\theta\big(\sqrt{\bar{\alpha}_t}\,\mathbf{x}_0 + \sqrt{1 - \bar{\alpha}_t}\,\boldsymbol{\epsilon},\; t\big)\big\|_2^2\Big]
$$

### 3.2 LoRA (Low-Rank Adaptation, Hu et al., 2021)
For a frozen pre-trained weight $W_0 \in \mathbb{R}^{d \times k}$, LoRA parameterizes the forward pass as:

$$
\mathbf{h} = W_0 \mathbf{x} + \frac{\alpha}{r} B A \mathbf{x}, \qquad B \in \mathbb{R}^{d \times r},\; A \in \mathbb{R}^{r \times k},\; r \ll \min(d, k)
$$

- **Initialization:** $A \sim \mathcal{N}(0, \sigma^2)$ and **$B = \mathbf{0}$**, so at step $0$, $\Delta W = BA = \mathbf{0}$ and the fine-tuned model starts at the **exact** pre-trained function!
- **Parameter Reduction:** Trainable params drop from $dk$ to $r(d + k)$.

### 3.3 KV Cache Memory & Arithmetic
During autoregressive decoding of token $t$, the query $\mathbf{q}_t \in \mathbb{R}^{d}$ only needs to dot-product with past keys $\mathbf{k}_1, \dots, \mathbf{k}_t$ and sum past values $\mathbf{v}_1, \dots, \mathbf{v}_t$. Caching past $K, V$ reduces per-token decoding compute from $O(t^2 d)$ to $O(t d)$!
**KV Cache Memory Formula (in bytes):**

$$
\text{KV Bytes} = 2 \times n_{\text{layers}} \times n_{\text{kv\_heads}} \times d_{\text{head}} \times T_{\text{seq}} \times B_{\text{batch}} \times \text{bytes\_per\_elem}
$$

*(Factor of $2$ is for Key + Value; **GQA — Grouped Query Attention** shares $K, V$ heads across query groups to shrink $n_{\text{kv\_heads}}$ by $4\text{--}8\times$!)*

---

## 4. Research Context & Landmark Papers

| Paper | Authors & Year | Key Contribution |
| :--- | :--- | :--- |
| **DDPM** | Ho, Jain & Abbeel (2020) | Closed-form $\mathbf{x}_t$ marginal + $\boldsymbol{\epsilon}$-prediction loss scaled diffusion to high-res images. |
| **LoRA** | Hu et al. (2021) | Low-rank adapters $BA$ ($B=0$ init) slashed LLM fine-tuning memory with zero inference overhead. |
| **FlashAttention** | Dao et al. (2022) | IO-aware SRAM tiling + online softmax cut attention HBM memory from $O(T^2)$ to $O(T)$. |

---

## 5. Worked Numericals

### Numerical 1: DDPM Closed-Form Noisy Sample
Suppose $\bar{\alpha}_t = 0.64$, clean pixel $x_0 = 1.0$, and sampled noise $\epsilon = 0.5$. Compute $x_t$ in the forward diffusion process.

**Solution:**

$$
x_t = \sqrt{\bar{\alpha}_t}\, x_0 + \sqrt{1 - \bar{\alpha}_t}\, \epsilon = \sqrt{0.64}(1.0) + \sqrt{1 - 0.64}(0.5) = 0.8(1.0) + 0.6(0.5) = 0.8 + 0.3 = 1.1
$$

### Numerical 2: LoRA Parameter Savings & KV Cache Size
1. A Linear layer has $d = 4096, k = 4096$. Compare full fine-tuning parameters vs. LoRA with rank $r = 16$.
   - Full: $4096 \times 4096 = 16,777,216$.
   - LoRA: $r(d + k) = 16(4096 + 4096) = 16 \times 8192 = 131,072$ (**$128\times$ fewer parameters!**).
2. A 32-layer Transformer has $n_{\text{kv\_heads}} = 8$, $d_{\text{head}} = 128$, FP16 (`2 bytes`), batch $B = 1$, sequence length $T = 2048$. Compute KV cache size in MB ($10^6$ or MiB $2^{20}$).
   - $\text{Bytes} = 2 \times 32 \times 8 \times 128 \times 2048 \times 1 \times 2 = 268,435,456 \text{ bytes} = \mathbf{256\text{ MiB}}$.

---

### Numerical 3: FlashAttention SRAM Tile Memory Reduction

Consider sequence length $T = 4096$, $H = 32$ heads, `bf16` (`2 bytes`), batch $B = 1$. How much HBM does the materialized $T \times T$ attention probability matrix take vs. the $O(T)$ log-sum-exp stats?

**Solution:**
- Standard $T \times T$ matrix: $1 \times 32 \times 4096^2 \times 2 \text{ bytes} = 1{,}073{,}741{,}824\text{ bytes} = \mathbf{1.0\text{ GiB}}$ per layer!
- FlashAttention $O(T)$ stats ($m, \ell$): $1 \times 32 \times 4096 \times 4 \text{ bytes} \approx \mathbf{0.5\text{ MiB}}$ ($2048\times$ less HBM!).

### Numerical 4: LoRA Weight Merging Verification

A frozen weight $W_0 = \begin{bmatrix} 1 & 0 \\ 0 & 1 \end{bmatrix}$ has LoRA rank $r = 1$, $\alpha = 2$, $B = \begin{bmatrix} 1 \\ 2 \end{bmatrix}$, $A = \begin{bmatrix} 0.5 & -0.5 \end{bmatrix}$. Compute the merged inference weight $W_{\text{merged}} = W_0 + \frac{\alpha}{r} B A$.

**Solution:**

$$
W_{\text{merged}} = \begin{bmatrix} 1 & 0 \\ 0 & 1 \end{bmatrix} + \frac{2}{1}\begin{bmatrix} 0.5 & -0.5 \\ 1.0 & -1.0 \end{bmatrix} = \begin{bmatrix} 2 & -1 \\ 2 & -1 \end{bmatrix}
$$

---

## 6. Common Pitfalls & Summary Checklist

- **Pitfall 1 — Initializing Both $A$ and $B$ to Zero in LoRA:** If both $A = \mathbf{0}$ and $B = \mathbf{0}$, then $\frac{\partial \mathcal{L}}{\partial A} = B^T \frac{\partial \mathcal{L}}{\partial \Delta W} = \mathbf{0}$ and $\frac{\partial \mathcal{L}}{\partial B} = \frac{\partial \mathcal{L}}{\partial \Delta W} A^T = \mathbf{0}$—the adapter stays stuck at zero forever! Only **one** of them ($B$) is initialized to $\mathbf{0}$.
- **Pitfall 2 — Course-Wide Synthesis:** From McCulloch-Pitts (Week 01) $\to$ Backprop (Week 03) $\to$ AdamW (Week 04) $\to$ Normalization/ResNets (Weeks 07–08) $\to$ Transformers/Diffusion/LoRA (Weeks 10–12), every breakthrough solved either **gradient flow**, **optimization curvature**, or **inductive bias/scaling**.

**Checklist:**
- [ ] Derive $q(\mathbf{x}_t \mid \mathbf{x}_0) = \mathcal{N}(\sqrt{\bar{\alpha}_t}\mathbf{x}_0, (1-\bar{\alpha}_t)I)$ by induction.
- [ ] Explain LoRA initialization ($B=0, A \sim \mathcal{N}$), merging, and compute KV cache memory.
- [ ] Run [week12_ddpm_lora_pytorch.py](week12_ddpm_lora_pytorch.py) to verify DDPM forward/reverse diffusion and LoRA adapters.
