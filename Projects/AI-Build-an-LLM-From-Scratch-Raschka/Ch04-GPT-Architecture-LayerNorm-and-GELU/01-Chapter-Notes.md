# Chapter 4: GPT Architecture, Norms, SwiGLU & Mixture of Experts (MoE) (Deep Dive)

## 1. Beginner Intuition
In a dense Transformer, **every token** activates **100% of the FFN weights**, which account for $\sim 2/3$ of all parameters and FLOPs.
**Sparse Mixture of Experts (MoE)** replaces the single large FFN with $E$ smaller parallel expert FFNs ($E_1, \dots, E_E$) plus a lightweight **Router** that sends each token to only the top-$k$ experts (e.g. $k = 2$ out of $8$ in Mixtral, or $k = 8$ out of $256$ in DeepSeek-V3).
Result: massive knowledge capacity (**total parameters** $N_{\text{total}}$) at the inference speed of a much smaller model (**active parameters** $N_{\text{active}}$)!

---

## 2. Core Mathematics

### 2.1 Pre-Norm Residual Stream & Norms (LayerNorm vs. RMSNorm)
- **Pre-Norm:** $\mathbf{x}_{l+1} = \mathbf{x}_l + \mathcal{F}_l(\text{Norm}(\mathbf{x}_l))$ preserves an identity gradient path $\mathbf{I}$ from loss to input.
- **RMSNorm:** $\text{RMSNorm}(\mathbf{x}) = \boldsymbol{\gamma} \odot \frac{\mathbf{x}}{\sqrt{\frac{1}{d}\sum_{i=1}^d x_i^2 + \epsilon}}$ (skips mean subtraction).
- **SwiGLU FFN:** $\text{SwiGLU}(\mathbf{x}) = \big(\text{SiLU}(\mathbf{x}\mathbf{W}_1) \odot (\mathbf{x}\mathbf{W}_3)\big)\mathbf{W}_2$ with $d_{\text{ff}} = \frac{8}{3}d$ to match $8 d^2$ dense FFN params.

### 2.2 Sparse Mixture of Experts (MoE) Routing
Given token hidden state $\mathbf{x} \in \mathbb{R}^d$ and router matrix $\mathbf{W}_g \in \mathbb{R}^{d \times E}$:
1. **Router Probabilities:** $\mathbf{p}(\mathbf{x}) = \text{softmax}(\mathbf{x}\mathbf{W}_g) \in \mathbb{R}^E$.
2. **Top-$k$ Selection:** Keep indices $\mathcal{T}_k = \text{TopK}(\mathbf{p}(\mathbf{x}), k)$ and renormalize (or use sigmoid weights):
   $$g_i(\mathbf{x}) = \frac{p_i(\mathbf{x})}{\sum_{j \in \mathcal{T}_k} p_j(\mathbf{x})} \quad \text{for } i \in \mathcal{T}_k.$$
3. **MoE Output:**
   $$\mathbf{y}(\mathbf{x}) = \sum_{i \in \mathcal{T}_k} g_i(\mathbf{x}) \, E_i(\mathbf{x}).$$

### 2.3 Preventing Routing Collapse: Load Balancing
Without regularization, a router quickly collapses onto 1–2 "rich-get-richer" experts while starving the rest!
1. **Auxiliary Load-Balancing Loss (Switch Transformer / Mixtral):**
   For a batch of $T$ tokens, let $f_i$ be the fraction of tokens routed to expert $i$, and $P_i = \frac{1}{T}\sum_{t=1}^T p_i(\mathbf{x}_t)$ be the average router probability for expert $i$:
   $$\mathcal{L}_{\text{aux}} = \alpha \cdot E \sum_{i=1}^E f_i \, P_i.$$
   When uniform ($f_i = P_i = \frac{1}{E}$), $\mathcal{L}_{\text{aux}} = \alpha E \sum_{i=1}^E \frac{1}{E^2} = \alpha$ (its global minimum!).
2. **Auxiliary-Loss-Free Load Balancing (DeepSeek-V3):**
   Add a dynamic, non-differentiable bias $b_i$ *only* to the Top-$k$ selection score $s_i + b_i$ (not to the gating weight $g_i$!), decreasing $b_i$ when expert $i$ is overloaded and increasing $b_i$ when underloaded — achieving load balance with **zero** interference with the language-modeling gradient!

### 2.4 Fine-Grained + Shared Experts (DeepSeekMoE)
Instead of $E=8$ large experts with $k=2$, split into $E=64$ fine-grained experts ($1/8$ size each) + $k_s$ **always-active Shared Experts** that capture common syntax/knowledge, while routed experts specialize cleanly without duplicating shared facts!

### 2.5 Training FLOPs & Parameter Accounting
- Dense GPT-2 block: $4d^2$ (Attention) $+ 8d^2$ (FFN) $= 12d^2$.
- MoE block with $E$ experts, top-$k$ active: $N_{\text{total}} \approx 4d^2 + 8E d^2$, $N_{\text{active}} \approx 4d^2 + 8k d^2$.
- Training FLOPs scale with **active** parameters: $C_{\text{train}} \approx 6 N_{\text{active}} D$.

---

## 3. Step-by-Step "Trivial" Details Explained
1. **Why is $\mathcal{L}_{\text{aux}} = \alpha E \sum_{i=1}^E f_i P_i$ minimized when $f_i = P_i = 1/E$?**
   $f_i$ is non-differentiable (hard Top-$k$ count), while $P_i$ is differentiable! Under $\sum_i f_i = k$ (for Top-$k$, or $1$ for Top-1) and $\sum_i P_i = 1$, Cauchy-Schwarz / symmetry shows $\sum_i f_i P_i$ is minimized when both distributions are uniform ($1/E$)!
2. **Why does Mixtral 8x7B have ~46.7B total params instead of $8 \times 7\text{B} = 56\text{B}$?**
   Because **only the FFN layers** are replicated $8\times$! The token embeddings, LayerNorms, and **Attention layers are shared** across all tokens!
3. **Why does MoE need higher GPU memory (VRAM) and All-to-All communication?**
   Even though only $N_{\text{active}}$ weights run per token, **all $N_{\text{total}}$ expert weights** must sit in GPU VRAM! Across multiple GPUs (Expert Parallelism), tokens must be shuffled to the GPU holding their chosen expert and returned via `All-to-All` collectives.
