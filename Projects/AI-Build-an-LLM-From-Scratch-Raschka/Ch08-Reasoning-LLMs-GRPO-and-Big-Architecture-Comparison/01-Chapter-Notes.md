# Chapter 8: Reasoning LLMs, GRPO, RLVR & The Big LLM Architecture Comparison
*(Inspired by Sebastian Raschka's **Build a Reasoning Model (From Scratch)** & **Ahead of AI** blog: "The Big LLM Architecture Comparison" & "Understanding Reasoning LLMs")*

## 1. Beginner Intuition
Standard LLMs scale by increasing training compute (**pretraining scaling**). **Reasoning LLMs** (OpenAI o1/o3, DeepSeek-R1, Qwen3-Thinking) unlock a second axis: **inference-time compute scaling** — spending extra tokens inside `<think>...</think>` to plan, verify, backtrack, and self-correct before emitting the final answer.

At the same time, Raschka's *Big LLM Architecture Comparison* across modern open-weight models (**DeepSeek-V3/R1, Llama 4, Gemma 3, Qwen3, OLMo 2**) shows how the classic GPT-2 block has evolved into specialized high-efficiency recipes.

---

## 2. The Big LLM Architecture Comparison (Raschka, *Ahead of AI*)

| Architectural Component | Classic GPT-2 | Modern Open-Weight Recipes (Llama 4, DeepSeek-V3, Gemma 3, Qwen3, OLMo 2) | Why It Changed |
|---|---|---|---|
| **Norm Placement** | Pre-LN (LayerNorm) | **RMSNorm** + **QK-Norm** (OLMo 2, Gemma 3, Qwen3) & **Post-Norm inside residual** (OLMo 2 / Gemma 3 sandwich) | QK-Norm normalizes $\mathbf{Q}, \mathbf{K}$ before dot-product to prevent attention logit spikes! |
| **Attention** | MHA | **GQA** (Llama 4, Qwen3, Gemma 3), **MLA** (DeepSeek-V3), **Sliding Window 5:1 interleaving** (Gemma 3), **DSA** (DeepSeek-V3.2) | Slashes KV-cache memory & long-context $O(T^2)$ bottleneck |
| **FFN / Sparsity** | Dense GELU | **SwiGLU** (dense) or **Sparse MoE** with Shared + Fine-Grained Experts (DeepSeek-V3, Llama 4 Maverick/Scout) | Decouples model knowledge ($N_{\text{total}}$) from inference FLOPs ($N_{\text{active}}$) |
| **Training Objective** | Next-token (NTP) | **NTP + Multi-Token Prediction (MTP)** (DeepSeek-V3 predicts $t+1, t+2$ in parallel!) | Denser training signal + free speculative-decoding draft head |

### DeepSeek Sparse Attention (DSA — DeepSeek-V3.2)
For ultra-long contexts ($128\text{k}+$), full attention is too slow even with MLA. **DSA** adds a lightweight **Lightning Indexer** (low-precision dot product) that scores all past tokens in $O(T)$ and selects only the **top-$k$** relevant tokens for full MLA attention!

---

## 3. Reasoning LLMs: 4 Ways to Scale Inference-Time Compute
In *Understanding Reasoning LLMs* and *Build a Reasoning Model (From Scratch)*, Raschka categorizes reasoning methods into four pillars:
1. **Inference-Time Scaling (No Training Needed):**
   - **Best-of-$N$ / Self-Consistency:** Sample $N$ independent CoT completions and take majority vote (or pick the highest Process Reward Model score).
   - **Controlling Reasoning Effort:** Limit thinking budget ($B_{\text{think}}$ tokens) or prompt/steer for low, medium, or high reasoning depth.
2. **Pure RL with Verifiable Rewards (RLVR — DeepSeek-R1-Zero):**
   - Use deterministic rule-based verifiers (math answer checker, unit tests for code) instead of a learned neural reward model — eliminating reward hacking!
3. **GRPO (Group Relative Policy Optimization):**
   - PPO requires a **Critic (Value) network** as large as the policy LLM itself!
   - **GRPO** drops the Critic completely: for each prompt $q$, sample a group of $G$ completions $\{o_1, \dots, o_G\}$, score them with rewards $\{r_1, \dots, r_G\}$, and compute group-normalized advantages:
     $$A_i = \frac{r_i - \text{mean}(\mathbf{r})}{\text{std}(\mathbf{r}) + \epsilon}.$$
   - Maximize the clipped surrogate objective minus a KL penalty to $\pi_{\text{ref}}$:
     $$\mathcal{J}_{\text{GRPO}}(\theta) = \mathbb{E}\!\left[\frac{1}{G}\sum_{i=1}^G \min\!\left(\frac{\pi_\theta(o_i\mid q)}{\pi_{\theta_{\text{old}}}(o_i\mid q)} A_i,\; \text{clip}(\dots) A_i\right) - \beta \, D_{\text{KL}}(\pi_\theta \,\|\, \pi_{\text{ref}})\right].$$
4. **Distillation (Reasoning Transfer):**
   - Generate high-quality verified CoT traces from a $671\text{B}$ teacher (DeepSeek-R1) and SFT a small $1.5\text{B}$–$7\text{B}$ student. Raschka highlights that **distillation beats running RL from scratch on small models**!

---

## 4. Step-by-Step "Trivial" Details Explained
1. **Why does QK-Norm stabilize large-scale LLM training?**
   In deep Transformers, the magnitudes of $\mathbf{Q}$ and $\mathbf{K}$ vectors can drift upward, causing $\mathbf{q}^\top \mathbf{k} / \sqrt{d_h}$ to grow huge ("attention entropy collapse"). Applying RMSNorm to $\mathbf{Q}$ and $\mathbf{K}$ per head bounds their norms before the dot product!
2. **Why does GRPO save ~50% GPU memory compared to PPO?**
   PPO needs 4 models in memory: Policy ($\pi_\theta$), Reference ($\pi_{\text{ref}}$), Reward ($r_\phi$), and Critic ($V_\psi$). RLVR + GRPO replaces the neural Reward model with a Python verifier AND replaces the Critic with the group mean/std baseline — cutting out two full LLM-sized networks!
3. **Why does Self-Consistency (Majority Voting) boost accuracy on reasoning tasks?**
   If a single reasoning path has probability $p > 0.5$ of reaching the right final answer (and errors are somewhat uncorrelated across diverse CoT paths), the probability that the majority of $N$ independent samples is right approaches $1.0$ exponentially fast as $N$ grows (Condorcet Jury Theorem)!
