# Chapter 8: Reasoning LLMs, GRPO, RLVR & The Big LLM Architecture Comparison

| Field | Details |
|---|---|
| **Module** | [Build an LLM From Scratch — Module Index](../README.md) |
| **Book Chapters** | *Build a Reasoning Model (From Scratch)* & *Ahead of AI* ("The Big LLM Architecture Comparison", "Understanding Reasoning LLMs") |
| **Prerequisites** | [Chapters 6–7: SFT, LoRA & DPO](../Ch06-07-FineTuning-LoRA-and-DPO-Alignment/01-Chapter-Notes.md), [Information Theory — Cover & Thomas](../../AI-Information-Theory-Cover-and-Thomas/README.md) |
| **Companion Lab** | [ch08_reasoning_grpo.py](ch08_reasoning_grpo.py) |
| **Solved Numericals** | [02-Solved-Numericals.md](02-Solved-Numericals.md) |
| **Key Concepts** | Inference-Time Scaling, Self-Consistency, RLVR, GRPO, Distillation, QK-Norm, DeepSeek Sparse Attention (DSA), Multi-Token Prediction (MTP) |

---

## 1. Chapter Overview & Visual Architecture

Beyond pretraining scaling and SFT/DPO alignment, frontier models unlock a second scaling axis: **inference-time reasoning** trained via Reinforcement Learning with Verifiable Rewards (RLVR) and Group Relative Policy Optimization (GRPO). This chapter synthesizes both Raschka's reasoning-model pillars and his *Big LLM Architecture Comparison*, leading directly into the model-by-model architectural deep dive in [Chapter 9](../Ch09-Open-Weight-Model-Architectures-Deep-Dive/01-Chapter-Notes.md).

```mermaid
flowchart LR
    Q["Prompt q"] --> SAMP["Sample G Completions {o_1 ... o_G}"]
    SAMP --> VER["Deterministic Verifier (Math / Unit Tests)"]
    VER --> REW["Rewards {r_1 ... r_G}"]
    REW --> ADV["Group Relative Advantage A_i"]
    ADV --> GRPO["GRPO Clipped Surrogate - beta KL(pi_theta, pi_ref)"]
    GRPO --> POL["Updated Reasoning Policy pi_theta"]
```

---

## 2. Beginner Intuition ("Why This Exists")

Standard LLMs scale by increasing training compute (**pretraining scaling**). **Reasoning LLMs** (OpenAI o1/o3, DeepSeek-R1, Qwen3-Thinking) unlock a second axis: **inference-time compute scaling** — spending extra tokens inside `<think>...</think>` to plan, verify, backtrack, and self-correct before emitting the final answer.

At the same time, Raschka's *Big LLM Architecture Comparison* across modern open-weight models (**DeepSeek-V3/R1, Llama 4, Gemma 3, Qwen3, OLMo 2**) shows how the classic GPT-2 block has evolved into specialized high-efficiency recipes.

---

## 3. Core Mathematics & Derivations

### 3.1 The Big LLM Architecture Comparison (Raschka, *Ahead of AI*)

| Architectural Component | Classic GPT-2 | Modern Open-Weight Recipes (Llama 4, DeepSeek-V3, Gemma 3, Qwen3, OLMo 2) | Why It Changed |
|---|---|---|---|
| **Norm Placement** | Pre-LN (LayerNorm) | **RMSNorm** + **QK-Norm** (OLMo 2, Gemma 3, Qwen3) & **Post-Norm inside residual** (OLMo 2 / Gemma 3 sandwich) | QK-Norm normalizes $\mathbf{Q}, \mathbf{K}$ before dot-product to prevent attention logit spikes! |
| **Attention** | MHA | **GQA** (Llama 4, Qwen3, Gemma 3), **MLA** (DeepSeek-V3), **Sliding Window 5:1 interleaving** (Gemma 3), **DSA** (DeepSeek-V3.2) | Slashes KV-cache memory & long-context $O(T^2)$ bottleneck |
| **FFN / Sparsity** | Dense GELU | **SwiGLU** (dense) or **Sparse MoE** with Shared + Fine-Grained Experts (DeepSeek-V3, Llama 4 Maverick/Scout) | Decouples model knowledge ($N_{\text{total}}$) from inference FLOPs ($N_{\text{active}}$) |
| **Training Objective** | Next-token (NTP) | **NTP + Multi-Token Prediction (MTP)** (DeepSeek-V3 predicts $t+1, t+2$ in parallel!) | Denser training signal + free speculative-decoding draft head |

#### DeepSeek Sparse Attention (DSA — DeepSeek-V3.2)

For ultra-long contexts ($128\text{k}+$), full attention is too slow even with MLA. **DSA** adds a lightweight **Lightning Indexer** (low-precision dot product) that scores all past tokens in $O(T)$ and selects only the **top-$k$** relevant tokens for full MLA attention!

### 3.2 Reasoning LLMs: 4 Ways to Scale Inference-Time Compute

In *Understanding Reasoning LLMs* and *Build a Reasoning Model (From Scratch)*, Raschka categorizes reasoning methods into four pillars:
1. **Inference-Time Scaling (No Training Needed):**
   - **Best-of-$N$ / Self-Consistency:** Sample $N$ independent CoT completions and take majority vote (or pick the highest Process Reward Model score).
   - **Controlling Reasoning Effort:** Limit thinking budget ($B_{\text{think}}$ tokens) or prompt/steer for low, medium, or high reasoning depth.
2. **Pure RL with Verifiable Rewards (RLVR — DeepSeek-R1-Zero):**
   - Use deterministic rule-based verifiers (math answer checker, unit tests for code) instead of a learned neural reward model — eliminating reward hacking!
3. **GRPO (Group Relative Policy Optimization):**
   - PPO requires a **Critic (Value) network** as large as the policy LLM itself!
   - **GRPO** drops the Critic completely: for each prompt $q$, sample a group of $G$ completions $\{o_1, \dots, o_G\}$, score them with rewards $\{r_1, \dots, r_G\} \in \mathbb{R}^G$, and compute group-normalized advantages:

$$
A_i = \frac{r_i - \text{mean}(\mathbf{r})}{\text{std}(\mathbf{r}) + \epsilon}.
$$

   - Maximize the clipped surrogate objective minus a KL penalty to $\pi_{\text{ref}}$:

$$
\mathcal{J}_{\text{GRPO}}(\theta) = \mathbb{E}\!\left[\frac{1}{G}\sum_{i=1}^G \min\!\left(\frac{\pi_\theta(o_i\mid q)}{\pi_{\theta_{\text{old}}}(o_i\mid q)} A_i,\; \text{clip}\!\left(\frac{\pi_\theta(o_i\mid q)}{\pi_{\theta_{\text{old}}}(o_i\mid q)}, 1-\varepsilon, 1+\varepsilon\right) A_i\right) - \beta \, D_{\text{KL}}(\pi_\theta \Vert \pi_{\text{ref}})\right].
$$

4. **Distillation (Reasoning Transfer):**
   - Generate high-quality verified CoT traces from a $671\text{B}$ teacher (DeepSeek-R1) and SFT a small $1.5\text{B}$–$7\text{B}$ student. Raschka highlights that **distillation beats running RL from scratch on small models**!

### 3.3 Step-by-Step "Trivial" Details Explained

1. **Why does QK-Norm stabilize large-scale LLM training?**
   In deep Transformers, the magnitudes of $\mathbf{Q}$ and $\mathbf{K}$ vectors can drift upward, causing $\mathbf{q}^\top \mathbf{k} / \sqrt{d_h}$ to grow huge ("attention entropy collapse"). Applying RMSNorm to $\mathbf{Q}$ and $\mathbf{K}$ per head bounds their norms before the dot product!
2. **Why does GRPO save ~50% GPU memory compared to PPO?**
   PPO needs 4 models in memory: Policy ($\pi_\theta$), Reference ($\pi_{\text{ref}}$), Reward ($r_\phi$), and Critic ($V_\psi$). RLVR + GRPO replaces the neural Reward model with a Python verifier AND replaces the Critic with the group mean/std baseline — cutting out two full LLM-sized networks!
3. **Why does Self-Consistency (Majority Voting) boost accuracy on reasoning tasks?**
   If a single reasoning path has probability $p > 0.5$ of reaching the right final answer (and errors are somewhat uncorrelated across diverse CoT paths), the probability that the majority of $N$ independent samples is right approaches $1.0$ exponentially fast as $N$ grows (Condorcet Jury Theorem)!

---

## 4. Algorithms, Failure Modes & Edge Cases

### Failure Modes & Edge Cases

- **Zero-Variance Group Collapse in GRPO:** If all $G$ sampled completions for prompt $q$ receive identical rewards (all $1$s or all $0$s), $\text{std}(\mathbf{r}) = 0$ and $A_i = 0$ for every sample, yielding zero policy gradient. Filter out trivial/impossible prompts or sample larger $G$.
- **Length-Bias Exploitation:** If rewards are purely binary correctness without formatting/length bounds, GRPO can either over-lengthen `<think>` traces or collapse into terse unverified guesses depending on the KL coefficient $\beta$.
- **Reward Hacking on Weak Verifiers:** Regex-based math verifiers can be fooled if the model outputs multiple `\boxed{...}` answers or exploits unit-test edge cases; verifiers must enforce strict output schemas.
- **Small-Model RL Plateau:** Running pure RLVR on $1.5\text{B}$–$3\text{B}$ models with weak base priors stalls quickly compared to distilling curated CoT traces from a frontier teacher.

---

## 5. Lab & Companion Walkthrough

- **Companion Python Lab ([ch08_reasoning_grpo.py](ch08_reasoning_grpo.py)):** Verifies the binomial Self-Consistency accuracy boost ($N=5, p=0.60 \to 68.26\%$), computes GRPO group-normalized advantages and clipped surrogate + KL objective, and quantifies DSA top-$k$ attention compute savings.
- **Solved Numericals ([02-Solved-Numericals.md](02-Solved-Numericals.md)):** Works through the exact binomial majority-voting sum and a $G=4$ GRPO advantage/clipping/KL calculation.

---

## 6. Summary, Key Takeaways & Navigation

- **Inference-time compute is a second scaling axis:** Self-consistency, RLVR, and `<think>` budgets convert extra test-time tokens into higher accuracy on verifiable tasks.
- **GRPO removes PPO's Critic and Reward models:** Group-relative normalization + deterministic verifiers cut RL memory roughly in half while preventing neural reward hacking.
- **Distillation wins for small models:** SFT on verified teacher CoT traces outperforms from-scratch RL on $1.5\text{B}$–$7\text{B}$ student models.

← [Previous: Ch 6–7 — Fine-Tuning, LoRA & DPO](../Ch06-07-FineTuning-LoRA-and-DPO-Alignment/01-Chapter-Notes.md) | [Module Index](../README.md) | [Next: Ch 9 — Open-Weight Model Architectures](../Ch09-Open-Weight-Model-Architectures-Deep-Dive/01-Chapter-Notes.md) →
