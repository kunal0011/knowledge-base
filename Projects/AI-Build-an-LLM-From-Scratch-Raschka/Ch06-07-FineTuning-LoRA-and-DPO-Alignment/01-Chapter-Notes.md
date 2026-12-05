# Chapters 6–7: Fine-Tuning, LoRA / QLoRA & DPO Alignment (Deep Dive)

| Field | Details |
|---|---|
| **Module** | [Build an LLM From Scratch — Module Index](../README.md) |
| **Book Chapters** | Ch 6–7 (*Build a Large Language Model (From Scratch)*) & *Ahead of AI* |
| **Prerequisites** | [Chapter 5: Pretraining & Decoding](../Ch05-Pretraining-CrossEntropy-and-Decoding/01-Chapter-Notes.md), [Deep Learning — Bishop & Bishop (2024)](../../AI-Deep-Learning-Bishop-Foundations-2024/README.md) |
| **Companion Lab** | [ch06_07_sft_lora_dpo.py](ch06_07_sft_lora_dpo.py) |
| **Solved Numericals** | [02-Solved-Numericals.md](02-Solved-Numericals.md) |
| **Key Concepts** | Classification SFT, Instruction SFT, Prompt Loss Masking, LoRA, DoRA, QLoRA (NF4), Direct Preference Optimization (DPO) |

---

## 1. Chapter Overview & Visual Architecture

A pretrained base model predicts the next token from internet text, but cannot follow instructions or respect human preferences reliably. This chapter covers post-training in three stages—classification and instruction Supervised Fine-Tuning (SFT), parameter-efficient adaptation (LoRA, DoRA, QLoRA), and Direct Preference Optimization (DPO)—before moving to reasoning-focused RL in [Chapter 8](../Ch08-Reasoning-LLMs-GRPO-and-Big-Architecture-Comparison/01-Chapter-Notes.md).

```mermaid
flowchart LR
    BASE["Pretrained Base LLM"] --> SFT["Instruction SFT (Prompt Masked -100)"]
    BASE --> PEFT["PEFT: LoRA / DoRA / QLoRA (NF4)"]
    PEFT --> SFT
    SFT --> PREF["Preference Pairs (x, y_w, y_l)"]
    PREF --> DPO["DPO Loss with Frozen Reference pi_ref"]
    DPO --> ALIGN["Aligned Assistant Policy pi_theta"]
```

---

## 2. Beginner Intuition ("Why This Exists")

Pretraining builds a raw text predictor; **post-training** turns it into a safe, instruction-following assistant:
1. **Classification SFT (Ch 6):** Attach a linear head to the **last token**'s hidden state (since causal attention aggregates the entire prefix into the final token!) and fine-tune.
2. **Instruction SFT (Ch 7):** Train on `(System + User Prompt) -> Assistant Response` with **prompt loss masking** (`ignore_index=-100`).
3. **Parameter-Efficient Fine-Tuning (LoRA / QLoRA):** Freeze the $16$-bit (or $4$-bit NormalFloat) base weights and train tiny rank-$r$ adapters, cutting optimizer memory by $>10\times$.
4. **Direct Preference Optimization (DPO):** Align directly on human preference pairs $(x, y_w, y_l)$ without training a separate reward model or running unstable PPO!

---

## 3. Core Mathematics & Derivations

### 3.1 Why Last-Token Pooling Works in Causal Classification (Ch 6)

In a causal Transformer, token $1$ cannot see token $T$, whereas token $T$ (the final token) attends to **all** tokens $1 \dots T$. Thus $\mathbf{h}_T^{(L)} \in \mathbb{R}^d$ is the unique hidden state summarizing the entire input sequence, and a classification head $\mathbf{W}_{\text{cls}} \in \mathbb{R}^{d \times K}$ maps $\mathbf{h}_T^{(L)}$ to $K$ class logits!

### 3.2 QLoRA Memory Breakdown

For a $70\text{B}$ model in full `bf16` AdamW:
- Weights ($140\text{ GB}$) + Gradients ($140\text{ GB}$) + Adam FP32 states ($560\text{ GB}$: `m`, `v`, master FP32 copy) $\approx 840\text{ GB}$!
With **QLoRA**:
- Base weights in **4-bit NF4** ($\sim 35\text{ GB}$), frozen (`requires_grad=False`, so **zero** base gradients and **zero** base Adam states!).
- Only $\sim 0.5\%$ LoRA params ($350\text{M}$) have gradients and Adam states ($\sim 3\text{ GB}$), fitting on a single $48\text{ GB}$–$80\text{ GB}$ GPU!

### 3.3 LoRA & DoRA (Weight-Decomposed Low-Rank Adaptation — Raschka Blog)

In standard **LoRA**, a frozen weight $\mathbf{W}_0 \in \mathbb{R}^{d \times k}$ is augmented by low-rank matrices $\mathbf{B} \in \mathbb{R}^{d \times r}$ (zero-initialized) and $\mathbf{A} \in \mathbb{R}^{r \times k}$ ($r \ll \min(d, k)$):

$$
\mathbf{W}_{\text{merged}} = \mathbf{W}_0 + \frac{\alpha}{r}\mathbf{B}\mathbf{A}.
$$

Raschka highlights **DoRA** (Liu et al., 2024) as an improvement over standard LoRA that closes the gap with full fine-tuning. Decompose any weight matrix $\mathbf{W} \in \mathbb{R}^{d \times k}$ into column-wise **magnitude** $\mathbf{m} \in \mathbb{R}^{1 \times k}$ and **direction** $\mathbf{V}$:

$$
\mathbf{W}' = \mathbf{m} \odot \frac{\mathbf{W}_0 + \frac{\alpha}{r}\mathbf{B}\mathbf{A}}{\left\Vert \mathbf{W}_0 + \frac{\alpha}{r}\mathbf{B}\mathbf{A} \right\Vert_c},
$$

where $\Vert \cdot \Vert_c$ is the column-wise L2 norm. Standard LoRA couples magnitude and direction updates together; DoRA lets the model tune magnitude $\mathbf{m}$ independently while applying low-rank updates strictly to direction!

### 3.4 DPO Gradient Derivation (Why It Works!)

Let $u = \beta \big(\ln \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \ln \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}\big) = \hat{r}_\theta(x, y_w) - \hat{r}_\theta(x, y_l)$, and $\mathcal{L}_{\text{DPO}} = -\ln \sigma(u)$.
Using $\frac{d}{du}(-\ln \sigma(u)) = -(1 - \sigma(u)) = -\sigma(-u)$:

$$
\nabla_\theta \mathcal{L}_{\text{DPO}} = -\beta \, \underbrace{\sigma\big(\hat{r}_\theta(x, y_l) - \hat{r}_\theta(x, y_w)\big)}_{\text{higher weight when model is wrong!}} \Big[\nabla_\theta \ln \pi_\theta(y_w \mid x) - \nabla_\theta \ln \pi_\theta(y_l \mid x)\Big].
$$

Look at that: DPO **increases** the log-prob of $y_w$, **decreases** the log-prob of $y_l$, and **weights** each example by how badly the implicit reward model currently misranks $y_l$ over $y_w$!

### 3.5 Step-by-Step "Trivial" Details Explained

1. **In Instruction SFT, why shift targets by 1 AND mask prompt tokens?**
   At position $t$, the model predicts token $t+1$. If prompt ends at index $P-1$, position $P-1$ predicts the *first response token* $t_P$! So we keep `targets[P-1:]` unmasked and set `targets[:P-1] = -100` (plus any `<pad>` tokens after the first `<eos>`).
2. **Why does DPO need a frozen reference copy $\pi_{\text{ref}}$?**
   Without $\pi_{\text{ref}}$, pushing down $\ln \pi_\theta(y_l \mid x)$ can collapse the model's general language fluency (it pushes probability mass onto gibberish!). Dividing by $\pi_{\text{ref}}$ anchors the policy via an implicit KL constraint.
3. **Why does LoRA scale by $\frac{\alpha}{r}$?**
   When tuning rank $r$ (e.g. $r=8 \to r=32$), keeping $\alpha$ fixed and dividing by $r$ keeps the magnitude of $\Delta \mathbf{W}\mathbf{x}$ roughly invariant to $r$, so you don't have to re-tune the learning rate every time you change $r$!

---

## 4. Algorithms, Failure Modes & Edge Cases

### Failure Modes & Edge Cases

- **Masking the First `<eos>` Token in SFT:** If all `<eos>` tokens are masked with `-100`, the model never learns to stop generating and babbles until `max_new_tokens`. Keep the first `<eos>` unmasked and mask only subsequent `<pad>` tokens.
- **Right-Padding During Causal Classification:** If a batch of sequences is right-padded with `<pad>` and you naively take `hidden[:, -1, :]`, you pool a padding token instead of the last real token. Either left-pad or index the last non-pad position.
- **LoRA Non-Zero Initialization Bug:** Initializing both $\mathbf{A}$ and $\mathbf{B}$ randomly injects immediate noise into $\mathbf{W}_0$ at step 0; always initialize $\mathbf{B} = \mathbf{0}$ so $\Delta \mathbf{W} = \mathbf{0}$ initially.
- **DPO Likelihood Displacement:** Even with $\pi_{\text{ref}}$, overly large $\beta$ or aggressive learning rates can push down *both* $\ln \pi_\theta(y_w \mid x)$ and $\ln \pi_\theta(y_l \mid x)$ while only widening their gap; monitor $\ln \pi_\theta(y_w \mid x)$ directly.

---

## 5. Lab & Companion Walkthrough

- **Companion Python Lab ([ch06_07_sft_lora_dpo.py](ch06_07_sft_lora_dpo.py)):** Computes prompt-masked SFT cross-entropy loss (`ignore_index`), verifies LoRA rank-1 matrix merging $\mathbf{W}_{\text{merged}} = \mathbf{W}_0 + \frac{\alpha}{r}\mathbf{B}\mathbf{A}$, and calculates the DPO loss and gradient weight $\sigma(\hat{r}_l - \hat{r}_w)$.
- **Solved Numericals ([02-Solved-Numericals.md](02-Solved-Numericals.md)):** Walks through masked SFT loss averaging, explicit $2 \times 2$ LoRA weight merging, and a complete DPO loss/weight numerical example.

---

## 6. Summary, Key Takeaways & Navigation

- **Prompt masking focuses SFT capacity:** Setting prompt and post-EOS pad targets to `-100` ensures gradients optimize assistant responses without wasting capacity on user prompts.
- **LoRA/DoRA/QLoRA slash memory by $>10\times$:** Freezing 4-bit NF4 base weights while training rank-$r$ adapters (and optional DoRA magnitude vectors) fits $70\text{B}$ fine-tuning on a single GPU.
- **DPO turns preference alignment into binary classification:** Using $\pi_{\text{ref}}$ as an implicit KL anchor eliminates both the separate reward model and PPO's critic network.

← [Previous: Ch 5 — Pretraining, Scaling Laws & Decoding](../Ch05-Pretraining-CrossEntropy-and-Decoding/01-Chapter-Notes.md) | [Module Index](../README.md) | [Next: Ch 8 — Reasoning LLMs & GRPO](../Ch08-Reasoning-LLMs-GRPO-and-Big-Architecture-Comparison/01-Chapter-Notes.md) →
