# Chapters 19–20: Foundation Models, Adaptation & Alignment (RLHF / DPO / GRPO)

| Field | Details |
|---|---|
| **Module** | [Deep Learning — Bishop & Bishop (2024)](../README.md) |
| **Book Chapters** | Chapters 19–20 |
| **Prerequisites** | [Ch 09–11 CNNs & Transformers](../Ch09-11-CNNs-and-Transformers/01-Chapter-Notes.md), [Ch 17–18 VAEs & Diffusion](../Ch17-18-VAEs-and-Diffusion-Models/01-Chapter-Notes.md) |
| **Companion Lab** | [ch19_20_llm_alignment.py](ch19_20_llm_alignment.py) |
| **Solved Numericals** | [02-Solved-Numericals.md](02-Solved-Numericals.md) |
| **Key Concepts** | Pretraining, LoRA, Bradley-Terry Reward Model, KL-Regularized RLHF, DPO, GRPO |

---

## 1. Chapter Overview & Visual Architecture

Chapters 19–20 synthesize the entire book into modern **Foundation Models**: large Transformers pretrained via next-token prediction and adapted for helpfulness and reasoning. We cover parameter-efficient adaptation (**LoRA**), pairwise preference modeling (**Bradley-Terry**), and post-training alignment (**RLHF**, **DPO**, and **GRPO**).

```mermaid
flowchart LR
    PT["Pretrained LLM (Next-Token CE)"] --> SFT["SFT / LoRA Adaptation (W0 + (alpha/r) B A)"]
    SFT --> RM["Bradley-Terry Reward Model r_phi(x, y)"]
    RM --> RLHF["KL-Regularized RLHF / GRPO"]
    SFT --> DPO["Direct Preference Optimization (DPO, No RM)"]
```

---

## 2. Beginner Intuition: From Next-Token Prediction to Helpful Assistants

Pretraining an LLM on trillions of tokens teaches it **knowledge and fluency** via next-token cross-entropy, but not **intent** (it might continue a question with another question). Post-training aligns the model in three stages:
1. **Supervised Fine-Tuning (SFT)** on curated prompt–response pairs (often using **LoRA** to adapt only low-rank matrices).
2. **Reward Modeling** from human pairwise preferences ($y_w \succ y_l$).
3. **RL / Preference Alignment (RLHF, DPO, GRPO)** that maximizes reward while staying close to the reference SFT policy via a **KL penalty**.

---

## 3. Core Mathematics & Derivations

### 3.1 Low-Rank Adaptation (LoRA)
Freeze pretrained weight $\mathbf{W}_0 \in \mathbb{R}^{d \times k}$ and learn $\Delta \mathbf{W} = \frac{\alpha}{r}\mathbf{B}\mathbf{A}$, where $\mathbf{B} \in \mathbb{R}^{d \times r}$, $\mathbf{A} \in \mathbb{R}^{r \times k}$, and $r \ll \min(d, k)$:

$$
\mathbf{h} = \mathbf{W}_0 \mathbf{x} + \frac{\alpha}{r}\mathbf{B}\mathbf{A}\mathbf{x}, \qquad \mathbf{x} \in \mathbb{R}^k,\; \mathbf{h} \in \mathbb{R}^d.
$$

Trainable parameters drop from $dk$ to $r(d + k)$.

### 3.2 Bradley-Terry Reward Model & KL-Regularized RLHF
Probability that winning response $y_w$ is preferred over losing response $y_l$ given prompt $x$:

$$
P(y_w \succ y_l \mid x) = \sigma\big(r_\phi(x, y_w) - r_\phi(x, y_l)\big).
$$

**RLHF Objective:**

$$
\max_{\pi_\theta} \;\mathbb{E}_{x}\!\left[\mathbb{E}_{y\sim\pi_\theta(\cdot\mid x)}[r_\phi(x,y)] - \beta \, D_{\text{KL}}\big(\pi_\theta(\cdot\mid x) \,\Vert\, \pi_{\text{ref}}(\cdot\mid x)\big)\right].
$$

### 3.3 Direct Preference Optimization (DPO)
Solving the KL-regularized RLHF objective in closed form yields $\pi^*(y \mid x) = \frac{1}{Z(x)} \pi_{\text{ref}}(y\mid x)\exp(r(x,y)/\beta)$, where $Z(x) = \sum_y \pi_{\text{ref}}(y\mid x)\exp(r(x,y)/\beta)$ is the prompt-dependent partition function. Substituting $r(x,y) = \beta \ln \frac{\pi^*(y\mid x)}{\pi_{\text{ref}}(y\mid x)} + \beta \ln Z(x)$ into Bradley-Terry cancels $Z(x)$ and eliminates the separate reward model:

$$
\mathcal{L}_{\text{DPO}}(\theta) = -\mathbb{E}_{(x, y_w, y_l)}\!\left[\ln \sigma\!\left(\beta \ln \frac{\pi_\theta(y_w\mid x)}{\pi_{\text{ref}}(y_w\mid x)} - \beta \ln \frac{\pi_\theta(y_l\mid x)}{\pi_{\text{ref}}(y_l\mid x)}\right)\right].
$$

### 3.4 Step-by-Step "Trivial" Details Explained
1. **Why does $Z(x)$ cancel in DPO?**
   In $r(x, y_w) - r(x, y_l)$, both terms share the *same* prompt $x$, so the partition function $\beta \ln Z(x)$ appears with $+1$ and $-1$ and cancels identically.
2. **Why initialize LoRA $\mathbf{B} = \mathbf{0}$ and $\mathbf{A} \sim \mathcal{N}(0, \sigma^2)$?**
   At step $0$ of fine-tuning, $\mathbf{B}\mathbf{A} = \mathbf{0}$, so the adapted model starts **identical** to the pretrained model $\mathbf{W}_0$, yet gradients w.r.t. $\mathbf{B}$ are nonzero because $\mathbf{A} \ne \mathbf{0}$.
3. **Why is the KL penalty $\beta D_{\text{KL}}(\pi_\theta \Vert \pi_{\text{ref}})$ essential in RLHF/GRPO?**
   Without a KL tether to $\pi_{\text{ref}}$, the policy exploits quirks in the reward model ("reward hacking"), collapsing into repetitive high-reward gibberish.

---

## 4. Algorithms, Failure Modes & Edge Cases

### Group Relative Policy Optimization (GRPO)
GRPO removes the learned critic network in PPO by sampling a group of $G$ responses $\{y_1, \dots, y_G\}$ for each prompt $x$, scoring them $\{r_1, \dots, r_G\}$, and computing normalized group-relative advantages:

$$
A_i = \frac{r_i - \text{mean}(r_1, \dots, r_G)}{\text{std}(r_1, \dots, r_G) + \epsilon}.
$$

### Common Failure Modes
- **Reward Hacking & Over-Optimization:** If $\beta$ is too small or the reward model is imperfect, $\pi_\theta$ maximizes proxy reward while true human quality degrades (Goodhart's Law).
- **DPO Likelihood Displacement:** DPO can decrease the absolute probability of *both* $y_w$ and $y_l$ as long as the margin $\ln \frac{\pi_\theta(y_w)}{\pi_{\text{ref}}(y_w)} - \ln \frac{\pi_\theta(y_l)}{\pi_{\text{ref}}(y_l)}$ increases, shifting probability mass onto out-of-distribution tokens.
- **LoRA Rank Underfitting:** Choosing $r$ too small (e.g., $r=1$) for knowledge-heavy tasks restricts capacity; applying LoRA to *all* linear layers (attention + MLP) rather than only $Q, V$ improves adaptation quality.

---

## 5. Lab & Companion Walkthrough

- **Solved Numericals ([02-Solved-Numericals.md](02-Solved-Numericals.md)):** Computes (1) LoRA parameter savings vs. full fine-tuning, (2) Bradley-Terry reward loss and DPO loss, and (3) group-relative advantage normalization (GRPO).
- **Python Verification Lab ([ch19_20_llm_alignment.py](ch19_20_llm_alignment.py)):** Verifies `LoRA params` ratio, `DPO margin` and `loss`, and `GRPO advantages` mean/std normalization.

---

## 6. Summary & Key Takeaways

- **LoRA adapts models in low-rank subspaces:** Initializing $\mathbf{B} = \mathbf{0}$ preserves the pretrained starting point while cutting trainable parameters by $>99\%$.
- **Preference alignment needs a KL tether:** Both RLHF and GRPO regularize $\pi_\theta$ toward $\pi_{\text{ref}}$ to prevent reward hacking.
- **DPO turns RL into supervised classification:** Canceling the partition function $Z(x)$ reduces KL-regularized RLHF to a binary cross-entropy loss over log-probability ratios.
- **GRPO drops the value network:** Group-level reward normalization estimates advantages directly from rollouts.

---
← [Previous: Ch 17–18 VAEs & Diffusion Models](../Ch17-18-VAEs-and-Diffusion-Models/01-Chapter-Notes.md) | [Module Index](../README.md) | End of Module
