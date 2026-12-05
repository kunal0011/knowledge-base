# Chapters 6–7: Fine-Tuning, LoRA / QLoRA & DPO Alignment (Deep Dive)

## 1. Beginner Intuition
Pretraining builds a raw text predictor; **post-training** turns it into a safe, instruction-following assistant:
1. **Classification SFT (Ch 6):** Attach a linear head to the **last token**'s hidden state (since causal attention aggregates the entire prefix into the final token!) and fine-tune.
2. **Instruction SFT (Ch 7):** Train on `(System + User Prompt) -> Assistant Response` with **prompt loss masking** (`ignore_index=-100`).
3. **Parameter-Efficient Fine-Tuning (LoRA / QLoRA):** Freeze the $16$-bit (or $4$-bit NormalFloat) base weights and train tiny rank-$r$ adapters, cutting optimizer memory by $>10\times$.
4. **Direct Preference Optimization (DPO):** Align directly on human preference pairs $(x, y_w, y_l)$ without training a separate reward model or running unstable PPO!

## 2. Core Mathematics

### 2.1 Why Last-Token Pooling Works in Causal Classification (Ch 6)
In a causal Transformer, token $1$ cannot see token $T$, whereas token $T$ (the final token) attends to **all** tokens $1 \dots T$. Thus $\mathbf{h}_T^{(L)} \in \mathbb{R}^d$ is the unique hidden state summarizing the entire input sequence!

### 2.2 QLoRA Memory Breakdown
For a $70\text{B}$ model in full `bf16` AdamW:
- Weights ($140\text{ GB}$) + Gradients ($140\text{ GB}$) + Adam FP32 states ($560\text{ GB}$: `m`, `v`, master FP32 copy) $\approx 840\text{ GB}$!
With **QLoRA**:
- Base weights in **4-bit NF4** ($\sim 35\text{ GB}$), frozen (`requires_grad=False`, so **zero** base gradients and **zero** base Adam states!).
- Only $\sim 0.5\%$ LoRA params ($350\text{M}$) have gradients and Adam states ($\sim 3\text{ GB}$), fitting on a single $48\text{ GB}$–$80\text{ GB}$ GPU!

### 2.3 DoRA (Weight-Decomposed Low-Rank Adaptation — Raschka Blog)
Raschka highlights **DoRA** (Liu et al., 2024) as an improvement over standard LoRA that closes the gap with full fine-tuning. Decompose any weight matrix $\mathbf{W} \in \mathbb{R}^{d \times k}$ into column-wise **magnitude** $\mathbf{m} \in \mathbb{R}^{1 \times k}$ and **direction** $\mathbf{V}$:
$$\mathbf{W}' = \mathbf{m} \odot \frac{\mathbf{W}_0 + \frac{\alpha}{r}\mathbf{B}\mathbf{A}}{\|\mathbf{W}_0 + \frac{\alpha}{r}\mathbf{B}\mathbf{A}\|_c},$$
where $\|\cdot\|_c$ is the column-wise L2 norm. Standard LoRA couples magnitude and direction updates together; DoRA lets the model tune magnitude $\mathbf{m}$ independently while applying low-rank updates strictly to direction!

### 2.4 DPO Gradient Derivation (Why It Works!)
Let $u = \beta \big(\ln \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \ln \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}\big) = \hat{r}_\theta(x, y_w) - \hat{r}_\theta(x, y_l)$, and $\mathcal{L}_{\text{DPO}} = -\ln \sigma(u)$.
Using $\frac{d}{du}(-\ln \sigma(u)) = -(1 - \sigma(u)) = -\sigma(-u)$:
$$\nabla_\theta \mathcal{L}_{\text{DPO}} = -\beta \, \underbrace{\sigma\big(\hat{r}_\theta(x, y_l) - \hat{r}_\theta(x, y_w)\big)}_{\text{higher weight when model is wrong!}} \Big[\nabla_\theta \ln \pi_\theta(y_w \mid x) - \nabla_\theta \ln \pi_\theta(y_l \mid x)\Big].$$
Look at that: DPO **increases** the log-prob of $y_w$, **decreases** the log-prob of $y_l$, and **weights** each example by how badly the implicit reward model currently misranks $y_l$ over $y_w$!

---

## 3. Step-by-Step "Trivial" Details Explained
1. **In Instruction SFT, why shift targets by 1 AND mask prompt tokens?**
   At position $t$, the model predicts token $t+1$. If prompt ends at index $P-1$, position $P-1$ predicts the *first response token* $t_P$! So we keep `targets[P-1:]` unmasked and set `targets[:P-1] = -100` (plus any `<pad>` tokens after the first `<eos>`).
2. **Why does DPO need a frozen reference copy $\pi_{\text{ref}}$?**
   Without $\pi_{\text{ref}}$, pushing down $\ln \pi_\theta(y_l \mid x)$ can collapse the model's general language fluency (it pushes probability mass onto gibberish!). Dividing by $\pi_{\text{ref}}$ anchors the policy via an implicit KL constraint.
3. **Why does LoRA scale by $\frac{\alpha}{r}$?**
   When tuning rank $r$ (e.g. $r=8 \to r=32$), keeping $\alpha$ fixed and dividing by $r$ keeps the magnitude of $\Delta \mathbf{W}\mathbf{x}$ roughly invariant to $r$, so you don't have to re-tune the learning rate every time you change $r$!
