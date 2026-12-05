# Chapters 19–20: Foundation Models, Adaptation & Alignment (RLHF / DPO / GRPO)

## 1. Beginner Intuition: From Next-Token Prediction to Helpful Assistants
Pretraining an LLM on trillions of tokens teaches it **knowledge and fluency** via next-token cross-entropy, but not **intent** (it might continue a question with another question). Post-training aligns the model in three stages:
1. **Supervised Fine-Tuning (SFT)** on curated prompt–response pairs (often using **LoRA** to adapt only low-rank matrices).
2. **Reward Modeling** from human pairwise preferences ($y_w \succ y_l$).
3. **RL / Preference Alignment (RLHF, DPO, GRPO)** that maximizes reward while staying close to the reference SFT policy via a **KL penalty**.

## 2. Core Mathematics

### 2.1 Low-Rank Adaptation (LoRA)
Freeze pretrained weight $\mathbf{W}_0 \in \mathbb{R}^{d \times k}$ and learn $\Delta \mathbf{W} = \frac{\alpha}{r}\mathbf{B}\mathbf{A}$, where $\mathbf{B} \in \mathbb{R}^{d \times r}$, $\mathbf{A} \in \mathbb{R}^{r \times k}$, and $r \ll \min(d, k)$:
$$\mathbf{h} = \mathbf{W}_0 \mathbf{x} + \frac{\alpha}{r}\mathbf{B}\mathbf{A}\mathbf{x}.$$

### 2.2 Bradley-Terry Reward Model & KL-Regularized RLHF
Probability that winning response $y_w$ is preferred over losing response $y_l$ given prompt $x$:
$$P(y_w \succ y_l \mid x) = \sigma\big(r_\phi(x, y_w) - r_\phi(x, y_l)\big).$$
**RLHF Objective:**
$$\max_{\pi_\theta} \;\mathbb{E}_{x, y \sim \pi_\theta(\cdot\mid x)}\!\left[r_\phi(x, y) - \beta \, D_{\text{KL}}\big(\pi_\theta(\cdot\mid x) \,\|\, \pi_{\text{ref}}(\cdot\mid x)\big)\right].$$

### 2.3 Direct Preference Optimization (DPO)
Solving the KL-regularized RLHF objective in closed form yields $\pi^*(y \mid x) \propto \pi_{\text{ref}}(y\mid x)\exp(r(x,y)/\beta)$. Substituting $r(x,y) = \beta \ln \frac{\pi^*(y\mid x)}{\pi_{\text{ref}}(y\mid x)} + \beta \ln Z(x)$ into Bradley-Terry cancels $Z(x)$ and eliminates the separate reward model:
$$\mathcal{L}_{\text{DPO}}(\theta) = -\mathbb{E}_{(x, y_w, y_l)}\!\left[\ln \sigma\!\left(\beta \ln \frac{\pi_\theta(y_w\mid x)}{\pi_{\text{ref}}(y_w\mid x)} - \beta \ln \frac{\pi_\theta(y_l\mid x)}{\pi_{\text{ref}}(y_l\mid x)}\right)\right].$$

---

## 3. Step-by-Step "Trivial" Details Explained
1. **Why does $Z(x)$ cancel in DPO?**
   In $r(x, y_w) - r(x, y_l)$, both terms share the *same* prompt $x$, so the partition function $\beta \ln Z(x)$ appears with $+1$ and $-1$ and cancels identically!
2. **Why initialize LoRA $\mathbf{B} = \mathbf{0}$ and $\mathbf{A} \sim \mathcal{N}(0, \sigma^2)$?**
   At step $0$ of fine-tuning, $\mathbf{B}\mathbf{A} = \mathbf{0}$, so the adapted model starts **identical** to the pretrained model $\mathbf{W}_0$, yet gradients w.r.t. $\mathbf{B}$ are nonzero because $\mathbf{A} \ne \mathbf{0}$!
3. **Why is the KL penalty $\beta D_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}})$ essential in RLHF/GRPO?**
   Without a KL tether to $\pi_{\text{ref}}$, the policy exploits quirks in the reward model ("reward hacking"), collapsing into repetitive high-reward gibberish.
