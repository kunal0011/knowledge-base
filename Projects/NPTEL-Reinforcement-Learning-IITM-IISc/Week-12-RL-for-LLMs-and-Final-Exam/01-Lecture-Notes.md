# Week 12: RL for LLMs (RLHF, DPO, GRPO) and Final Synthesis

> **Course:** Reinforcement Learning (IIT Madras / IISc NPTEL Style)  
> **Prerequisites:** [Week 10: PPO & GAE](../Week-10-Actor-Critic-GAE-TRPO-PPO/01-Lecture-Notes.md), [Week 11: Continuous Control & MCTS](../Week-11-Continuous-Control-and-MCTS/01-Lecture-Notes.md)  
> **Companion Lab:** [week12_dpo_grpo_pytorch.py](week12_dpo_grpo_pytorch.py)

---

## 1. Intuition & Motivation (101 Story)

Pre-training an LLM via next-token prediction teaches it grammar, facts, and reasoning patterns—it learns to imitate the internet. However, the internet contains helpful explanations alongside toxic rants, hallucinations, and refusal failures. To align an LLM to be **helpful, harmless, and honest**, we frame text generation as a **Reinforcement Learning** problem:
- **State $s_0$:** The user prompt $x$.
- **Trajectory / Action $y$:** The entire generated token sequence $(y_1, y_2, \dots, y_T)$ sampled autoregressively from $\pi_\theta(y \mid x) = \prod_{t=1}^T \pi_\theta(y_t \mid x, y_{<t})$.
- **Reward $r(x, y)$:** Either a learned **Reward Model** trained on human pairwise preferences (**RLHF**), or a deterministic **verifiable reward** (e.g., `+1` if a math answer or unit test passes, `0` otherwise, as in **GRPO / DeepSeek-R1**).

If we optimize $r(x, y)$ naively, the LLM engages in **reward hacking** (e.g., outputting gibberish that exploits quirks of the reward model). Therefore, LLM alignment adds a **KL penalty** keeping $\pi_\theta$ close to the reference SFT policy $\pi_{\text{ref}}$.

---

## 2. Key Idea & Geometric Interpretation

### 2.1 The Three Paradigms of LLM Alignment
1. **RLHF with PPO (InstructGPT / ChatGPT):** Train a separate Reward Model $r_\phi(x, y)$ from human comparisons $(y_w \succ y_l)$, then run PPO with a per-token KL penalty against $\pi_{\text{ref}}$. Requires **4 models in GPU memory** (Actor $\pi_\theta$, Critic $V_\psi$, Reference $\pi_{\text{ref}}$, Reward $r_\phi$).
2. **DPO (Direct Preference Optimization):** Notice that the KL-regularized RL objective has a **closed-form optimal policy** $\pi^*$. Solving for $r(x, y)$ in terms of $\pi^*$ eliminates both the Reward Model and PPO loop, turning RLHF into a simple supervised binary classification loss over pairs $(y_w, y_l)$!
3. **GRPO (Group Relative Policy Optimization):** Used for verifiable reasoning (e.g., math/code). Instead of training a heavy Value Critic $V_\psi(s)$ (which is as large as the LLM itself), sample a **group** of $G$ completions $\{y_1, \dots, y_G\}$ for the *same* prompt $x$, and use their **group-normalized reward** $A_i = \frac{r_i - \mu}{\sigma}$ as the baseline!

---

## 3. Mathematical Formulation & Complete Derivations

### 3.1 Bradley-Terry Preference Model & Reward Modeling
Given a prompt $x$ and two responses $(y_w, y_l)$ where a human prefers $y_w \succ y_l$, the **Bradley-Terry model** defines the preference probability via a latent reward $r^*(x, y)$:

$$
p^*(y_w \succ y_l \mid x) = \frac{\exp(r^*(x, y_w))}{\exp(r^*(x, y_w)) + \exp(r^*(x, y_l))} = \sigma\big(r^*(x, y_w) - r^*(x, y_l)\big)
$$

where $\sigma(z) = \frac{1}{1 + e^{-z}}$. Training a Reward Model $r_\phi(x, y)$ maximizes the log-likelihood of human preference pairs $\mathcal{D}$:

$$
\mathcal{L}_R(\phi) = -\mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}}\Big[\log \sigma\big(r_\phi(x, y_w) - r_\phi(x, y_l)\big)\Big]
$$

### 3.2 Closed-Form Optimal Policy & Complete DPO Derivation (Rafailov et al., 2023)
Consider the KL-constrained RLHF objective:

$$
\max_{\pi_\theta} \; \mathbb{E}_{x \sim \mathcal{D},\, y \sim \pi_\theta(\cdot \mid x)}\big[r(x, y)\big] - \beta \, D_{\text{KL}}\big(\pi_\theta(y \mid x) \,\|\, \pi_{\text{ref}}(y \mid x)\big)
$$

Rewrite the objective for a fixed prompt $x$:

$$
\begin{aligned}
&\max_\pi \sum_y \pi(y \mid x) r(x, y) - \beta \sum_y \pi(y \mid x) \log \frac{\pi(y \mid x)}{\pi_{\text{ref}}(y \mid x)} \\
&= -\beta \sum_y \pi(y \mid x) \log \frac{\pi(y \mid x)}{\pi_{\text{ref}}(y \mid x) \exp\big(\frac{1}{\beta} r(x, y)\big)}
\end{aligned}
$$

Define the partition function (normalizer) $Z(x) = \sum_y \pi_{\text{ref}}(y \mid x)\exp\big(\frac{1}{\beta}r(x, y)\big)$, and define the valid probability distribution:

$$
\pi^*(y \mid x) = \frac{1}{Z(x)} \pi_{\text{ref}}(y \mid x) \exp\left(\frac{1}{\beta} r(x, y)\right)
$$

Substituting $\pi_{\text{ref}} \exp(r/\beta) = Z(x)\pi^*$ back into the objective gives:

$$
-\beta \, D_{\text{KL}}\big(\pi(\cdot \mid x) \,\|\, \pi^*(\cdot \mid x)\big) + \beta \log Z(x)
$$

Since $Z(x)$ does not depend on $\pi$ and $D_{\text{KL}} \ge 0$ with equality iff $\pi = \pi^*$, **$\pi^*(y \mid x)$ is the exact global optimum!**

**Reparameterizing the Reward:** Invert the formula for $\pi^*$ to express $r(x, y)$ in terms of $\pi^*$ and $\pi_{\text{ref}}$:

$$
r(x, y) = \beta \log \frac{\pi^*(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + \beta \log Z(x)
$$

Now substitute this expression into the Bradley-Terry difference $r(x, y_w) - r(x, y_l)$. **Crucially, the intractable partition function $\beta \log Z(x)$ cancels out!**

$$
r(x, y_w) - r(x, y_l) = \beta \log \frac{\pi^*(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi^*(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}
$$

Replacing $\pi^*$ with our parameterized LLM $\pi_\theta$ yields the **DPO Loss**:

$$
\mathcal{L}_{\text{DPO}}(\theta; \pi_{\text{ref}}) = -\mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}}\left[\log \sigma\left(\beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}\right)\right]
$$

**Gradient Intuition:** Differentiating $\mathcal{L}_{\text{DPO}}$ yields:

$$
\nabla_\theta \mathcal{L}_{\text{DPO}} = -\beta \, \mathbb{E}\Big[\underbrace{\sigma\big(\hat{r}_\theta(x, y_l) - \hat{r}_\theta(x, y_w)\big)}_{\text{higher weight when model is wrong}} \Big(\nabla_\theta \log \pi_\theta(y_w \mid x) - \nabla_\theta \log \pi_\theta(y_l \mid x)\Big)\Big]
$$

where $\hat{r}_\theta(x, y) = \beta \log \frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)}$ is the **implicit reward**.

### 3.3 Group Relative Policy Optimization (GRPO, Shao et al., 2024)
For each prompt $x$, sample $G$ completions $\{o_1, o_2, \dots, o_G\} \sim \pi_{\theta_{\text{old}}}(\cdot \mid x)$ and score each with a reward function $\{r_1, \dots, r_G\}$. Compute the **group-relative advantage** (shared by all tokens $t$ in completion $o_i$):

$$
\hat{A}_{i, t} = \frac{r_i - \text{mean}(\{r_1, \dots, r_G\})}{\text{std}(\{r_1, \dots, r_G\}) + \varepsilon_{\text{std}}}
$$

GRPO optimizes a PPO-clipped objective over the group, adding an **unbiased KL penalty** directly in the loss (using Schulman's $k_3$ estimator, which is always non-negative):

$$
J_{\text{GRPO}}(\theta) = \mathbb{E}_{x, \{o_i\}}\left[\frac{1}{G}\sum_{i=1}^G \frac{1}{|o_i|}\sum_{t=1}^{|o_i|} \left(\min\Big(r_{i,t}(\theta)\hat{A}_{i,t},\; \text{clip}\big(r_{i,t}(\theta), 1-\epsilon, 1+\epsilon\big)\hat{A}_{i,t}\Big) - \beta \, \mathbb{D}_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}})\right)\right]
$$

where the non-negative KL estimator is:

$$
\mathbb{D}_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}}) = \frac{\pi_{\text{ref}}(o_{i,t} \mid x, o_{i,<t})}{\pi_\theta(o_{i,t} \mid x, o_{i,<t})} - \log \frac{\pi_{\text{ref}}(o_{i,t} \mid x, o_{i,<t})}{\pi_\theta(o_{i,t} \mid x, o_{i,<t})} - 1 \ge 0
$$

(By Jensen's / elementary inequality $e^u - u - 1 \ge 0$, this estimator has much lower variance than $-\log(\pi_{\text{ref}}/\pi_\theta)$ and is guaranteed $\ge 0$ at every token!)

---

## 4. Research Context & Landmark Papers

| Paper | Authors & Year | Key Contribution |
| :--- | :--- | :--- |
| **InstructGPT** | Ouyang et al. (2022) | Scaled 3-stage RLHF (SFT $\to$ Reward Model $\to$ PPO) to align GPT-3. |
| **DPO** | Rafailov et al. (2023) | Eliminated explicit Reward Model & PPO via Bradley-Terry + closed-form $\pi^*$. |
| **GRPO / DeepSeekMath** | Shao et al. (2024) | Dropped the PPO Critic using group-normalized rewards; powered DeepSeek-R1. |

---

## 5. Worked Numericals

### Numerical 1: DPO Loss & Implicit Rewards
Suppose $\beta = 0.1$, and for a prompt $x$:
- $\log \pi_\theta(y_w \mid x) = -12.0$, $\log \pi_{\text{ref}}(y_w \mid x) = -15.0$
- $\log \pi_\theta(y_l \mid x) = -18.0$, $\log \pi_{\text{ref}}(y_l \mid x) = -16.0$

Compute the implicit rewards $\hat{r}_w, \hat{r}_l$ and the DPO loss.

**Solution:**
1. Implicit reward for winner $y_w$:

$$
\hat{r}_w = \beta\big(\log \pi_\theta(y_w \mid x) - \log \pi_{\text{ref}}(y_w \mid x)\big) = 0.1(-12.0 - (-15.0)) = 0.1(3.0) = +0.30
$$

2. Implicit reward for loser $y_l$:

$$
\hat{r}_l = 0.1(-18.0 - (-16.0)) = 0.1(-2.0) = -0.20
$$

3. Margin: $\hat{r}_w - \hat{r}_l = 0.30 - (-0.20) = 0.50$.
4. DPO Loss:

$$
\mathcal{L}_{\text{DPO}} = -\ln \sigma(0.50) = \ln(1 + e^{-0.50}) \approx \ln(1 + 0.6065) = \ln(1.6065) \approx 0.4741
$$

### Numerical 2: GRPO Group Advantages
For a math prompt $x$, we sample $G = 4$ completions receiving verifiable rewards $r = [1.0, 0.0, 1.0, 0.0]$. Compute the GRPO advantage $\hat{A}_i$ for each completion (ignoring $\varepsilon_{\text{std}}$).

**Solution:**
1. Group mean: $\mu = \frac{1 + 0 + 1 + 0}{4} = 0.5$.
2. Group standard deviation: $\sigma = \sqrt{\frac{(0.5)^2 + (-0.5)^2 + (0.5)^2 + (-0.5)^2}{4}} = \sqrt{0.25} = 0.5$.
3. Normalized advantages:
   - Correct completions ($r_i = 1.0$): $\hat{A}_i = \frac{1.0 - 0.5}{0.5} = +1.0$
   - Incorrect completions ($r_i = 0.0$): $\hat{A}_i = \frac{0.0 - 0.5}{0.5} = -1.0$

---

### Numerical 3: Bradley-Terry Reward Model Loss

A Reward Model scores winning completion $r_\phi(x, y_w) = 2.5$ and losing completion $r_\phi(x, y_l) = 1.5$. Compute the preference probability $p(y_w \succ y_l)$ and $\mathcal{L}_R(\phi) = -\ln \sigma(r_w - r_l)$.

**Solution:**
1. Margin: $\Delta r = 2.5 - 1.5 = 1.0$.
2. Preference prob: $\sigma(1.0) = \frac{1}{1 + e^{-1}} \approx \mathbf{0.7311}$.
3. Loss: $\mathcal{L}_R = -\ln(0.7311) = \ln(1 + e^{-1}) \approx \mathbf{0.3133}$.

### Numerical 4: Schulman $k_3$ KL Estimator Check

At token $t$, $\pi_\theta(o_t \mid x, o_{<t}) = 0.4$ and $\pi_{\text{ref}}(o_t \mid x, o_{<t}) = 0.2$. Compute the $k_3$ KL estimator $\frac{\pi_{\text{ref}}}{\pi_\theta} - \ln\frac{\pi_{\text{ref}}}{\pi_\theta} - 1$.

**Solution:**
Ratio $r = \frac{0.2}{0.4} = 0.5$.

$$
\mathbb{D}_{\text{KL}} = 0.5 - \ln(0.5) - 1 = 0.5 - (-0.6931) - 1 = \mathbf{0.1931 \ge 0}
$$

---

## 6. Common Pitfalls & Summary Checklist

- **Pitfall 1 — Sum vs. Mean of Log-Probs in DPO:** The exact sequence log-probability $\log \pi_\theta(y \mid x)$ is the **sum** of token log-probabilities over the response tokens (excluding prompt tokens!). Averaging over length breaks the Bradley-Terry equivalence and biases toward shorter responses.
- **Pitfall 2 — Zero Variance Group in GRPO:** If all $G$ completions for a prompt are correct ($r_i = 1$) or all are wrong ($r_i = 0$), $\sigma = 0$, so $\hat{A}_i = 0$ (no gradient signal from that prompt).
- **Pitfall 3 — Course-Wide Synthesis:** Across Weeks 01–12, every RL algorithm balances **exploration vs. exploitation**, **bias vs. variance** (TD vs. MC / GAE), and **step-size stability** (target networks, clipping, KL regularization).

**Checklist:**
- [ ] Derive DPO from the KL-constrained RLHF objective and show how $Z(x)$ cancels.
- [ ] Explain why GRPO eliminates the Critic model and how $k_3$ KL estimation guarantees $\mathbb{D}_{\text{KL}} \ge 0$.
- [ ] Run [week12_dpo_grpo_pytorch.py](week12_dpo_grpo_pytorch.py) to verify DPO and GRPO implementations.
