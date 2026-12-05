# Week 12: Weekly Quiz & Final Comprehensive Exam

> **Topic:** RLHF, DPO, GRPO, and Course-Wide Synthesis (Weeks 01–12)  
> **Instructions:** Complete all 6 questions below, then review the full solutions.

---

### Question 1
In **DPO (Direct Preference Optimization)**, what happens to the intractable partition function $Z(x) = \sum_y \pi_{\text{ref}}(y \mid x)\exp\big(\frac{1}{\beta}r(x, y)\big)$ during the derivation?
- (A) It is approximated using a separate Value Critic $V_\psi(x)$.
- (B) It cancels out completely when taking the reward difference $r(x, y_w) - r(x, y_l)$ in the Bradley-Terry model.
- (C) It is estimated via Monte Carlo rollouts from $\pi_{\text{ref}}$.
- (D) It is ignored under the assumption that $\beta \to 0$.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
Solving $r(x, y) = \beta \log \frac{\pi^*(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + \beta \log Z(x)$ shows that $\beta \log Z(x)$ depends *only* on the prompt $x$, not on the completion $y$. When plugged into the Bradley-Terry preference model $\sigma(r(x, y_w) - r(x, y_l))$, both responses share the exact same prompt $x$, so $+\beta\log Z(x)$ and $-\beta\log Z(x)$ cancel identically.

</details>

---

### Question 2
How does **GRPO (Group Relative Policy Optimization)** reduce GPU memory compared to standard **PPO** for LLM alignment?
- (A) GRPO freezes the actor weights and only updates the reward model.
- (B) GRPO eliminates the learned Value Critic $V_\psi$ by estimating advantages from the mean and standard deviation of $G$ sampled completions for the same prompt.
- (C) GRPO removes the reference policy $\pi_{\text{ref}}$ entirely.
- (D) GRPO uses a 1-step tabular Q-table instead of a transformer.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
In standard PPO-RLHF, the Critic $V_\psi$ is typically initialized from the full SFT/Reward LLM (e.g., 7B or 70B parameters), doubling training memory and compute. GRPO drops $V_\psi$ completely: for each prompt $x$, it samples $G$ outputs $\{o_1, \dots, o_G\}$, scores them $\{r_1, \dots, r_G\}$, and sets $\hat{A}_{i,t} = \frac{r_i - \mu}{\sigma + \varepsilon}$.

</details>

---

### Question 3 (Numerical)
In DPO with $\beta = 0.2$, suppose for a prompt $x$:
- $\log \pi_\theta(y_w \mid x) - \log \pi_{\text{ref}}(y_w \mid x) = +2.5$
- $\log \pi_\theta(y_l \mid x) - \log \pi_{\text{ref}}(y_l \mid x) = -1.5$

Compute the DPO logit $u = \hat{r}_\theta(x, y_w) - \hat{r}_\theta(x, y_l)$ and the resulting gradient weight $\sigma(-u) = \frac{1}{1 + e^{u}}$. *(Round $\sigma(-u)$ to 3 decimal places.)*

<details>
<summary>Show Solution</summary>

**Correct Answer:** **$u = 0.8$, $\sigma(-u) \approx 0.310$**

**Step-by-Step Explanation:**
1. Compute implicit rewards:
   - $\hat{r}_w = 0.2 \times 2.5 = 0.5$
   - $\hat{r}_l = 0.2 \times (-1.5) = -0.3$
2. Compute the margin (logit):

$$
u = \hat{r}_w - \hat{r}_l = 0.5 - (-0.3) = 0.8
$$

3. Compute the gradient weight $\sigma(-u)$:

$$
\sigma(-0.8) = \frac{1}{1 + e^{0.8}} \approx \frac{1}{1 + 2.2255} = \frac{1}{3.2255} \approx 0.310
$$

</details>

---

### Question 4 (Numerical)
In GRPO, a prompt generates $G = 5$ completions with verifiable rewards $r = [1, 1, 0, 0, 0]$. Using population standard deviation $\sigma = \sqrt{\frac{1}{G}\sum (r_i - \mu)^2}$ (and $\varepsilon_{\text{std}} = 0$), compute the advantage $\hat{A}$ for a correct completion ($r_i = 1$) and an incorrect completion ($r_i = 0$). *(Round to 3 decimal places.)*

<details>
<summary>Show Solution</summary>

**Correct Answer:** **`+1.225` (correct), `-0.816` (incorrect)**

**Step-by-Step Explanation:**
1. Mean: $\mu = \frac{1+1+0+0+0}{5} = 0.4$.
2. Variance:

$$
\sigma^2 = \frac{2(1 - 0.4)^2 + 3(0 - 0.4)^2}{5} = \frac{2(0.36) + 3(0.16)}{5} = \frac{0.72 + 0.48}{5} = \frac{1.20}{5} = 0.24
$$

3. Standard deviation: $\sigma = \sqrt{0.24} \approx 0.4899$.
4. Advantages:
   - Correct ($r_i = 1$): $\frac{1 - 0.4}{0.4899} = \frac{0.6}{0.4899} \approx +1.225$
   - Incorrect ($r_i = 0$): $\frac{0 - 0.4}{0.4899} = \frac{-0.4}{0.4899} \approx -0.816$

</details>

---

### Question 5 (Synthesis — Deadly Triad & Off-Policy)
Which combination of three ingredients forms Sutton & Barto's **Deadly Triad** that can cause value estimates to diverge to infinity?
- (A) On-policy sampling, Monte Carlo returns, and tabular representations
- (B) Function approximation, bootstrapping, and off-policy training
- (C) Entropy regularization, clipping, and GAE
- (D) Replay buffers, target networks, and double Q-learning

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
As studied in Week 07, when **function approximation** (generalizing across states), **bootstrapping** (TD targets using current estimates), and **off-policy training** (updating under a distribution different from the behavior policy) are combined without stabilization, the projected Bellman operator is no longer guaranteed to be a contraction in the behavior-weighted norm, leading to potential divergence.

</details>

---

### Question 6 (Synthesis — KL Penalty Estimator)
In GRPO, why is the $k_3$ KL estimator $\frac{\pi_{\text{ref}}}{\pi_\theta} - \log \frac{\pi_{\text{ref}}}{\pi_\theta} - 1$ preferred over the naive unbiased estimator $-\log \frac{\pi_{\text{ref}}}{\pi_\theta}$?
- (A) Because $k_3$ is always $\ge 0$ for every token and has lower variance while remaining an unbiased estimator of $D_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}})$
- (B) Because $k_3$ does not require evaluating $\pi_{\text{ref}}$
- (C) Because $k_3$ can be negative, which boosts exploration
- (D) Because $k_3$ eliminates the need for clipping in PPO/GRPO

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(A)**

**Step-by-Step Explanation:**
Let $x = \frac{\pi_{\text{ref}}(a \mid s)}{\pi_\theta(a \mid s)} > 0$. Taking expectation under $a \sim \pi_\theta(\cdot \mid s)$:

$$
\mathbb{E}_{a \sim \pi_\theta}[x] = \sum_a \pi_\theta(a\mid s) \frac{\pi_{\text{ref}}(a\mid s)}{\pi_\theta(a\mid s)} = \sum_a \pi_{\text{ref}}(a\mid s) = 1
$$

Therefore $\mathbb{E}[x - 1 - \log x] = 1 - 1 - \mathbb{E}[\log(\pi_{\text{ref}}/\pi_\theta)] = D_{\text{KL}}(\pi_\theta \| \pi_\text{ref})$ (exact unbiasedness!). Moreover, by $x - 1 \ge \ln x$ for all $x > 0$, every single sample is guaranteed $\ge 0$ with significantly lower variance.

</details>
