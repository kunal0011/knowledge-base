# Top 100 NPTEL-Style Reinforcement Learning Question Bank (All Variations)

> **Navigation:** [Course Home](./README.md) | [Week 01](./Week-01-Foundations-and-Bandits/01-Lecture-Notes.md) | [Week 06 Mid-Sem](./Week-06-nStep-TD-Lambda-and-MidSem/02-Weekly-Quiz-and-Solutions.md) | [Week 12 Final](./Week-12-RL-for-LLMs-and-Final-Exam/02-Weekly-Quiz-and-Solutions.md)
>
> **Variations Covered:** `MCQ` (Single-Choice) · `MSQ` (Multiple-Select) · `NAT` (Numerical Answer Type) · `Assertion-Reason` · `True/False` · `PyTorch/Code Output`
> **Target Bar:** $\ge 75/100$ for NPTEL Elite + Gold Certificate readiness.

---

## Part I: Foundations & Multi-Armed Bandits (Week 1 — Q1 to Q10)

### Q1 [MCQ] — Evaluative vs. Instructive Feedback
In a $K$-armed bandit, why is reward feedback called *evaluative* rather than *instructive*?
- A) Rewards are always non-negative integers.
- B) The reward tells you how good the chosen action was, not whether it was the best possible action.
- C) Rewards are delayed until the end of an episode.
- D) The environment transitions to a new state after every pull.
<details>
<summary>Solution</summary>

**B.** Evaluative feedback depends solely on the action taken and gives no information about unchosen actions.

</details>

### Q2 [NAT] — Sample-Average Incremental Update
An arm starts at $Q_1 = 0$ and yields rewards $[3, 7, 5, 9]$ on its first 4 pulls. What is $Q_5$ using $\alpha_n = 1/n$?
<details>
<summary>Solution</summary>

**6.0.** $(3 + 7 + 5 + 9)/4 = 24/4 = 6.0$.

</details>

### Q3 [NAT] — Non-Stationary Constant Step-Size
With $Q_1 = 2.0$ and $\alpha = 0.5$, an arm yields $R_1 = 6.0, R_2 = 10.0$. Compute $Q_3$.
<details>
<summary>Solution</summary>

**7.0.** $Q_2 = 2 + 0.5(6 - 2) = 4.0$; $Q_3 = 4 + 0.5(10 - 4) = 7.0$.

</details>

### Q4 [NAT] — Exponential Recency Weight on Initial Value
For constant $\alpha = 0.2$ after $n = 3$ updates, what weight does $Q_1$ retain in $Q_4$?
<details>
<summary>Solution</summary>

**0.512.** $(1 - 0.2)^3 = 0.8^3 = 0.512$.

</details>

### Q5 [NAT] — UCB1 Arm Selection
At $t = e^3 \approx 20.08$ ($\ln t = 3$) with $c = 1$: Arm 1 has $Q = 0.85, N = 12$; Arm 2 has $Q = 0.55, N = 3$. Compute $\text{UCB}(2) - \text{UCB}(1)$.
<details>
<summary>Solution</summary>

**0.20.** $\text{UCB}(1) = 0.85 + \sqrt{3/12} = 0.85 + 0.5 = 1.35$; $\text{UCB}(2) = 0.55 + \sqrt{3/3} = 1.55$; difference $= 1.55 - 1.35 = 0.20$.

</details>

### Q6 [NAT] — Cumulative Regret
True means are $[0.9, 0.7, 0.5]$. Over 50 steps, arms are pulled $[30, 12, 8]$ times. Compute total regret $L_{50}$.
<details>
<summary>Solution</summary>

**5.6.** $0(30) + 0.2(12) + 0.4(8) = 2.4 + 3.2 = 5.6$.

</details>

### Q7 [MSQ] — Asymptotic Regret Bounds
Which algorithms achieve $O(\log T)$ asymptotic regret in stationary stochastic bandits?
- A) Constant $\epsilon$-greedy ($\epsilon = 0.1$)
- B) UCB1
- C) Thompson Sampling (Beta-Bernoulli)
- D) Pure random exploration
<details>
<summary>Solution</summary>

**B and C.** Constant $\epsilon$-greedy and pure random incur $\Omega(T)$ linear regret.

</details>

### Q8 [NAT] — Beta–Bernoulli Posterior Variance
Arm $a$ has posterior $\text{Beta}(\alpha=3, \beta=2)$. Compute its posterior mean and variance.
<details>
<summary>Solution</summary>

**Mean = 0.6, Variance = 0.04.** Mean $= 3/5 = 0.6$; Var $= \frac{3 \times 2}{5^2 \times 6} = \frac{6}{150} = 0.04$.

</details>

### Q9 [NAT] — Gradient Bandit Preference Update
2-armed bandit: $H = [0, 0]$, $\alpha = 0.4$, $\bar{R} = 2.0$. Arm 1 is picked with $R = 5.0$. Compute $H_{\text{new}}(1)$.
<details>
<summary>Solution</summary>

**0.6.** $\pi(1) = 0.5$; $H_{\text{new}}(1) = 0 + 0.4(5 - 2)(1 - 0.5) = 0.6$.

</details>

### Q10 [Assertion-Reason] — Optimistic Initial Values
**Assertion (A):** Setting $Q_1(a) = +10$ when true rewards are $\mathcal{N}(0, 1)$ drives early exploration even with $\epsilon = 0$.  
**Reason (R):** Every pull returns a reward smaller than $10$, lowering the pulled arm's estimate below untried arms.
- A) Both A and R are true, and R explains A.
- B) Both A and R are true, but R does not explain A.
- C) A is true, R is false.
- D) Both A and R are false.
<details>
<summary>Solution</summary>

**A.**

</details>

---

## Part II: Markov Decision Processes & Value Functions (Week 2 — Q11 to Q19)

### Q11 [MCQ] — The Markov Property
Which equation defines the Markov property for state $S_t$?
- A) $\mathbb{P}(S_{t+1} \mid S_t, A_t) = \mathbb{P}(S_{t+1} \mid S_t)$
- B) $\mathbb{P}(S_{t+1}, R_{t+1} \mid S_t, A_t, \dots, S_0, A_0) = \mathbb{P}(S_{t+1}, R_{t+1} \mid S_t, A_t)$
- C) $V^\pi(s) = Q^\pi(s, a)$ for all $a$
- D) $\gamma = 1$ for all continuing tasks
<details>
<summary>Solution</summary>

**B.**

</details>

### Q12 [NAT] — Finite Horizon Discounted Return
Rewards are $R_1 = 4, R_2 = -2, R_3 = 8$ with $\gamma = 0.5$. Compute $G_0$.
<details>
<summary>Solution</summary>

**5.0.** $4 + 0.5(-2) + 0.25(8) = 4 - 1 + 2 = 5.0$.

</details>

### Q13 [NAT] — Infinite Horizon Geometric Return
If $R_t = 5$ for all $t \ge 1$ and $\gamma = 0.8$, compute $G_0$.
<details>
<summary>Solution</summary>

**25.0.** $\frac{5}{1 - 0.8} = 25.0$.

</details>

### Q14 [NAT] — Value from Action-Values
In state $s$, $\pi(\cdot \mid s) = [0.2, 0.5, 0.3]$ and $Q^\pi(s, \cdot) = [10, 4, -5]$. Compute $V^\pi(s)$.
<details>
<summary>Solution</summary>

**2.5.** $0.2(10) + 0.5(4) + 0.3(-5) = 2.0 + 2.0 - 1.5 = 2.5$.

</details>

### Q15 [NAT] — Self-Loop MDP Matrix Bellman
A 1-state MDP has $P^\pi = [1.0]$, $r^\pi = [3.0]$, $\gamma = 0.7$. Compute $V^\pi(s_1)$.
<details>
<summary>Solution</summary>

**10.0.** $V = 3 / (1 - 0.7) = 10.0$.

</details>

### Q16 [NAT] — 2-State Matrix Bellman
Given $\gamma = 0.5$, $\mathbf{r}^\pi = [6, 0]^T$, $\mathbf{P}^\pi = \begin{bmatrix} 0 & 1 \\ 0 & 1 \end{bmatrix}$, compute $V^\pi(s_1)$.
<details>
<summary>Solution</summary>

**6.0.** $V(s_2) = 0 + 0.5 V(s_2) \implies V(s_2) = 0$; $V(s_1) = 6 + 0.5(0) = 6.0$.

</details>

### Q17 [MSQ] — Reward Shaping / Constant Shift
Adding a constant $c > 0$ to every reward $R_t' = R_t + c$ in an **episodic** task vs. a **continuing** task:
- A) In a continuing task ($\gamma < 1$), all state values increase by $\frac{c}{1 - \gamma}$, leaving the optimal policy unchanged.
- B) In an episodic task, adding $c > 0$ per step incentivizes the agent to delay termination.
- C) In an episodic task, adding $c < 0$ per step incentivizes reaching the terminal state faster.
- D) Adding $c$ never changes optimal policies in episodic tasks.
<details>
<summary>Solution</summary>

**A, B, and C.**

</details>

### Q18 [True/False] — Invertibility of $(\mathbf{I} - \gamma \mathbf{P}^\pi)$
True or False: For $\gamma = 1$, $(\mathbf{I} - \gamma \mathbf{P}^\pi)$ is always invertible for any finite stochastic matrix $\mathbf{P}^\pi$.
<details>
<summary>Solution</summary>

**False.** Since every row of $\mathbf{P}^\pi$ sums to 1, $\mathbf{P}^\pi \mathbf{1} = \mathbf{1}$, so $\lambda = 1$ is always an eigenvalue of $\mathbf{P}^\pi$, making $(\mathbf{I} - \mathbf{P}^\pi)$ singular!

</details>

### Q19 [PyTorch] — Matrix Bellman Solver
What does `torch.linalg.solve(torch.eye(2) - 0.5 * torch.tensor([[0.0, 1.0], [1.0, 0.0]]), torch.tensor([3.0, 3.0]))` output?
<details>
<summary>Solution</summary>

**`tensor([6., 6.])`**. $V = 3 + 0.5 V \implies V = 6.0$.

</details>

---

## Part III: Dynamic Programming & Contraction Mappings (Week 3 — Q20 to Q27)

### Q20 [MCQ] — Contraction Norm of Bellman Operators
In which norm are $\mathcal{T}^\pi$ and $\mathcal{T}^*$ guaranteed to be $\gamma$-contractions for arbitrary MDPs?
- A) $L_1$ norm
- B) $L_2$ (Euclidean) norm
- C) $L_\infty$ (Supremum) norm
- D) Frobenius norm
<details>
<summary>Solution</summary>

**C.** $\|\mathcal{T}^* U - \mathcal{T}^* V\|_\infty \le \gamma \|U - V\|_\infty$.

</details>

### Q21 [NAT] — Value Iteration Step
2-state MDP ($\gamma = 0.5$), $V_0 = [0, 0]$. In $s_1$: $a_1 \to (r=3, s_1)$, $a_2 \to (r=1, s_2)$. In $s_2$: $a_1 \to (r=6, s_1)$. Compute $V_2(s_1)$ and $V_2(s_2)$.
<details>
<summary>Solution</summary>

**$V_2(s_1) = 4.5$, $V_2(s_2) = 7.5$.** $V_1 = [3, 6]$; $V_2(s_1) = \max(3 + 0.5(3), 1 + 0.5(6)) = \max(4.5, 4.0) = 4.5$; $V_2(s_2) = 6 + 0.5(3) = 7.5$.

</details>

### Q22 [NAT] — Banach Error Bound
If $\gamma = 0.8$ and $\|V_{k+1} - V_k\|_\infty = 0.4$, what is the tightest Banach upper bound on $\|V_k - V^*\|_\infty$?
<details>
<summary>Solution</summary>

**2.0.** $\frac{0.4}{1 - 0.8} = 2.0$.

</details>

### Q23 [MSQ] — Policy Iteration vs. Value Iteration
Which statements are true?
- A) Policy Iteration alternates exact/iterative Policy Evaluation and greedy Policy Improvement.
- B) Value Iteration can be viewed as Policy Iteration with 1 sweep of Policy Evaluation per step.
- C) Policy Iteration is guaranteed to terminate in finite steps for finite MDPs.
- D) Value Iteration always requires fewer iterations than Policy Iteration.
<details>
<summary>Solution</summary>

**A, B, and C.** Policy Iteration usually takes *fewer* outer iterations (though each evaluation is heavier).

</details>

### Q24 [NAT] — Asynchronous In-Place Value Iteration
Using $V_0 = [0, 0]$ from Q21, update $s_1$ first ($V(s_1) \leftarrow 3.0$), then immediately use the *updated* $V(s_1)$ to compute $V(s_2)$. What is $V(s_2)$ after 1 Gauss–Seidel sweep?
<details>
<summary>Solution</summary>

**7.5.** $V(s_2) = 6 + 0.5(3.0) = 7.5$.

</details>

### Q25 [MCQ] — Generalized Policy Iteration (GPI)
What happens if Policy Evaluation and Policy Improvement both stabilize?
- A) $V = V^\pi$ and $\pi$ is greedy w.r.t. $V$, which implies $V = V^*$ and $\pi = \pi^*$.
- B) The agent gets stuck in a suboptimal local minimum.
- C) $\gamma$ must be $0$.
- D) The Bellman operator becomes non-linear.
<details>
<summary>Solution</summary>

**A.**

</details>

### Q26 [NAT] — DP Sweep Complexity
In a finite MDP with $|\mathcal{S}| = 100$ states and $|\mathcal{A}| = 5$ actions, how many scalar multiplications (order of $|\mathcal{S}|^2 |\mathcal{A}|$) does one full synchronous Value Iteration sweep require?
<details>
<summary>Solution</summary>

**50,000.** $100^2 \times 5 = 50{,}000$.

</details>

### Q27 [True/False] — Unique Optimal Value vs. Unique Optimal Policy
True or False: Every finite MDP ($\gamma < 1$) has a unique optimal value function $V^*$ and a unique deterministic optimal policy $\pi^*$.
<details>
<summary>Solution</summary>

**False.** $V^*$ is always unique, but $\pi^*$ need not be unique if two actions tie in $Q^*(s, a)$.

</details>

---

## Part IV: Monte Carlo Methods & Importance Sampling (Week 4 — Q28 to Q34)

### Q28 [NAT] — First-Visit vs. Every-Visit MC
Episode: $s_1 \xrightarrow{r=1} s_2 \xrightarrow{r=2} s_1 \xrightarrow{r=4} \text{Term}$ ($\gamma = 0.5$). Starting from $V(s_1) = 0$ with $\alpha = 0.5$, compute $V(s_1)$ under First-Visit MC.
<details>
<summary>Solution</summary>

**1.5.** $G_0 = 1 + 0.5(2) + 0.25(4) = 3.0$; $V(s_1) = 0 + 0.5(3.0 - 0) = 1.5$.

</details>

### Q29 [NAT] — Importance Sampling Ratio
A 3-step trajectory has $\pi(a_t \mid s_t) = [0.6, 0.8, 0.5]$ and $b(a_t \mid s_t) = [0.3, 0.4, 0.25]$. Compute $\rho_{0:2}$.
<details>
<summary>Solution</summary>

**8.0.** $(0.6/0.3) \times (0.8/0.4) \times (0.5/0.25) = 2 \times 2 \times 2 = 8.0$.

</details>

### Q30 [NAT] — Weighted Importance Sampling
Three episodes yield $(\rho, G)$ pairs: $(2, 10), (1, 4), (5, 2)$. Compute the Weighted IS estimate.
<details>
<summary>Solution</summary>

**4.25.** $\frac{2(10) + 1(4) + 5(2)}{2 + 1 + 5} = \frac{34}{8} = 4.25$.

</details>

### Q31 [MSQ] — Monte Carlo Properties
Which statements accurately describe Monte Carlo prediction?
- A) Zero bootstrapping bias.
- B) Requires knowledge of $\mathcal{P}(s'\mid s,a)$.
- C) Requires episodes to terminate.
- D) Updates can be performed mid-episode before $S_T$ is reached.
<details>
<summary>Solution</summary>

**A and C.**

</details>

### Q32 [MCQ] — Coverage Assumption in Off-Policy RL
What does the coverage assumption require for off-policy Importance Sampling?
- A) $b(a \mid s) = \pi(a \mid s)$ everywhere
- B) $\pi(a \mid s) > 0 \implies b(a \mid s) > 0$
- C) $b(a \mid s) > 0 \implies \pi(a \mid s) > 0$
- D) $\pi$ must be deterministic
<details>
<summary>Solution</summary>

**B.**

</details>

### Q33 [True/False] — Variance of Ordinary IS
True or False: Ordinary Importance Sampling is unbiased, and its variance is always finite as long as rewards are bounded.
<details>
<summary>Solution</summary>

**False.** Even with bounded rewards, products of IS ratios can cause **infinite variance**.

</details>

### Q34 [NAT] — $\epsilon$-Soft Policy Probability
In an $\epsilon$-greedy policy with $\epsilon = 0.2$ and $|\mathcal{A}| = 4$ actions, what is the probability of selecting the greedy action?
<details>
<summary>Solution</summary>

**0.85.** $(1 - \epsilon) + \frac{\epsilon}{|\mathcal{A}|} = 0.8 + \frac{0.2}{4} = 0.85$.

</details>

---

## Part V: Temporal-Difference Learning (Week 5 — Q35 to Q43)

### Q35 [NAT] — TD(0) Update
$V(A) = 10, V(B) = 6$, transition $A \xrightarrow{r=-2} B$, $\gamma = 0.5, \alpha = 0.3$. Compute $\delta$ and $V_{\text{new}}(A)$.
<details>
<summary>Solution</summary>

**$\delta = -9.0$, $V_{\text{new}}(A) = 7.3$.** $\delta = -2 + 0.5(6) - 10 = -9$; $10 + 0.3(-9) = 7.3$.

</details>

### Q36 [NAT] — Q-Learning Update
$Q(s, a) = 4.0$, $r = 2.0, \gamma = 0.9, \alpha = 0.5$, $Q(s', \cdot) = [3.0, 8.0, 5.0]$. Compute $Q_{\text{new}}(s, a)$.
<details>
<summary>Solution</summary>

**6.6.** $4.0 + 0.5(2.0 + 0.9(8.0) - 4.0) = 4.0 + 0.5(5.2) = 6.6$.

</details>

### Q37 [NAT] — SARSA Update
Using Q36's numbers, if the actual next action taken is $a' = 0$ ($Q(s', 0) = 3.0$), compute SARSA's $Q_{\text{new}}(s, a)$.
<details>
<summary>Solution</summary>

**4.35.** $4.0 + 0.5(2.0 + 0.9(3.0) - 4.0) = 4.0 + 0.5(0.7) = 4.35$.

</details>

### Q38 [NAT] — Expected SARSA Update
Using Q36's $Q(s', \cdot) = [3.0, 8.0, 5.0]$, if $\pi(\cdot \mid s') = [0.2, 0.6, 0.2]$, compute Expected SARSA's target $r + \gamma \mathbb{E}_\pi[Q(s', A')]$.
<details>
<summary>Solution</summary>

**7.76.** $\mathbb{E}[Q] = 0.2(3) + 0.6(8) + 0.2(5) = 0.6 + 4.8 + 1.0 = 6.4$; target $= 2.0 + 0.9(6.4) = 7.76$.

</details>

### Q39 [MCQ] — Cliff Walking Behavior
In Cliff Walking, why does SARSA earn higher online return than Q-Learning when $\epsilon = 0.1$?
- A) Q-Learning cannot converge in deterministic gridworlds.
- B) SARSA accounts for its own $\epsilon$-greedy exploratory steps and learns the safer path away from the cliff.
- C) Q-Learning has higher variance than Monte Carlo.
- D) SARSA uses a larger discount factor.
<details>
<summary>Solution</summary>

**B.**

</details>

### Q40 [NAT] — Double Q-Learning Update
$Q_1(s', \cdot) = [4.0, 9.0]$, $Q_2(s', \cdot) = [7.0, 2.0]$. When updating $Q_1(s, a) = 3.0$ with $r = 1.0, \gamma = 0.5, \alpha = 1.0$, compute $Q_{1,\text{new}}(s, a)$.
<details>
<summary>Solution</summary>

**2.0.** $\arg\max Q_1(s') = 1$; evaluate in $Q_2$: $Q_2(s', 1) = 2.0$; $Q_{1,\text{new}} = 1.0 + 0.5(2.0) = 2.0$.

</details>

### Q41 [MCQ] — Batch TD(0) vs. Batch MC Convergence
On a finite dataset of repeated episodes, Batch MC converges to the sample-mean minimizer, whereas Batch TD(0) converges to:
- A) Zero for all states
- B) The Certainty-Equivalence (Maximum-Likelihood MDP) estimate
- C) The worst-case minimax value
- D) The exact same values as Batch MC always
<details>
<summary>Solution</summary>

**B.**

</details>

### Q42 [True/False] — Off-Policy Q-Learning Convergence
True or False: Tabular Q-Learning converges to $Q^*$ even under an arbitrary behavior policy, provided all $(s, a)$ pairs are visited infinitely often and $\sum \alpha_t = \infty, \sum \alpha_t^2 < \infty$.
<details>
<summary>Solution</summary>

**True.**

</details>

### Q43 [MSQ] — Why Expected SARSA?
Which statements about Expected SARSA are true?
- A) It eliminates variance due to random selection of $A_{t+1}$.
- B) When $\pi$ is greedy w.r.t. $Q$, Expected SARSA reduces identically to Q-Learning.
- C) It requires Importance Sampling ratios even when $\pi = b$.
- D) It can be used both on-policy and off-policy.
<details>
<summary>Solution</summary>

**A, B, and D.**

</details>

---

## Part VI: $n$-Step Bootstrapping & $TD(\lambda)$ (Week 6 — Q44 to Q50)

### Q44 [NAT] — $n$-Step Return
Rewards $r_1 = 1, r_2 = 2, r_3 = 4$, $V(s_3) = 10$, $\gamma = 0.5$. Compute the 3-step return $G_{0:3}$.
<details>
<summary>Solution</summary>

**4.25.** $1 + 0.5(2) + 0.25(4) + 0.125(10) = 1 + 1 + 1 + 1.25 = 4.25$.

</details>

### Q45 [NAT] — $\lambda$-Return Weight Sum
In an infinite-horizon task with $\lambda = 0.7$, what is the sum of weights $(1 - \lambda)\sum_{n=1}^\infty \lambda^{n-1}$?
<details>
<summary>Solution</summary>

**1.0.** $\frac{1 - \lambda}{1 - \lambda} = 1.0$.

</details>

### Q46 [NAT] — Accumulating vs. Replacing Traces
A state $s$ is visited at $t=0$ and $t=1$, with $\gamma = 0.5, \lambda = 0.5$ ($\gamma\lambda = 0.25$). Compute $E_1(s)$ under **Accumulating** vs. **Replacing** traces.
<details>
<summary>Solution</summary>

**Accumulating = 1.25, Replacing = 1.0.** Accumulating: $0.25(1) + 1 = 1.25$; Replacing resets $E_1(s) = 1.0$.

</details>

### Q47 [MCQ] — Special Cases of $TD(\lambda)$
What do $TD(0)$ and $TD(1)$ correspond to?
- A) $TD(0)$ = 1-step TD; $TD(1)$ = Monte Carlo (offline)
- B) $TD(0)$ = Monte Carlo; $TD(1)$ = 1-step TD
- C) Both equal Value Iteration
- D) $TD(1)$ = Q-Learning
<details>
<summary>Solution</summary>

**A.**

</details>

### Q48 [NAT] — Backward-View Update
If $\delta_t = 4.0$, $\alpha = 0.25$, and $E_t(s) = 0.6$, by how much does $V(s)$ change at step $t$?
<details>
<summary>Solution</summary>

**+0.6.** $\alpha \delta_t E_t(s) = 0.25 \times 4.0 \times 0.6 = 0.6$.

</details>

### Q49 [True/False] — Online Equivalence
True or False: Accumulating-trace backward-view $TD(\lambda)$ produces identical *step-by-step* updates to forward-view $TD(\lambda)$ at every single time step $t$ during an episode.
<details>
<summary>Solution</summary>

**False.** Equivalence holds for the **total sum of updates at the end of an episode** (offline), not step-by-step online.

</details>

### Q50 [MCQ] — Dutch Traces (True Online $TD(\lambda)$)
Which trace variant achieves exact step-by-step equivalence to the truncated $\lambda$-return even *online*?
- A) Accumulating traces
- B) Replacing traces
- C) Dutch traces (van Seijen & Sutton, 2014)
- D) Zero traces
<details>
<summary>Solution</summary>

**C.**

</details>

---

## Part VII: Function Approximation & The Deadly Triad (Week 7 — Q51 to Q58)

### Q51 [NAT] — Linear Semi-Gradient TD(0) Update
$\mathbf{w} = [1, 2]^T$, $\mathbf{x}(s_1) = [2, 1]^T, \mathbf{x}(s_2) = [1, 0]^T$, $r = 5, \gamma = 0.5, \alpha = 0.1$. Compute $\mathbf{w}_{\text{new}}$.
<details>
<summary>Solution</summary>

**$[1.3, 2.15]^T$.** $\hat{v}(s_1) = 4, \hat{v}(s_2) = 1$; $\delta = 5 + 0.5(1) - 4 = 1.5$; $\Delta \mathbf{w} = 0.1(1.5)[2, 1]^T = [0.3, 0.15]^T$.

</details>

### Q52 [MCQ] — Why "Semi-Gradient"?
Why is semi-gradient TD(0) not a true gradient descent step on $\frac{1}{2}(R_{t+1} + \gamma \hat{v}(S_{t+1}, \mathbf{w}) - \hat{v}(S_t, \mathbf{w}))^2$?
- A) It drops the derivative of the target $\gamma \nabla_{\mathbf{w}} \hat{v}(S_{t+1}, \mathbf{w})$.
- B) It uses $\alpha = 1$ always.
- C) It only works for discrete actions.
- D) It requires a replay buffer.
<details>
<summary>Solution</summary>

**A.**

</details>

### Q53 [MSQ] — The Deadly Triad
Which three elements together can cause value-function divergence?
- A) Function Approximation
- B) Bootstrapping
- C) Off-Policy Learning
- D) Discount factor $\gamma < 1$
<details>
<summary>Solution</summary>

**A, B, and C.**

</details>

### Q54 [NAT] — Tsitsiklis–Van Roy Error Bound
If the best linear approximation error is $\min_{\mathbf{w}} \|\hat{v}_\mathbf{w} - V^\pi\|_\mu = 3.0$ and $\gamma = 0.6$, what is the worst-case TD fixed-point error bound $\frac{1}{\sqrt{1 - \gamma^2}} \times 3.0$?
<details>
<summary>Solution</summary>

**3.75.** $\sqrt{1 - 0.36} = 0.8$; $3.0 / 0.8 = 3.75$.

</details>

### Q55 [True/False] — Baird's Counterexample
True or False: In Baird's counterexample, all rewards are zero ($V^* = 0$ everywhere), yet linear off-policy TD(0) weights diverge to $\infty$.
<details>
<summary>Solution</summary>

**True.**

</details>

### Q56 [MCQ] — Residual Gradient vs. Semi-Gradient
Why is Residual Gradient (minimizing Bellman Residual directly) rarely used in stochastic MDPs?
- A) It requires **two independent samples** from $s$ (double-sampling problem) to get an unbiased gradient.
- B) It only works for $\gamma = 0$.
- C) It cannot use neural networks.
- D) It requires enumerating all trajectories.
<details>
<summary>Solution</summary>

**A.**

</details>

### Q57 [MCQ] — Tile Coding vs. RBFs
In linear function approximation, why is **Tile Coding** computationally faster than continuous Radial Basis Functions (RBFs)?
- A) Tile coding produces sparse binary feature vectors with a small fixed number of active `1`s.
- B) Tile coding has no hyperparameters.
- C) Tile coding guarantees zero approximation error.
- D) RBFs cannot represent 2D states.
<details>
<summary>Solution</summary>

**A.**

</details>

### Q58 [Assertion-Reason] — Emphatic / Gradient TD (GTD2 / TDC)
**Assertion (A):** Gradient TD (TDC/GTD2) converges under off-policy linear function approximation.  
**Reason (R):** It performs true stochastic gradient descent on the Mean Squared Projected Bellman Error (MSPBE) using a secondary weight vector.
- A) Both A and R are true, and R explains A.
- B) Both A and R are true, but R does not explain A.
- C) A is true, R is false.
- D) Both A and R are false.
<details>
<summary>Solution</summary>

**A.**

</details>

---

## Part VIII: Deep Q-Networks & The Rainbow Suite (Week 8 — Q59 to Q67)

### Q59 [MSQ] — DQN Core Stabilizers
Which two mechanisms were introduced in Mnih et al. (2015) to stabilize Deep Q-Learning?
- A) Experience Replay Buffer
- B) Target Network $\theta^-$
- C) PPO Clipped Surrogate
- D) Entropy Bonus
<details>
<summary>Solution</summary>

**A and B.**

</details>

### Q60 [NAT] — DQN vs. Double DQN Target
For $r = 3, \gamma = 0.8$, $Q_{\text{online}}(s') = [12, 9]$, $Q_{\text{target}}(s') = [5, 11]$. Compute `DQN_target - DDQN_target`.
<details>
<summary>Solution</summary>

**4.8.** DQN $= 3 + 0.8(11) = 11.8$; DDQN $= 3 + 0.8(5) = 7.0$; difference $= 4.8$.

</details>

### Q61 [NAT] — Dueling DQN Aggregation
Given $V(s) = 4.0$ and $A(s, \cdot) = [10, 2, 0]$, compute $Q(s, a_0)$ and $Q(s, a_1)$ using mean-subtraction.
<details>
<summary>Solution</summary>

**$Q(s, a_0) = 10.0, Q(s, a_1) = 2.0$.** $\bar{A} = 4.0$; $4 + (10 - 4) = 10$, $4 + (2 - 4) = 2$.

</details>

### Q62 [MCQ] — Why Subtract Mean Advantage in Dueling DQN?
Without subtracting $\frac{1}{|\mathcal{A}|}\sum_{a'} A(s, a')$ (or $\max A$), what problem occurs?
- A) **Identifiability**: adding $+c$ to $V(s)$ and $-c$ to $A(s, a)$ leaves $Q(s, a)$ unchanged, destabilizing learning.
- B) Softmax overflows.
- C) Replay buffer runs out of memory.
- D) Target network stops updating.
<details>
<summary>Solution</summary>

**A.**

</details>

### Q63 [NAT] — Prioritized Experience Replay (PER)
Buffer size $N = 4$, priorities $p = [9, 1, 1, 1]$, $\alpha = 1.0, \beta = 0.5$. Compute $P(0)$ and IS weight $w_0 = (N \cdot P(0))^{-\beta}$.
<details>
<summary>Solution</summary>

**$P(0) = 0.75$, $w_0 = 1/\sqrt{3} \approx 0.5774$.** $P(0) = 9/12 = 0.75$; $N \cdot P(0) = 3$; $3^{-0.5} = 0.5774$.

</details>

### Q64 [NAT] — Polyak Soft Target Update
If $\theta = 10.0, \theta^- = 2.0$, and $\tau = 0.05$, compute $\theta^-_{\text{new}} = \tau \theta + (1 - \tau)\theta^-$.
<details>
<summary>Solution</summary>

**2.4.** $0.05(10) + 0.95(2) = 0.5 + 1.9 = 2.4$.

</details>

### Q65 [MCQ] — Huber Loss vs. MSE in DQN
Why does DQN clip TD errors / use Huber (Smooth L1) loss?
- A) To prevent huge outlier TD errors from causing exploding gradients.
- B) To make Q-values strictly positive.
- C) To eliminate the need for $\gamma$.
- D) To convert off-policy to on-policy.
<details>
<summary>Solution</summary>

**A.**

</details>

### Q66 [True/False] — NoisyNets Exploration
True or False: NoisyNets replaces $\epsilon$-greedy exploration with learned parametric noise in linear layer weights, enabling state-dependent exploration.
<details>
<summary>Solution</summary>

**True.**

</details>

### Q67 [PyTorch] — Tensor Shape Check
In `DuelingQNet`, if `v` has shape `(32, 1)` and `a` has shape `(32, 4)`, what is the shape of `v + (a - a.mean(dim=-1, keepdim=True))`?
<details>
<summary>Solution</summary>

**`torch.Size([32, 4])`**. `a.mean(dim=-1, keepdim=True)` has shape `(32, 1)` and broadcasts cleanly across the 4 actions.

</details>

---

## Part IX: Policy Gradient Theorem & REINFORCE (Week 9 — Q68 to Q75)

### Q68 [MCQ] — Score Function Identity
Which identity allows Policy Gradients to differentiate through stochastic sampling without knowing $\mathcal{P}(s'\mid s,a)$?
- A) $\nabla_\theta P(\tau;\theta) = P(\tau;\theta) \nabla_\theta \log P(\tau;\theta)$
- B) $\nabla_\theta \log x = x$
- C) $\mathbb{E}[X^2] = (\mathbb{E}[X])^2$
- D) $\mathcal{T}^* V = V$
<details>
<summary>Solution</summary>

**A.**

</details>

### Q69 [NAT] — Softmax Policy Gradient
2-action logits $\theta = [0, 0]$, $\pi = [0.5, 0.5]$. Action $1$ is taken with $G_t - b = -4.0$, $\alpha = 0.2$. Compute $\theta_{\text{new}}$.
<details>
<summary>Solution</summary>

**$[+0.4, -0.4]^T$.** $\nabla \log \pi(1) = [-0.5, +0.5]^T$; $\Delta \theta = 0.2(-4.0)[-0.5, +0.5]^T = [+0.4, -0.4]^T$.

</details>

### Q70 [True/False] — Unbiased Baseline
True or False: Subtracting any **action-dependent** baseline $b(s, a)$ from $G_t$ in REINFORCE remains unbiased.
<details>
<summary>Solution</summary>

**False.** The baseline must depend **only on state $s$** (not $a$), otherwise $\mathbb{E}_a[b(s, a)\nabla_\theta \log \pi_\theta(a\mid s)] \ne 0$.

</details>

### Q71 [NAT] — Gaussian Policy Log-Prob Derivative
For a 1D Gaussian policy $\pi_\mu(a\mid s) = \mathcal{N}(\mu, \sigma^2)$, what is $\frac{\partial}{\partial \mu} \log \pi_\mu(a\mid s)$?
<details>
<summary>Solution</summary>

**$\frac{a - \mu}{\sigma^2}$.** Differentiating $-\frac{(a - \mu)^2}{2\sigma^2}$ w.r.t. $\mu$ yields $\frac{a - \mu}{\sigma^2}$.

</details>

### Q72 [MCQ] — Entropy Regularization in Policy Gradients
Why is an entropy bonus $+\beta \mathcal{H}(\pi(\cdot \mid s))$ often added to policy gradient objectives?
- A) To discourage premature collapse to a deterministic suboptimal policy and encourage exploration.
- B) To make the critic unbiased.
- C) To remove $\gamma$.
- D) To replace the replay buffer.
<details>
<summary>Solution</summary>

**A.**

</details>

### Q73 [NAT] — Shannon Entropy of Uniform Policy
What is the Shannon entropy $\mathcal{H}(\pi)$ (in nats) of a uniform policy over $|\mathcal{A}| = 4$ actions?
<details>
<summary>Solution</summary>

**$\ln 4 \approx 1.3863$ nats.** $-\sum_{i=1}^4 \frac{1}{4}\ln\frac{1}{4} = \ln 4$.

</details>

### Q74 [MSQ] — Variance Reduction in Policy Gradients
Which techniques reduce variance in REINFORCE without introducing bias?
- A) Using reward-to-go $G_t$ instead of total trajectory return $R(\tau)$
- B) Subtracting a state-value baseline $V(s_t)$
- C) Replacing $G_t$ with a 1-step bootstrapped critic $r + \gamma V(s')$
- D) Averaging gradients over larger batches of trajectories
<details>
<summary>Solution</summary>

**A, B, and D.** (C introduces bias if $V \ne V^\pi$.)

</details>

### Q75 [PyTorch] — Sign of Loss for Gradient Ascent
In PyTorch optimizers (`optimizer.step()` performs gradient **descent**), how should the REINFORCE loss be written to **maximize** expected return?
<details>
<summary>Solution</summary>

**`loss = -(log_prob * advantage).mean()`**. Minimizing `-J` maximizes `J`.

</details>

---

## Part X: Actor-Critic, GAE, TRPO & PPO (Week 10 — Q76 to Q83)

### Q76 [NAT] — GAE($\lambda$) Computation
Given $\delta = [2.0, -1.0, 4.0]$, $\gamma = 0.5, \lambda = 1.0$, compute $\hat{A}_0^{\text{GAE}}$.
<details>
<summary>Solution</summary>

**2.5.** $\hat{A}_2 = 4.0$; $\hat{A}_1 = -1 + 0.5(4) = 1.0$; $\hat{A}_0 = 2 + 0.5(1) = 2.5$.

</details>

### Q77 [MCQ] — Bias–Variance Knob in GAE
Setting $\lambda = 0$ vs. $\lambda = 1$ in GAE($\gamma, \lambda$):
- A) $\lambda = 0$ gives 1-step TD residual $\delta_t$ (low variance, higher bias); $\lambda = 1$ gives full MC advantage (zero critic bias, high variance).
- B) $\lambda = 0$ is Monte Carlo.
- C) $\lambda = 1$ has zero variance.
- D) Both are identical when $\gamma = 0.99$.
<details>
<summary>Solution</summary>

**A.**

</details>

### Q78 [NAT] — PPO-Clip Objective (Positive Advantage)
With $\epsilon = 0.2$, $r_t = 1.35$, $\hat{A}_t = 4.0$, compute $L^{\text{CLIP}}$ and state whether $\nabla_\theta L^{\text{CLIP}} = 0$.
<details>
<summary>Solution</summary>

**4.8; gradient is 0.** $\min(1.35 \times 4.0, 1.2 \times 4.0) = \min(5.4, 4.8) = 4.8$ (clipped at $1.2$, so gradient w.r.t. $\theta$ is 0).

</details>

### Q79 [NAT] — PPO-Clip Objective (Negative Advantage)
With $\epsilon = 0.2$, $r_t = 1.5$, $\hat{A}_t = -3.0$, compute $L^{\text{CLIP}}$. Is the gradient 0?
<details>
<summary>Solution</summary>

**$-4.5$; gradient is non-zero.** $\min(1.5(-3), 1.2(-3)) = \min(-4.5, -3.6) = -4.5$ (unclipped term wins, so gradient actively pushes $r_t$ back down!).

</details>

### Q80 [MCQ] — Fisher Information Matrix in TRPO/NPG
In Natural Policy Gradient / TRPO, what metric tensor defines the local KL-divergence geometry of parameter space?
- A) Identity matrix $I$
- B) Fisher Information Matrix $F = \mathbb{E}[\nabla_\theta \log \pi_\theta \nabla_\theta \log \pi_\theta^T]$
- C) Transition matrix $P^\pi$
- D) Covariance of rewards
<details>
<summary>Solution</summary>

**B.**

</details>

### Q81 [True/False] — Importance Ratio at First Epoch
True or False: On the very first minibatch gradient step of a PPO update (when $\theta = \theta_{\text{old}}$), the probability ratio $r_t(\theta)$ equals $1.0$ for all $(s_t, a_t)$.
<details>
<summary>Solution</summary>

**True.**

</details>

### Q82 [MCQ] — Why Advantage Normalization in PPO?
Why do PPO implementations normalize $\hat{A} \leftarrow \frac{\hat{A} - \mu}{\sigma + 10^{-8}}$ per minibatch?
- A) To keep policy gradient step scales invariant to reward magnitude across environments.
- B) To make $\sum_a \pi(a\mid s) = 1$.
- C) To eliminate the need for a value loss.
- D) To convert PPO to off-policy.
<details>
<summary>Solution</summary>

**A.**

</details>

### Q83 [MSQ] — TRPO vs. PPO
Which statements are true?
- A) TRPO uses a hard KL constraint solved via Conjugate Gradient + line search.
- B) PPO achieves similar monotonic stability using first-order clipped surrogates.
- C) PPO requires computing the inverse Hessian-vector product $F^{-1} g$.
- D) Both are on-policy (or near-on-policy) algorithms.
<details>
<summary>Solution</summary>

**A, B, and D.**

</details>

---

## Part XI: Continuous Control & Model-Based RL (Week 11 — Q84 to Q91)

### Q84 [MSQ] — TD3 Three Key Fixes Over DDPG
Which three techniques define TD3 (Fujimoto et al., 2018)?
- A) Clipped Double-Q Learning ($\min(Q_1, Q_2)$)
- B) Delayed Policy (and Target) Updates
- C) Target Policy Smoothing (noise on target actions)
- D) Experience Replay Removal
<details>
<summary>Solution</summary>

**A, B, and C.**

</details>

### Q85 [NAT] — SAC Soft Bellman Target
Given $r = 1.0, \gamma = 0.9, \alpha = 0.5$, $Q_1(s', \tilde{a}') = 8.0, Q_2(s', \tilde{a}') = 6.0$, $\log \pi(\tilde{a}'\mid s') = -2.0$, compute $y$.
<details>
<summary>Solution</summary>

**7.3.** $\min(8, 6) = 6.0$; $6.0 - 0.5(-2.0) = 7.0$; $y = 1.0 + 0.9(7.0) = 7.3$.

</details>

### Q86 [MCQ] — Reparameterization Trick in SAC
Why does SAC write $\tilde{a} = \tanh(\mu_\theta(s) + \sigma_\theta(s) \odot \xi)$ with $\xi \sim \mathcal{N}(0, I)$?
- A) To backpropagate gradients directly through the sampled action into $\theta$ ($\nabla_\theta Q(s, \tilde{a})$).
- B) To make actions discrete.
- C) To avoid using neural networks.
- D) To compute exact Bellman matrices.
<details>
<summary>Solution</summary>

**A.**

</details>

### Q87 [NAT] — Jacobian Correction for Tanh Squashing in SAC
When $u \sim \mathcal{N}(\mu, \sigma^2)$ is squashed by $a = \tanh(u)$, what term is subtracted from $\log p(u)$ to get $\log \pi(a)$?
<details>
<summary>Solution</summary>

**$\sum_i \log(1 - \tanh^2(u_i)) = \sum_i \log(1 - a_i^2)$.** By change of variables, $\log \pi(a) = \log p(u) - \sum_i \log(1 - \tanh^2(u_i))$.

</details>

### Q88 [NAT] — AlphaZero PUCT Score
At node $s$ with $\sum_b N(s, b) = 9$ ($\sqrt{9} = 3$), $c_{\text{puct}} = 2.0$: action $a$ has $Q = 0.5, P = 0.4, N = 3$. Compute $\text{PUCT}(s, a)$.
<details>
<summary>Solution</summary>

**1.10.** $0.5 + 2.0(0.4)\frac{3}{1 + 3} = 0.5 + 0.8(0.75) = 0.5 + 0.6 = 1.10$.

</details>

### Q89 [MCQ] — Dyna-Q Architecture
What does Dyna-Q combine?
- A) Direct model-free Q-learning from real experience + simulated planning updates from a learned model.
- B) Policy Gradients + GANs.
- C) Tabular MC + DPO.
- D) Only offline batch RL.
<details>
<summary>Solution</summary>

**A.**

</details>

### Q90 [True/False] — World Models (Dreamer)
True or False: In Dreamer, the agent learns a latent dynamics world model and trains its actor-critic purely via imagined rollouts inside the latent space.
<details>
<summary>Solution</summary>

**True.**

</details>

### Q91 [MCQ] — Offline RL (Conservative Q-Learning / CQL)
What primary failure mode does CQL address in Offline RL?
- A) Overestimation of Out-Of-Distribution (OOD) actions not present in the static dataset.
- B) Slow CPU clock speed.
- C) Too much exploration noise in online environments.
- D) Underfitting supervised labels.
<details>
<summary>Solution</summary>

**A.**

</details>

---

## Part XII: Frontier RL for LLMs — RLHF, DPO & GRPO (Week 12 — Q92 to Q100)

### Q92 [NAT] — Bradley–Terry Preference Probability
If a reward model assigns $r_\phi(x, y_w) = 2.0$ and $r_\phi(x, y_l) = 0.0$, what is $P(y_w \succ y_l \mid x) = \sigma(2.0)$?
<details>
<summary>Solution</summary>

**$\approx 0.8808$.** $\frac{1}{1 + e^{-2}} \approx 0.8808$.

</details>

### Q93 [MCQ] — Why KL Penalty in RLHF-PPO?
Why does RLHF subtract $-\beta D_{\text{KL}}(\pi_\theta \parallel \pi_{\text{ref}})$ from the reward?
- A) To prevent reward hacking / gibberish collapse by keeping $\pi_\theta$ close to the coherent SFT reference model $\pi_{\text{ref}}$.
- B) To double the batch size.
- C) To eliminate the need for tokenization.
- D) To make the reward model non-differentiable.
<details>
<summary>Solution</summary>

**A.**

</details>

### Q94 [NAT] — DPO Loss Calculation
With $\beta = 0.1$, $\log \frac{\pi_\theta(y_w\mid x)}{\pi_{\text{ref}}(y_w\mid x)} = 3.0$, $\log \frac{\pi_\theta(y_l\mid x)}{\pi_{\text{ref}}(y_l\mid x)} = 1.0$, compute the DPO margin $u$ and loss $-\ln \sigma(u)$.
<details>
<summary>Solution</summary>

**$u = 0.2$, Loss $\approx 0.5981$.** $u = 0.1(3 - 1) = 0.2$; $-\ln\frac{1}{1 + e^{-0.2}} = \ln(1 + e^{-0.2}) \approx 0.5981$.

</details>

### Q95 [MCQ] — Key Simplification of DPO
What intractable quantity cancels out during the DPO derivation?
- A) The prompt-dependent partition function $Z(x) = \sum_y \pi_{\text{ref}}(y\mid x) \exp(r(x,y)/\beta)$.
- B) The learning rate $\alpha$.
- C) The vocabulary size $|\mathcal{V}|$.
- D) The token positional embeddings.
<details>
<summary>Solution</summary>

**A.**

</details>

### Q96 [NAT] — GRPO Group Advantage
A GRPO group ($G = 5$) gets verifier rewards $r = [1, 1, 0, 0, 0]$. Mean $\mu = 0.4$, population std $\sigma = \sqrt{0.24} \approx 0.4899$. Compute $\hat{A}_1$ (for $r=1$) and $\hat{A}_3$ (for $r=0$).
<details>
<summary>Solution</summary>

**$\hat{A}_1 \approx +1.2247$, $\hat{A}_3 \approx -0.8165$.** $(1 - 0.4)/0.4899 = 1.2247$; $(0 - 0.4)/0.4899 = -0.8165$.

</details>

### Q97 [MSQ] — Why DeepSeek-R1 Uses GRPO Instead of Standard PPO
Which advantages does GRPO provide over standard RLHF-PPO?
- A) Eliminates the Critic (Value) network, cutting LLM training memory by ~50%.
- B) Uses group-relative empirical baselines from $G$ sampled completions per prompt.
- C) Works naturally with deterministic rule/unit-test/math verifiers (RLVR).
- D) Requires no forward passes through $\pi_\theta$.
<details>
<summary>Solution</summary>

**A, B, and C.**

</details>

### Q98 [True/False] — DeepSeek-R1-Zero Emergent Reasoning
True or False: DeepSeek-R1-Zero demonstrated that pure RL (GRPO with rule-based accuracy + format rewards, without any SFT cold-start) can induce emergent self-correction and long Chain-of-Thought ("Aha" moments).
<details>
<summary>Solution</summary>

**True.**

</details>

### Q99 [Assertion-Reason] — Process Reward Models (PRMs) vs. Outcome Reward Models (ORMs)
**Assertion (A):** Process Reward Models (PRMs) provide denser credit assignment than Outcome Reward Models (ORMs) on multi-step math reasoning.  
**Reason (R):** PRMs score each intermediate reasoning step rather than only the final answer.
- A) Both A and R are true, and R explains A.
- B) Both A and R are true, but R does not explain A.
- C) A is true, R is false.
- D) Both A and R are false.
<details>
<summary>Solution</summary>

**A.**

</details>

### Q100 [PyTorch] — DPO Loss Sign & Stability
In `week12_dpo_grpo_pytorch.py`, why do we compute `-F.logsigmoid(logits).mean()` instead of `-torch.log(torch.sigmoid(logits)).mean()`?
<details>
<summary>Solution</summary>

**Numerical stability.** `F.logsigmoid(x)` uses the log-sum-exp identity $-\text{softplus}(-x)$ so very negative logits (e.g., `-100.0`) do not underflow `sigmoid` to `0.0` and produce `log(0) = -inf / NaN`.

</details>
