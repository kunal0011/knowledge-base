# Chapter 06 (RL Math Analysis): Global Convergence of Policy Gradients and Natural PG / Mirror Descent

> **Book:** Agarwal, Jiang, Kakade & Sun (*Reinforcement Learning: Theory and Algorithms*, Ch. 11–12) & Agarwal, Kakade, Lee, Mahajan (2021)  
> **Companion Lab:** [ch06_pg_convergence_pytorch.py](ch06_pg_convergence_pytorch.py)

---

## 1. Key Intuition (Why Non-Convex Policy Gradient Still Finds the Global Optimum!)

In Week 09–10 of RL, we saw that the expected return $J(\theta) = V^{\pi_\theta}(\mu)$ is **non-convex** in the policy parameters $\theta$ (or even in direct tabular probabilities $\pi(a \mid s)$!).
If $J(\theta)$ is non-convex, how can **REINFORCE**, **PPO**, and **TRPO** be trusted to find the *globally optimal* policy instead of getting trapped in suboptimal local maxima?

Agarwal, Kakade, Lee & Mahajan (2021) proved a landmark theorem: **Policy Gradient satisfies a Gradient Domination (PL-like) condition**! Even though $J(\theta)$ is non-convex, **every stationary point of Softmax PG (under full state coverage) is globally optimal**, and **Natural Policy Gradient (NPG)** converges to the global optimum at a dimension-free **$O(1/T)$** rate (and geometric $O(e^{-cT})$ rate with entropy regularization)!

---

## 2. Rigorous Mathematical Formulations & Derivations

### 2.1 Why Policy Gradient Satisfies Gradient Domination (Performance Difference Proof)
Consider tabular **Softmax Policy** $\pi_\theta(a \mid s) = \frac{e^{\theta_{s,a}}}{\sum_{a'} e^{\theta_{s,a'}}}$.
By the **Performance Difference Lemma** (Chapter 04):
$$V^{\pi^*}(\mu) - V^{\pi_\theta}(\mu) = \frac{1}{1 - \gamma}\mathbb{E}_{s \sim d_\mu^{\pi^*}}\left[\sum_a \pi^*(a \mid s) A^{\pi_\theta}(s, a)\right] \le \frac{1}{1 - \gamma} \max_{s, a} A^{\pi_\theta}(s, a) \cdot \dots$$
Wait: how does $\nabla_\theta V^{\pi_\theta}(\rho)$ relate to $A^{\pi_\theta}(s, a)$?
$$\frac{\partial V^{\pi_\theta}(\rho)}{\partial \theta_{s, a}} = \frac{1}{1 - \gamma} d_\rho^{\pi_\theta}(s) \, \pi_\theta(a \mid s) \, A^{\pi_\theta}(s, a)$$
Notice two crucial consequences:
1. If $d_\rho^{\pi_\theta}(s) > 0$ and $\pi_\theta(a \mid s) > 0$ for all $(s, a)$ (**sufficient exploration / full support**), then $\nabla_\theta V^{\pi_\theta}(\rho) = \mathbf{0} \implies A^{\pi_\theta}(s, a) = 0$ for all $(s, a) \implies V^{\pi^*}(\mu) - V^{\pi_\theta}(\mu) = 0$!
2. However, if $\pi_\theta(a^* \mid s) \approx 0$, the vanilla PG gradient shrinks by $\pi_\theta(a^* \mid s)$, slowing convergence to $O(1/T)$ with a terrible $1/\min_s d_\rho^{\pi_\theta}(s)$ factor (and potentially $O(e^{1/(1-\gamma)})$ constants)!

### 2.2 Natural Policy Gradient (NPG) = Exponentiated Mirror Descent ($O(1/T)$ Dimension-Free Rate)
Preconditioning by the Fisher Information Matrix $F(\theta)^{-1}$ cancels the $\pi_\theta(a \mid s)$ and $d_\rho^{\pi_\theta}(s)$ factors! For tabular Softmax policies, the **NPG update** $\theta_{t+1} = \theta_t + \eta F(\theta_t)^\dagger \nabla_\theta V^{\pi_{\theta_t}}(\rho)$ simplifies **identically** to Multiplicative Weights / Mirror Descent:
$$\pi_{t+1}(a \mid s) = \frac{\pi_t(a \mid s) \exp\big(\eta \, Q^{\pi_t}(s, a)\big)}{Z_t(s)}$$
Using KL potential $D_{\text{KL}}(\pi^*(\cdot \mid s) \| \pi_t(\cdot \mid s))$ and the Performance Difference Lemma, Agarwal et al. (2021) proved that NPG with $\eta = \frac{1-\gamma}{\log |\mathcal{A}|}$ achieves **dimension-free global convergence**:
$$V^*(\rho) - V^{\pi_T}(\rho) \le \frac{\log |\mathcal{A}|}{(1 - \gamma)^2 T} \qquad \Big(O\big(1/T\big) \text{ independent of } |\mathcal{S}| \text{ and } |\mathcal{A}|\text{ (only }\log |\mathcal{A}|\text{)!}\Big)$$

---

## 3. Worked Numericals

### Numerical 1: One Step of Tabular NPG (Mirror Descent)
At state $s$, the current policy is uniform $\pi_0(\cdot \mid s) = [0.5, 0.5]$, and Q-values are $Q^{\pi_0}(s, \cdot) = [2.0, 0.0]$. Compute $\pi_1(\cdot \mid s)$ after one NPG step with $\eta = 0.5$.

**Solution:**
- $\tilde{\pi}_1(a_1) = 0.5 \cdot e^{0.5(2.0)} = 0.5 e^1 \approx 1.3591$
- $\tilde{\pi}_1(a_2) = 0.5 \cdot e^{0.5(0.0)} = 0.5 e^0 = 0.5000$
- Normalize: $\pi_1(a_1 \mid s) = \frac{1.3591}{1.3591 + 0.5000} \approx \mathbf{0.7311}$, $\pi_1(a_2 \mid s) = \mathbf{0.2689}$.

---

## 4. Checklist
- [ ] Explain why Softmax PG is non-convex yet satisfies Gradient Domination under $d_\rho^{\pi_\theta} > 0$.
- [ ] Derive the equivalence between NPG and Multiplicative Weights $\pi_{t+1} \propto \pi_t \exp(\eta Q^{\pi_t})$.
- [ ] Run [ch06_pg_convergence_pytorch.py](ch06_pg_convergence_pytorch.py) to compare vanilla Softmax PG vs. NPG convergence rates.
