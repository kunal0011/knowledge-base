# Reinforcement Learning: An Introduction (2nd Ed.) — Sutton & Barto

This module distills Richard S. Sutton and Andrew G. Barto's *Reinforcement Learning: An Introduction* (2nd Ed., MIT Press) from multi-armed bandits and finite MDPs through dynamic programming, TD/Monte Carlo learning, function approximation, the Deadly Triad, and policy gradient methods. Each chapter pairs beginner-first intuition and step-by-step derivations with solved numericals and executable NumPy verification labs.

---

## Visual Learning Roadmap

```mermaid
flowchart LR
    P1["Probability (Stat 110)"] --> M01["01: Ch 1-2 Bandits & Exploration"]
    P2["Linear Algebra (Strang)"] --> M02["02: Ch 3 Finite MDPs & Bellman Eqs"]
    M01 --> M02
    M02 --> M03["03: Ch 4 Dynamic Programming"]
    M03 --> M04["04: Ch 5-6 Monte Carlo & TD Learning"]
    M04 --> M05["05: Ch 7-8 n-Step & Dyna Planning"]
    M05 --> M06["06: Ch 9-11 Function Approx & Deadly Triad"]
    M06 --> M07["07: Ch 12-13 Traces & Policy Gradients"]
    M07 --> NX1["DL-RL Mathematical Analysis"]
    M07 --> NX2["NPTEL RL (IITM / IISc)"]
```

---

## Prerequisites & Knowledge-Base Cross-Links

| Relationship | Module | Why It Connects |
| :--- | :--- | :--- |
| **Prerequisite** | [Probability (Blitzstein & Hwang, Stat 110)](../AI-Probability-Blitzstein-Hwang-Stat110/README.md) | Expectations, conditional probability, Markov chains, and variance reduction |
| **Prerequisite** | [Linear Algebra (Gilbert Strang)](../AI-Linear-Algebra-Gilbert-Strang/README.md) | Matrix inversion, eigenvalues of stochastic matrices, and linear least squares |
| **Companion** | [Deep Learning (Bishop 2024)](../AI-Deep-Learning-Bishop-Foundations-2024/README.md) | Neural function approximators, gradient descent, and deep RL foundations |
| **Next / Theory** | [DL-RL Mathematical Analysis Books](../AI-DL-RL-Mathematical-Analysis-Books/README.md) | Rigorous contraction, convergence proofs, and policy optimization theory |
| **Companion** | [NPTEL Reinforcement Learning (IITM & IISc)](../AI-NPTEL-Reinforcement-Learning-IITM-IISc/README.md) | Lecture-style walkthroughs of MDPs, TD, function approximation, and policy gradients |

---

## Module Roadmap (Chapters 1–13)

| Mod | Book Chapters | Core Reinforcement Learning Topics | Notes | Numericals | Python Lab |
| :---: | :--- | :--- | :---: | :---: | :---: |
| **01** | **Ch 1–2: Multi-Armed Bandits** | Exploration vs. Exploitation, $\epsilon$-greedy, Incremental Updates, UCB, Gradient Bandits | [01-Chapter-Notes.md](Ch01-02-Bandits-and-Exploration/01-Chapter-Notes.md) | [02-Solved-Numericals.md](Ch01-02-Bandits-and-Exploration/02-Solved-Numericals.md) | [ch01_02_bandits.py](Ch01-02-Bandits-and-Exploration/ch01_02_bandits.py) |
| **02** | **Ch 3: Finite MDPs & Bellman Eqs** | Agent–Env Loop, Returns $G_t$, $v_\pi, q_\pi$, Bellman Expectation & Optimality Equations | [01-Chapter-Notes.md](Ch03-Finite-MDPs-and-Bellman-Equations/01-Chapter-Notes.md) | [02-Solved-Numericals.md](Ch03-Finite-MDPs-and-Bellman-Equations/02-Solved-Numericals.md) | [ch03_mdp_bellman.py](Ch03-Finite-MDPs-and-Bellman-Equations/ch03_mdp_bellman.py) |
| **03** | **Ch 4: Dynamic Programming** | Policy Evaluation, Policy Improvement, Policy Iteration, Value Iteration, Contraction | [01-Chapter-Notes.md](Ch04-Dynamic-Programming/01-Chapter-Notes.md) | [02-Solved-Numericals.md](Ch04-Dynamic-Programming/02-Solved-Numericals.md) | [ch04_dp.py](Ch04-Dynamic-Programming/ch04_dp.py) |
| **04** | **Ch 5–6: Monte Carlo & TD Learning** | First/Every-Visit MC, Importance Sampling, TD(0), SARSA, Q-Learning, Double Q | [01-Chapter-Notes.md](Ch05-06-Monte-Carlo-and-TD-Learning/01-Chapter-Notes.md) | [02-Solved-Numericals.md](Ch05-06-Monte-Carlo-and-TD-Learning/02-Solved-Numericals.md) | [ch05_06_mc_td.py](Ch05-06-Monte-Carlo-and-TD-Learning/ch05_06_mc_td.py) |
| **05** | **Ch 7–8: $n$-Step & Dyna Planning** | $n$-step TD return, TD vs. MC bridge, Dyna-Q (Model + Direct RL + Planning) | [01-Chapter-Notes.md](Ch07-08-nStep-Bootstrapping-and-Dyna/01-Chapter-Notes.md) | [02-Solved-Numericals.md](Ch07-08-nStep-Bootstrapping-and-Dyna/02-Solved-Numericals.md) | [ch07_08_dyna.py](Ch07-08-nStep-Bootstrapping-and-Dyna/ch07_08_dyna.py) |
| **06** | **Ch 9–11: Function Approx & Deadly Triad** | Semi-Gradient TD, Linear Value Approx, **Deadly Triad**, Off-Policy Divergence | [01-Chapter-Notes.md](Ch09-11-Function-Approximation-and-Deadly-Triad/01-Chapter-Notes.md) | [02-Solved-Numericals.md](Ch09-11-Function-Approximation-and-Deadly-Triad/02-Solved-Numericals.md) | [ch09_11_func_approx.py](Ch09-11-Function-Approximation-and-Deadly-Triad/ch09_11_func_approx.py) |
| **07** | **Ch 12–13: Traces & Policy Gradients** | $\lambda$-Return, Eligibility Traces, **Policy Gradient Theorem**, REINFORCE, Actor–Critic, PPO/GRPO | [01-Chapter-Notes.md](Ch12-13-Eligibility-Traces-and-Policy-Gradients/01-Chapter-Notes.md) | [02-Solved-Numericals.md](Ch12-13-Eligibility-Traces-and-Policy-Gradients/02-Solved-Numericals.md) | [ch12_13_policy_grad.py](Ch12-13-Eligibility-Traces-and-Policy-Gradients/ch12_13_policy_grad.py) |
