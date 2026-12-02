# Mathematical Analysis of Deep Learning & Reinforcement Learning (Canonical Textbooks)

> **Canonical Books Covered:**
> - **Deep Learning Math Analysis:** Christopher M. Bishop & Hugh Bishop (*Deep Learning: Foundations and Concepts*, 2024) + Simon J. D. Prince (*Understanding Deep Learning*, 2023)
> - **Reinforcement Learning Math Analysis:** Agarwal, Jiang, Kakade & Sun (*Reinforcement Learning: Theory and Algorithms*, 2022) + Dimitri P. Bertsekas (*Dynamic Programming and Optimal Control*) + Sutton & Barto (2018)
> - **Style:** Rigorous theorem-proof derivations, geometric intuition, worked numericals, quizzes with step-by-step solutions, and PyTorch verification labs.

---

## Module Roadmap

### Part A: Mathematical Analysis of Deep Learning (Bishop & Bishop / Prince)
| Chapter | Core Mathematical Focus | Companion Lab |
| :--- | :--- | :--- |
| **01** | [ReLU Linear Regions, Depth Separation & Expressivity](01-DL-Approximation-ReLU-Regions-and-Depth/01-Chapter-Notes.md) | [ch01_relu_regions_pytorch.py](01-DL-Approximation-ReLU-Regions-and-Depth/ch01_relu_regions_pytorch.py) |
| **02** | [Neural Tangent Kernel (NTK) & Implicit Bias of GD](02-DL-Optimization-NTK-and-Implicit-Bias/01-Chapter-Notes.md) | [ch02_ntk_implicit_bias_pytorch.py](02-DL-Optimization-NTK-and-Implicit-Bias/ch02_ntk_implicit_bias_pytorch.py) |
| **03** | [Double Descent, Rademacher Complexity & Scaling Laws](03-DL-Generalization-Double-Descent-and-Scaling/01-Chapter-Notes.md) | [ch03_double_descent_pytorch.py](03-DL-Generalization-Double-Descent-and-Scaling/ch03_double_descent_pytorch.py) |

### Part B: Mathematical Analysis of Reinforcement Learning (AJKS / Bertsekas / Sutton & Barto)
| Chapter | Core Mathematical Focus | Companion Lab |
| :--- | :--- | :--- |
| **04** | [Bellman Contraction, Simulation Lemma & Performance Difference](04-RL-Bellman-Operators-and-Performance-Difference/01-Chapter-Notes.md) | [ch04_rl_lemmas_pytorch.py](04-RL-Bellman-Operators-and-Performance-Difference/ch04_rl_lemmas_pytorch.py) |
| **05** | [Sample Complexity (Generative Model) & Regret Bounds (UCB)](05-RL-Sample-Complexity-PAC-MDP-and-Regret/01-Chapter-Notes.md) | [ch05_sample_complexity_pytorch.py](05-RL-Sample-Complexity-PAC-MDP-and-Regret/ch05_sample_complexity_pytorch.py) |
| **06** | [Global Convergence of Policy Gradients & Natural PG / Mirror Descent](06-RL-Policy-Gradient-Convergence-and-NPG/01-Chapter-Notes.md) | [ch06_pg_convergence_pytorch.py](06-RL-Policy-Gradient-Convergence-and-NPG/ch06_pg_convergence_pytorch.py) |
