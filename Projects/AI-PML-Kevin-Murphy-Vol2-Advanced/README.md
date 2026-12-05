# Kevin P. Murphy — *Probabilistic Machine Learning: Advanced Topics* (Vol. 2)

This module distills Kevin P. Murphy's *Probabilistic Machine Learning: Advanced Topics* (MIT Press, 2023) into six self-contained study units covering approximate inference, deep generative models, sequential state-space filtering, and probabilistic decision making. Each unit pairs complete mathematical derivations and worked numericals with a PyTorch verification lab and a step-by-step quiz.

---

## Visual Learning Roadmap

```mermaid
flowchart LR
    Vol1["PML Vol. 1 (Foundations)"] --> M01["01. Variational Inference & Laplace"]
    Vol1 --> M02["02. MCMC, HMC & NUTS"]
    M01 --> M03["03. Normalizing Flows & VAEs"]
    M02 --> M04["04. EBMs, Score Matching & Diffusion"]
    M03 --> M04
    M01 --> M05["05. State-Space Models & Kalman"]
    M02 --> M05
    M01 --> M06["06. BayesOpt, Bandits & RL"]
    M05 --> M06
```

---

## Prerequisites & Knowledge-Base Cross-Links

| Prerequisite Module | Relevance to Vol. 2 | Link |
| :--- | :--- | :--- |
| **PML Vol. 1: Introduction** | Exponential families, Gaussian conditioning, MLE/MAP, EM | [PML Vol. 1](../AI-PML-Kevin-Murphy-Vol1-Introduction/README.md) |
| **Probability (Stat 110)** | Conditioning, Bayes' rule, transformations, expectations | [Stat 110 Probability](../AI-Probability-Blitzstein-Hwang-Stat110/README.md) |
| **Information Theory (Cover & Thomas)** | Entropy, KL divergence, Fisher information, mutual information | [Information Theory](../AI-Information-Theory-Cover-and-Thomas/README.md) |
| **Convex Optimization (Boyd & Vandenberghe)** | Duality, KKT conditions, natural/projected gradients | [Convex Optimization](../AI-Convex-Optimization-Boyd-Vandenberghe/README.md) |
| **Reinforcement Learning (Sutton & Barto)** | MDPs, policy gradients, exploration-exploitation | [Reinforcement Learning](../AI-Reinforcement-Learning-Sutton-and-Barto/README.md) |

---

## Module Roadmap (Vol. 2 Parts II–V)

| Module | Chapter Notes | Book Part & Chapters | Core Mathematical Topics | Quiz & Solutions | Companion PyTorch Lab |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **01** | [01-Chapter-Notes.md](01-Variational-Inference-and-CAVI/01-Chapter-Notes.md) | Part II: Inference (Ch. 10) | Mean-Field VI, CAVI Derivation, BBVI (Score vs. Pathwise), SVI, Laplace Approx | [02-Quiz-and-Solutions.md](01-Variational-Inference-and-CAVI/02-Quiz-and-Solutions.md) | [mod01_vi_pytorch.py](01-Variational-Inference-and-CAVI/mod01_vi_pytorch.py) |
| **02** | [01-Chapter-Notes.md](02-MCMC-Metropolis-HMC-and-NUTS/01-Chapter-Notes.md) | Part II: Monte Carlo & MCMC (Ch. 11–12) | Detailed Balance, Metropolis-Hastings, Gibbs, HMC, Leapfrog & NUTS | [02-Quiz-and-Solutions.md](02-MCMC-Metropolis-HMC-and-NUTS/02-Quiz-and-Solutions.md) | [mod02_mcmc_hmc_pytorch.py](02-MCMC-Metropolis-HMC-and-NUTS/mod02_mcmc_hmc_pytorch.py) |
| **03** | [01-Chapter-Notes.md](03-Normalizing-Flows-and-VAEs/01-Chapter-Notes.md) | Part III: Generative Models (Ch. 21, 23) | Change of Variables, RealNVP Coupling Layers, Neural ODEs/Flow Matching, IWAE | [02-Quiz-and-Solutions.md](03-Normalizing-Flows-and-VAEs/02-Quiz-and-Solutions.md) | [mod03_flows_vae_pytorch.py](03-Normalizing-Flows-and-VAEs/mod03_flows_vae_pytorch.py) |
| **04** | [01-Chapter-Notes.md](04-EBMs-Score-Matching-and-Diffusion/01-Chapter-Notes.md) | Part III: EBMs & Diffusion (Ch. 24–25) | Energy-Based Models, Hyvärinen ISM, Denoising Score Matching, Tweedie & Score SDEs | [02-Quiz-and-Solutions.md](04-EBMs-Score-Matching-and-Diffusion/02-Quiz-and-Solutions.md) | [mod04_ebm_score_pytorch.py](04-EBMs-Score-Matching-and-Diffusion/mod04_ebm_score_pytorch.py) |
| **05** | [01-Chapter-Notes.md](05-State-Space-Models-and-Kalman-Filtering/01-Chapter-Notes.md) | Part IV: Sequential Models (Ch. 29–30) | HMM Forward-Backward, Viterbi, Kalman Filter & Joseph Form, EKF/UKF/Particle Filters | [02-Quiz-and-Solutions.md](05-State-Space-Models-and-Kalman-Filtering/02-Quiz-and-Solutions.md) | [mod05_kalman_hmm_pytorch.py](05-State-Space-Models-and-Kalman-Filtering/mod05_kalman_hmm_pytorch.py) |
| **06** | [01-Chapter-Notes.md](06-Bayesian-Optimization-Bandits-and-RL/01-Chapter-Notes.md) | Part V: Decision Making (Ch. 33–35) | Expected Improvement (EI), GP-UCB, Thompson Sampling, Control as Inference (MaxEnt RL) | [02-Quiz-and-Solutions.md](06-Bayesian-Optimization-Bandits-and-RL/02-Quiz-and-Solutions.md) | [mod06_bayesopt_rl_pytorch.py](06-Bayesian-Optimization-Bandits-and-RL/mod06_bayesopt_rl_pytorch.py) |
