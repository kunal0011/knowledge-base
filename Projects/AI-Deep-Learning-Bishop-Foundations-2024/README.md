# Deep Learning: Foundations and Concepts — Christopher M. Bishop & Hugh Bishop (2024)

A beginner-first, mathematically complete companion to **Bishop & Bishop (2024)** covering deep learning from probabilistic linear models and backpropagation to Transformers, GNNs, Neural ODEs, Generative Models (GANs, Flows, VAEs, Diffusion), and Foundation Model Alignment.

---

## Visual Learning Roadmap

```mermaid
flowchart LR
    M1["01. Foundations & Linear Models (Ch 1-4)"] --> M2["02. MLPs, Backprop & Regularization (Ch 5-8)"]
    M2 --> M3["03. CNNs & Transformers (Ch 9-11)"]
    M3 --> M4["04. GNNs & Continuous-Time Models (Ch 12-13)"]
    M2 --> M5["05. Latent Variables, GANs & Flows (Ch 14-16)"]
    M5 --> M6["06. VAEs & Diffusion Models (Ch 17-18)"]
    M3 --> M7["07. Foundation Models & Alignment (Ch 19-20)"]
    M6 --> M7
```

---

## Prerequisites & Knowledge-Base Cross-Links

| Prerequisite / Companion | Where It Connects |
|---|---|
| [Linear Algebra — Gilbert Strang](../AI-Linear-Algebra-Gilbert-Strang/README.md) | Matrix factorizations, Jacobians, attention projections, spectral norms |
| [Probability — Blitzstein & Hwang](../AI-Probability-Blitzstein-Hwang-Stat110/README.md) | Bayes' rule, Gaussians, conditional distributions, expectations |
| [Statistics — Larry Wasserman](../AI-Statistics-Wasserman-All-of-Statistics/README.md) | MLE, MAP, bias-variance, asymptotics |
| [Convex Optimization — Boyd & Vandenberghe](../AI-Convex-Optimization-Boyd-Vandenberghe/README.md) | Gradient descent, Lagrange duality, KKT, Adam/momentum intuition |
| [Information Theory — Cover & Thomas](../AI-Information-Theory-Cover-and-Thomas/README.md) | Cross-entropy, KL divergence, ELBO, mutual information |
| [Statistical Learning — Hastie & Tibshirani](../AI-Statistical-Learning-Hastie-Tibshirani-ESL/README.md) | Ridge/Lasso, basis functions, classic neural nets & generalization |
| [Reinforcement Learning — Sutton & Barto](../AI-Reinforcement-Learning-Sutton-and-Barto/README.md) | Policy gradients, RLHF, reward modeling, PPO/GRPO |

---

## Module Roadmap

| # | Sub-Module | Bishop Chapters | Core Topics | Solved Numericals | Lab |
|---|---|---|---|---|---|
| 01 | [Foundations & Linear Models](Ch01-04-Deep-Learning-Foundations-and-Linear/01-Chapter-Notes.md) | Ch 1–4 | Deep learning paradigm, probabilities, standard distributions, single-layer networks, softmax & cross-entropy | [02-Solved-Numericals.md](Ch01-04-Deep-Learning-Foundations-and-Linear/02-Solved-Numericals.md) | [ch01_04_foundations.py](Ch01-04-Deep-Learning-Foundations-and-Linear/ch01_04_foundations.py) |
| 02 | [MLPs, Backprop & Regularization](Ch05-08-MLPs-Backprop-and-Regularization/01-Chapter-Notes.md) | Ch 5–8 | Universal approximation, SGD/Adam, backpropagation & autograd, L2/dropout/early-stopping/BatchNorm | [02-Solved-Numericals.md](Ch05-08-MLPs-Backprop-and-Regularization/02-Solved-Numericals.md) | [ch05_08_mlp_backprop.py](Ch05-08-MLPs-Backprop-and-Regularization/ch05_08_mlp_backprop.py) |
| 03 | [CNNs & Transformers](Ch09-11-CNNs-and-Transformers/01-Chapter-Notes.md) | Ch 9–11 | Convolution equivariance, pooling, residual nets, scaled dot-product attention, multi-head self-attention | [02-Solved-Numericals.md](Ch09-11-CNNs-and-Transformers/02-Solved-Numericals.md) | [ch09_11_cnn_transformer.py](Ch09-11-CNNs-and-Transformers/ch09_11_cnn_transformer.py) |
| 04 | [GNNs & Continuous-Time Models](Ch12-13-GNNs-and-Continuous-Time/01-Chapter-Notes.md) | Ch 12–13 | Message passing, permutation equivariance, GCN/GAT, Neural ODEs & adjoint sensitivity | [02-Solved-Numericals.md](Ch12-13-GNNs-and-Continuous-Time/02-Solved-Numericals.md) | [ch12_13_gnn_ode.py](Ch12-13-GNNs-and-Continuous-Time/ch12_13_gnn_ode.py) |
| 05 | [Latent Variables, GANs & Flows](Ch14-16-Latent-Variables-GANs-and-Flows/01-Chapter-Notes.md) | Ch 14–16 | Sampling, score matching, GAN minimax & JSD, normalizing flows & change-of-variables Jacobian | [02-Solved-Numericals.md](Ch14-16-Latent-Variables-GANs-and-Flows/02-Solved-Numericals.md) | [ch14_16_gans_flows.py](Ch14-16-Latent-Variables-GANs-and-Flows/ch14_16_gans_flows.py) |
| 06 | [VAEs & Diffusion Models](Ch17-18-VAEs-and-Diffusion-Models/01-Chapter-Notes.md) | Ch 17–18 | Variational inference, ELBO, reparameterization trick, DDPM forward/reverse Markov chains, score SDEs | [02-Solved-Numericals.md](Ch17-18-VAEs-and-Diffusion-Models/02-Solved-Numericals.md) | [ch17_18_vae_diffusion.py](Ch17-18-VAEs-and-Diffusion-Models/ch17_18_vae_diffusion.py) |
| 07 | [Foundation Models & Alignment](Ch19-20-Foundation-Models-and-Alignment/01-Chapter-Notes.md) | Ch 19–20 | Scaling laws, pretraining, LoRA, Bradley-Terry reward models, RLHF/DPO/GRPO alignment | [02-Solved-Numericals.md](Ch19-20-Foundation-Models-and-Alignment/02-Solved-Numericals.md) | [ch19_20_llm_alignment.py](Ch19-20-Foundation-Models-and-Alignment/ch19_20_llm_alignment.py) |
