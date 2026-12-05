# Deep Learning — Ian Goodfellow, Yoshua Bengio & Aaron Courville (2016)

A mathematically complete, practitioner-focused companion to **Goodfellow, Bengio & Courville (MIT Press, 2016)** spanning Part I (Applied Math & ML Basics), Part II (Modern Practical Deep Networks), and Part III (Deep Learning Research: Factor Models, Graphical Models, Partition Functions, Approximate Inference & Deep Generative Models).

---

## Visual Learning Roadmap

```mermaid
flowchart LR
    P["Prerequisites: Linear Algebra, Probability, Convex Opt, Info Theory"] --> M1["01. Ch 1-5: Applied Math & ML Basics"]
    M1 --> M2["02. Ch 6-8: Feedforward, Reg & Opt"]
    M2 --> M3["03. Ch 9-10: CNNs & Sequence Models"]
    M3 --> M4["04. Ch 11-12: Methodology & Applications"]
    M2 --> M5["05. Ch 13-15: Factor Models & Autoencoders"]
    M5 --> M6["06. Ch 16-18: PGMs, MCMC & Partition Functions"]
    M6 --> M7["07. Ch 19-20: Approx Inference & Deep Generative"]
    M7 --> B24["Bishop & Bishop (2024): Transformers, Diffusion & Alignment"]
```

---

## Prerequisites & Knowledge-Base Cross-Links

| Prerequisite / Companion | Where It Connects |
|---|---|
| [Linear Algebra — Gilbert Strang](../AI-Linear-Algebra-Gilbert-Strang/README.md) | Eigendecomposition, SVD, Moore-Penrose pseudoinverse, matrix calculus |
| [Probability — Blitzstein & Hwang](../AI-Probability-Blitzstein-Hwang-Stat110/README.md) | Chain rule, Bayes' rule, Gaussians, expectation & variance |
| [Statistics — Larry Wasserman](../AI-Statistics-Wasserman-All-of-Statistics/README.md) | Estimators, bias-variance, MLE, MAP, consistency |
| [Convex Optimization — Boyd & Vandenberghe](../AI-Convex-Optimization-Boyd-Vandenberghe/README.md) | Gradient descent, Newton's method, KKT, conditioning |
| [Information Theory — Cover & Thomas](../AI-Information-Theory-Cover-and-Thomas/README.md) | Entropy, KL divergence, cross-entropy, mutual information |
| [Statistical Learning — Hastie & Tibshirani](../AI-Statistical-Learning-Hastie-Tibshirani-ESL/README.md) | Regularization, capacity, VC dimension, classic ML baselines |
| [Reinforcement Learning — Sutton & Barto](../AI-Reinforcement-Learning-Sutton-and-Barto/README.md) | Policy gradients, value functions, exploration |
| [Deep Learning — Bishop & Bishop (2024)](../AI-Deep-Learning-Bishop-Foundations-2024/README.md) | Modern Transformers, GNNs, Diffusion, and LLM Alignment |

---

## Module Roadmap

| # | Sub-Module | Book Chapters | Core Topics | Solved Numericals | Companion Lab |
|---|---|---|---|---|---|
| 01 | [Applied Math & ML Basics](Ch01-05-Applied-Math-and-ML-Basics/01-Chapter-Notes.md) | Ch 1–5 | SVD & pseudoinverse, conditioning, Hessian/Jacobian, capacity, bias-variance, MLE/MAP | [02-Solved-Numericals.md](Ch01-05-Applied-Math-and-ML-Basics/02-Solved-Numericals.md) | [ch01_05_math_ml.py](Ch01-05-Applied-Math-and-ML-Basics/ch01_05_math_ml.py) |
| 02 | [Feedforward, Regularization & Optimization](Ch06-08-Feedforward-Regularization-and-Optimization/01-Chapter-Notes.md) | Ch 6–8 | XOR, backprop, L1/L2, dropout, adversarial examples, ill-conditioning, Momentum/RMSProp/Adam | [02-Solved-Numericals.md](Ch06-08-Feedforward-Regularization-and-Optimization/02-Solved-Numericals.md) | [ch06_08_opt_reg.py](Ch06-08-Feedforward-Regularization-and-Optimization/ch06_08_opt_reg.py) |
| 03 | [CNNs & Sequence Modeling (RNNs/LSTMs)](Ch09-10-CNNs-and-RNNs/01-Chapter-Notes.md) | Ch 9–10 | Sparse interactions, parameter sharing, equivariance, BPTT, vanishing gradients, LSTM/GRU gates | [02-Solved-Numericals.md](Ch09-10-CNNs-and-RNNs/02-Solved-Numericals.md) | [ch09_10_cnn_rnn.py](Ch09-10-CNNs-and-RNNs/ch09_10_cnn_rnn.py) |
| 04 | [Methodology & Applications](Ch11-12-Methodology-and-Applications/01-Chapter-Notes.md) | Ch 11–12 | Error analysis, precision-recall/F1, hyperparameter search, word embeddings, n-grams/softmax scaling | [02-Solved-Numericals.md](Ch11-12-Methodology-and-Applications/02-Solved-Numericals.md) | [ch11_12_methodology.py](Ch11-12-Methodology-and-Applications/ch11_12_methodology.py) |
| 05 | [Linear Factors, Autoencoders & Representations](Ch13-15-Linear-Factors-Autoencoders-and-Representation/01-Chapter-Notes.md) | Ch 13–15 | PPCA, Factor Analysis, ICA, Denoising & Contractive Autoencoders, distributed representations | [02-Solved-Numericals.md](Ch13-15-Linear-Factors-Autoencoders-and-Representation/02-Solved-Numericals.md) | [ch13_15_autoencoders.py](Ch13-15-Linear-Factors-Autoencoders-and-Representation/ch13_15_autoencoders.py) |
| 06 | [Graphical Models, MCMC & Partition Functions](Ch16-18-Structured-Probabilistic-Models-and-Inference/01-Chapter-Notes.md) | Ch 16–18 | Directed/undirected graphs, d-separation, RBMs, Gibbs sampling, Contrastive Divergence, NCE | [02-Solved-Numericals.md](Ch16-18-Structured-Probabilistic-Models-and-Inference/02-Solved-Numericals.md) | [ch16_18_pgm_partition.py](Ch16-18-Structured-Probabilistic-Models-and-Inference/ch16_18_pgm_partition.py) |
| 07 | [Approximate Inference & Deep Generative Models](Ch19-20-Approximate-Inference-and-Deep-Generative-Models/01-Chapter-Notes.md) | Ch 19–20 | Mean-field variational inference, EM, DBNs, DBMs, VAEs, GANs, PixelRNN/NADE | [02-Solved-Numericals.md](Ch19-20-Approximate-Inference-and-Deep-Generative-Models/02-Solved-Numericals.md) | [ch19_20_deep_gen.py](Ch19-20-Approximate-Inference-and-Deep-Generative-Models/ch19_20_deep_gen.py) |
