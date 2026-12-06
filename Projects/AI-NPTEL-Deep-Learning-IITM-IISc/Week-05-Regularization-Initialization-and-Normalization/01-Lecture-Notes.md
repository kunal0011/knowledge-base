# Week 05: Regularization, Initialization & Normalization

> **Navigation:** [← Week 04](../Week-04-Optimization-Momentum-and-Adaptive-Methods/01-Lecture-Notes.md) | [Course Home](../README.md) | [Quiz & Solutions →](./02-Weekly-Quiz-and-Solutions.md) | [Python Lab →](./week05_reg_norm.py)

## 1. Beginner Intuition
Deep networks have millions of parameters and can memorize random noise unless we **regularize** them and keep activation variances stable across depth (**initialization + normalization**).

## 2. Core Mathematics

### 2.1 Weight Initialization (Xavier/Glorot & He/Kaiming)
To keep $\text{Var}(\mathbf{a}^{(l)}) = \text{Var}(\mathbf{h}^{(l-1)})$ across $n_{\text{in}}$ inputs:
- **Xavier / Glorot (Tanh / Linear):** $\text{Var}(W) = \frac{2}{n_{\text{in}} + n_{\text{out}}}$ (or $\frac{1}{n_{\text{in}}}$ forward).
- **He / Kaiming (ReLU):** Because ReLU zeroes half of symmetric pre-activations, $\text{Var}(W) = \frac{2}{n_{\text{in}}}$.

### 2.2 BatchNorm vs. LayerNorm
- **BatchNorm:** Normalizes each feature channel across the **mini-batch** $(B, H, W)$: $\hat{x} = \frac{x - \mu_B}{\sqrt{\sigma_B^2 + \epsilon}}$, $y = \gamma \hat{x} + \beta$ (uses running mean/var at inference!).
- **LayerNorm:** Normalizes all features of a **single sample** independently (no batch-size dependence, ideal for RNNs/Transformers).

### 2.3 Regularization: L1/L2, Dropout & Early Stopping
- **Inverted Dropout (keep prob $p$):** Multiply activations by $r_i / p$ where $r_i \sim \text{Bernoulli}(p)$ at training time so test-time forward pass needs zero scaling!

---

## 3. Step-by-Step "Trivial" Details Explained
1. **Why does BatchNorm behave differently in `train()` vs. `eval()` mode?**
   During training, $\mu_B, \sigma_B^2$ come from the current mini-batch (and update exponential moving averages). At test time, we may predict $1$ sample at a time (where batch variance $= 0$!), so `eval()` uses the frozen running averages!
2. **Why divide by `p` during training in Inverted Dropout?**
   If keep prob $p = 0.5$, half the units are zeroed, halving the expected sum $\mathbb{E}[\sum w_i z_i]$. Scaling by $1/p = 2$ during training keeps $\mathbb{E}[r_i z_i / p] = p(z_i/p) + (1-p)(0) = z_i$, matching test time!
