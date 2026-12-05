# Week 07: Weight Initialization (Xavier, He) and Normalization (BatchNorm, LayerNorm, RMSNorm)

> **Course:** Deep Learning (IIT Madras — Prof. Mitesh Khapra NPTEL Style)  
> **Prerequisites:** [Week 06: Autoencoders & Mid-Sem](../Week-06-Autoencoders-PCA-and-MidSem/01-Lecture-Notes.md)  
> **Companion Lab:** [week07_norm_init_pytorch.py](week07_norm_init_pytorch.py)

---

## 1. Intuition & Motivation (101 Story)

Imagine passing a microphone signal through 50 identical amplifiers in series:
- If each amplifier has gain $0.9$, after 50 stages the signal shrinks to $0.9^{50} \approx 0.005$ (**vanishing activations/gradients**).
- If each amplifier has gain $1.1$, after 50 stages the signal explodes to $1.1^{50} \approx 117$ (**exploding activations/gradients**).

Before 2010, training networks deeper than 5–10 layers failed for this exact reason: naive $\mathcal{N}(0, 0.01^2)$ or $\mathcal{N}(0, 1)$ initialization either collapsed activations to zero or saturated every sigmoid/tanh into flat regions. Two breakthroughs made 100+ layer networks routine:
1. **Variance-Preserving Initialization (Xavier/Glorot & He/Kaiming):** Choose weight variance $\text{Var}(W)$ as an exact function of layer widths $n_{\text{in}}, n_{\text{out}}$ so signal variance stays $1.0$ across all layers!
2. **Normalization Layers (BatchNorm, LayerNorm, RMSNorm):** Actively re-center and re-scale activations inside the forward pass, smoothing the loss landscape and stabilizing training.

---

## 2. Key Idea & Geometric Interpretation

### 2.1 Why Variance Scaling Depends on Fan-In / Fan-Out
If $\mathbf{y} = W\mathbf{x}$ with $n_{\text{in}}$ independent inputs of variance $\sigma_x^2$ and i.i.d. weights $W_{ij}$ with variance $\sigma_w^2$, then $\text{Var}(y_i) = n_{\text{in}} \sigma_w^2 \sigma_x^2$.
- To keep $\text{Var}(y_i) = \text{Var}(x_j)$, we need $\sigma_w^2 = \frac{1}{n_{\text{in}}}$ (or $\frac{2}{n_{\text{in}}}$ for ReLU, which zeroes half the distribution!).
- In the backward pass, gradients multiply by $W^T$, which sums $n_{\text{out}}$ terms: $\text{Var}(\delta_j) = n_{\text{out}} \sigma_w^2 \text{Var}(\delta_{\text{next}})$. **Xavier** balances both via the harmonic mean $\frac{2}{n_{\text{in}} + n_{\text{out}}}$.

### 2.2 BatchNorm vs. LayerNorm vs. RMSNorm
Think of an activation tensor of shape $(B, C, \dots)$ (batch $B$, features/channels $C$):
- **BatchNorm (BN):** Normalizes each feature $c$ **across the batch** $B$ (uses batch mean $\mu_B$ and variance $\sigma_B^2$). Great for CNNs with large batches, *breaks* for batch size $1$ or variable-length sequences!
- **LayerNorm (LN):** Normalizes each sample $b$ **across its features** $C$ (independent of batch size!). Standard for Transformers.
- **RMSNorm:** Drops the mean-subtraction in LayerNorm, normalizing *only* by the Root Mean Square $\sqrt{\frac{1}{C}\sum_c x_c^2}$. Faster and used in LLaMA / Gemma / Mistral!

---

## 3. Mathematical Formulation & Complete Derivations

### 3.1 Xavier / Glorot Initialization Derivation (Glorot & Bengio, 2010)
Assume linear regime ($\tanh'(0) \approx 1$) with zero-mean, independent inputs $x_j$ and weights $W_{ij}$ (and zero biases $b_i = 0$):

$$
y_i = \sum_{j=1}^{n_{\text{in}}} W_{ij} x_j
$$

Since $\mathbb{E}[W_{ij}] = 0$ and $\mathbb{E}[x_j] = 0$ and they are independent:

$$
\text{Var}(W_{ij} x_j) = \mathbb{E}[W_{ij}^2 x_j^2] - (\mathbb{E}[W_{ij} x_j])^2 = \mathbb{E}[W_{ij}^2]\mathbb{E}[x_j^2] = \text{Var}(W) \text{Var}(x)
$$

Summing $n_{\text{in}}$ uncorrelated terms:

$$
\text{Var}(y_i) = n_{\text{in}} \, \text{Var}(W) \, \text{Var}(x)
$$

- **Forward preservation:** $\text{Var}(W) = \frac{1}{n_{\text{in}}}$.
- **Backward preservation:** $\text{Var}(W) = \frac{1}{n_{\text{out}}}$.
- **Xavier Normal:** $\text{Var}(W) = \frac{2}{n_{\text{in}} + n_{\text{out}}}$.
- **Xavier Uniform:** Since $\text{Uniform}(-a, a)$ has variance $\frac{a^2}{3}$, setting $\frac{a^2}{3} = \frac{2}{n_{\text{in}} + n_{\text{out}}}$ gives:

$$
W_{ij} \sim \text{Uniform}\left(-\sqrt{\frac{6}{n_{\text{in}} + n_{\text{out}}}}, \; +\sqrt{\frac{6}{n_{\text{in}} + n_{\text{out}}}}\right)
$$

### 3.2 He / Kaiming Initialization Derivation (He et al., 2015)
For **ReLU**, $x_j^{(l)} = \max(0, y_j^{(l-1)})$ is **not** zero-mean! If $y^{(l-1)}$ has a symmetric distribution around $0$ with variance $\text{Var}(y^{(l-1)})$, half of its values are zeroed by ReLU, so:

$$
\mathbb{E}\big[(x_j^{(l)})^2\big] = \int_0^\infty y^2 p(y)\, dy = \frac{1}{2} \int_{-\infty}^\infty y^2 p(y)\, dy = \frac{1}{2} \text{Var}(y^{(l-1)})
$$

Therefore:

$$
\text{Var}(y_i^{(l)}) = n_{\text{in}} \, \text{Var}(W^{(l)}) \, \mathbb{E}\big[(x_j^{(l)})^2\big] = \frac{1}{2} n_{\text{in}} \, \text{Var}(W^{(l)}) \, \text{Var}(y^{(l-1)})
$$

To keep $\text{Var}(y^{(l)}) = \text{Var}(y^{(l-1)})$, we require:

$$
\text{Var}(W) = \frac{2}{n_{\text{in}}} \qquad \Big(\text{or } W_{ij} \sim \text{Uniform}\Big(-\sqrt{\frac{6}{n_{\text{in}}}}, \sqrt{\frac{6}{n_{\text{in}}}}\Big)\Big)
$$

*(For LeakyReLU with negative slope $\alpha$, $\text{Var}(W) = \frac{2}{(1 + \alpha^2)n_{\text{in}}}$.)*

### 3.3 BatchNorm, LayerNorm, and RMSNorm Equations
1. **BatchNorm (Ioffe & Szegedy, 2015):** Given mini-batch $\mathcal{B} = \{x_1, \dots, x_m\}$ for feature $j$:

$$
\mu_{\mathcal{B}} = \frac{1}{m}\sum_{i=1}^m x_i, \quad \sigma_{\mathcal{B}}^2 = \frac{1}{m}\sum_{i=1}^m (x_i - \mu_{\mathcal{B}})^2, \quad \hat{x}_i = \frac{x_i - \mu_{\mathcal{B}}}{\sqrt{\sigma_{\mathcal{B}}^2 + \epsilon}}, \quad y_i = \gamma \hat{x}_i + \beta
$$

   - **Train vs. Eval:** During training, BN updates exponential moving averages $\mu_{\text{run}}, \sigma_{\text{run}}^2$. At inference (`model.eval()`), BN uses $\mu_{\text{run}}, \sigma_{\text{run}}^2$ so predictions are deterministic and work for $m=1$.
   - **Why $\gamma, \beta$?** Purely normalizing to $\mathcal{N}(0, 1)$ would restrict activations to the linear regime of sigmoid/tanh; learnable $\gamma, \beta$ restore full representational power (including recovering the identity!).
   - **Why BN Helps (Santurkar et al., 2018):** Rather than just reducing "Internal Covariate Shift," BN makes the loss surface significantly **smoother** (smaller Lipschitz constant of gradients), allowing larger learning rates.

2. **LayerNorm (Ba et al., 2016):** For a single token/sample $\mathbf{x} \in \mathbb{R}^d$:

$$
\mu = \frac{1}{d}\sum_{j=1}^d x_j, \quad \sigma^2 = \frac{1}{d}\sum_{j=1}^d (x_j - \mu)^2, \quad \mathbf{y} = \boldsymbol{\gamma} \odot \frac{\mathbf{x} - \mu}{\sqrt{\sigma^2 + \epsilon}} + \boldsymbol{\beta}
$$

3. **RMSNorm (Zhang & Sennrich, 2019):**

$$
\text{RMS}(\mathbf{x}) = \sqrt{\frac{1}{d}\sum_{j=1}^d x_j^2 + \epsilon}, \qquad \mathbf{y} = \boldsymbol{\gamma} \odot \frac{\mathbf{x}}{\text{RMS}(\mathbf{x})}
$$

---

## 4. Research Context & Landmark Papers

| Paper | Authors & Year | Key Contribution |
| :--- | :--- | :--- |
| **Understanding the Difficulty of Training Deep Feedforward NNs** | Glorot & Bengio (2010) | Derived Xavier initialization $\frac{2}{n_{\text{in}} + n_{\text{out}}}$. |
| **Delving Deep into Rectifiers** | He et al. (2015) | Derived $\frac{2}{n_{\text{in}}}$ for ReLU; first to beat human accuracy on ImageNet. |
| **Batch Normalization** | Ioffe & Szegedy (2015) | Enabled higher learning rates and stabilized deep CNNs. |
| **Layer Normalization** | Ba et al. (2016) | Batch-independent normalization essential for RNNs & Transformers. |
| **Root Mean Square Layer Normalization** | Zhang & Sennrich (2019) | Simplified LayerNorm by removing mean centering; standard in modern LLMs. |

---

## 5. Worked Numericals

### Numerical 1: Xavier vs. He Initialization Variance
A Linear layer maps $n_{\text{in}} = 256$ inputs to $n_{\text{out}} = 1024$ outputs. Compute:
1. Xavier Normal standard deviation $\sigma_{\text{Xavier}}$.
2. He Normal standard deviation $\sigma_{\text{He}}$ (fan-in mode).

**Solution:**
1. $\text{Var}_{\text{Xavier}} = \frac{2}{256 + 1024} = \frac{2}{1280} = \frac{1}{640} = 0.0015625 \implies \sigma_{\text{Xavier}} = \sqrt{0.0015625} \approx 0.03953$.
2. $\text{Var}_{\text{He}} = \frac{2}{256} = \frac{1}{128} = 0.0078125 \implies \sigma_{\text{He}} = \sqrt{0.0078125} \approx 0.08839$.

### Numerical 2: BatchNorm vs. LayerNorm on a $2 \times 3$ Mini-Batch
Given activation matrix $X = \begin{bmatrix} 1 & 2 & 3 \\ 5 & 4 & 9 \end{bmatrix}$ (2 samples, 3 features) with $\gamma = 1, \beta = 0, \epsilon = 0$:
1. **BatchNorm** normalizes column 1 ($[1, 5]^T$): $\mu = 3, \sigma = 2 \implies \hat{X}_{:,1} = [-1, +1]^T$.
2. **LayerNorm** normalizes row 1 ($[1, 2, 3]$): $\mu = 2, \sigma^2 = \frac{1 + 0 + 1}{3} = \frac{2}{3}, \sigma = \sqrt{2/3} \approx 0.8165 \implies \hat{X}_{1,:} \approx [-1.2247, 0, +1.2247]$.

---

### Numerical 3: BatchNorm Train vs. Eval Mode Output

During training, a channel has running stats $\mu_{\text{run}} = 2.0, \sigma_{\text{run}}^2 = 4.0$, while the current batch of size 2 has $[6.0, 10.0]$. With $\gamma = 1, \beta = 0, \epsilon = 0$, compare the normalized output for $x = 10.0$ in `model.train()` vs. `model.eval()`.

**Solution:**
- **Train mode:** $\mu_{\mathcal{B}} = 8.0$, $\sigma_{\mathcal{B}}^2 = \frac{(6-8)^2 + (10-8)^2}{2} = 4.0 \implies \sigma_{\mathcal{B}} = 2.0$. Output: $\frac{10 - 8}{2} = \mathbf{1.0}$.
- **Eval mode:** Uses running stats $\mu_{\text{run}} = 2.0, \sigma_{\text{run}} = \sqrt{4.0} = 2.0$. Output: $\frac{10 - 2}{2} = \mathbf{4.0}$.

### Numerical 4: LeakyReLU He Initialization Variance

For LeakyReLU with negative slope $\alpha = 0.2$ and $n_{\text{in}} = 100$, compute the He Normal weight variance $\text{Var}(W) = \frac{2}{(1 + \alpha^2)n_{\text{in}}}$.

**Solution:**

$$
\text{Var}(W) = \frac{2}{(1 + 0.04) \times 100} = \frac{2}{104} \approx \mathbf{0.01923} \quad (\sigma_W \approx 0.1387)
$$

---

## 6. Common Pitfalls & Summary Checklist

- **Pitfall 1 — Bias Redundancy Before BatchNorm:** A Linear/Conv layer immediately followed by BatchNorm does not need a bias term (`bias=False`), because BatchNorm subtracts the batch mean $\mu_{\mathcal{B}}$, completely canceling any constant shift $b$!
- **Pitfall 2 — Scale Invariance in Normalization:** Scaling weights before BatchNorm/LayerNorm ($W \mapsto cW$) leaves normalized outputs unchanged, but shrinks gradients by $1/c$.

**Checklist:**
- [ ] Derive Xavier ($\frac{2}{n_{\text{in}} + n_{\text{out}}}$) and He ($\frac{2}{n_{\text{in}}}$) variance formulas.
- [ ] Contrast BatchNorm, LayerNorm, and RMSNorm axes and train/eval behavior.
- [ ] Run [week07_norm_init_pytorch.py](week07_norm_init_pytorch.py) to observe activation variance across 20 layers.
