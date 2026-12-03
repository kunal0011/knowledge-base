# Week 07: Weekly Quiz & Detailed Solutions

> **Topic:** Xavier & He Initialization, BatchNorm, LayerNorm, RMSNorm  
> **Instructions:** Solve all 6 questions before expanding the solutions.

---

### Question 1
Why does **He (Kaiming) initialization** use variance $\frac{2}{n_{\text{in}}}$ instead of $\frac{1}{n_{\text{in}}}$ for ReLU layers?
- (A) Because ReLU doubles the magnitude of positive activations.
- (B) Because ReLU zeroes out negative pre-activations (roughly half the distribution), cutting $\mathbb{E}[x^2]$ in half, so $\text{Var}(W)$ must be doubled to preserve activation variance.
- (C) Because ReLU has a bias term of $2$.
- (D) Because $n_{\text{out}}$ is always equal to $n_{\text{in}}$.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
For symmetric zero-mean pre-activations $y$, $\text{ReLU}(y) = \max(0, y)$ sets half of the values to $0$, so $\mathbb{E}[\text{ReLU}(y)^2] = \frac{1}{2}\text{Var}(y)$. Thus $\text{Var}(y_{\text{next}}) = \frac{1}{2} n_{\text{in}} \text{Var}(W) \text{Var}(y)$, requiring $\text{Var}(W) = \frac{2}{n_{\text{in}}}$ for unit gain.

</details>

---

### Question 2
In **Batch Normalization**, why are learnable affine parameters $\gamma$ and $\beta$ included after normalizing $\hat{x}_i = \frac{x_i - \mu_{\mathcal{B}}}{\sqrt{\sigma_{\mathcal{B}}^2 + \epsilon}}$?
- (A) To restore representational capacity, allowing the layer to represent the identity transform or shift into nonlinear regimes if optimal.
- (B) To prevent division by zero when $\sigma_{\mathcal{B}} = 0$.
- (C) To compute the running mean during inference.
- (D) To enforce $L_1$ sparsity on the weights.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(A)**

**Step-by-Step Explanation:**
Forcing every pre-activation to strictly mean $0$ and variance $1$ would trap sigmoid/tanh activations inside their near-linear central region. By learning $\gamma$ and $\beta$, the network can set $\gamma = \sigma_{\mathcal{B}}$ and $\beta = \mu_{\mathcal{B}}$ to recover the unnormalized activation if needed. (Preventing division by zero is $\epsilon$'s job.)

</details>

---

### Question 3 (Numerical)
A ReLU layer has $n_{\text{in}} = 50$ inputs and $n_{\text{out}} = 200$ outputs. Using **He Uniform** initialization $W_{ij} \sim \text{Uniform}(-a, a)$ in `fan_in` mode, what is the bound $a$?

<details>
<summary>Show Solution</summary>

**Correct Answer:** **`0.3464`** ($\sqrt{0.12} \approx 0.3464$)

**Step-by-Step Explanation:**
$\text{Uniform}(-a, a)$ has variance $\frac{a^2}{3}$. Setting this equal to He variance $\frac{2}{n_{\text{in}}}$:

$$
\frac{a^2}{3} = \frac{2}{50} \implies a^2 = \frac{6}{50} = 0.12 \implies a = \sqrt{0.12} \approx 0.3464
$$

</details>

---

### Question 4 (Numerical)
Compute the **RMSNorm** output for the vector $\mathbf{x} = [3.0, 4.0]^T$ with $\gamma = [1.0, 1.0]^T$ and $\epsilon = 0$. *(Round to 3 decimal places.)*

<details>
<summary>Show Solution</summary>

**Correct Answer:** **`[0.849, 1.131]`** ($\left[\frac{3}{\sqrt{12.5}}, \frac{4}{\sqrt{12.5}}\right]$)

**Step-by-Step Explanation:**
1. Compute RMS of $\mathbf{x}$ ($d = 2$):

$$
\text{RMS}(\mathbf{x}) = \sqrt{\frac{3^2 + 4^2}{2}} = \sqrt{\frac{9 + 16}{2}} = \sqrt{12.5} \approx 3.5355
$$

2. Normalize:

$$
\mathbf{y} = \frac{[3.0, 4.0]^T}{3.5355} \approx [0.8485, 1.1314]^T \approx [0.849, 1.131]^T
$$

Note that RMSNorm does **not** subtract the mean ($3.5$), unlike LayerNorm.

</details>

---

### Question 5
Which normalization method is **completely independent of mini-batch size** and therefore preferred for Transformers and autoregressive LLM decoding (batch size $= 1$)?
- (A) BatchNorm
- (B) LayerNorm / RMSNorm
- (C) Ghost BatchNorm
- (D) Synchronized Cross-GPU BatchNorm

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
LayerNorm and RMSNorm compute statistics across the feature/hidden dimension $d$ independently for each individual token/example. Thus their behavior is identical for batch size $1$ or $1024$ and identical between training and inference.

</details>

---

### Question 6
If a Linear layer $\mathbf{z} = W\mathbf{x} + \mathbf{b}$ is immediately followed by BatchNorm $\text{BN}(\mathbf{z})$, what happens to the gradient $\frac{\partial \mathcal{L}}{\partial \mathbf{b}}$?
- (A) It explodes to infinity.
- (B) It is identically **zero**, because BatchNorm subtracts the batch mean $\mu_{\mathcal{B}}$, canceling any constant bias $\mathbf{b}$.
- (C) It equals $\gamma$.
- (D) It equals $\beta$.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
Adding $\mathbf{b}$ to every sample in the mini-batch shifts $\mu_{\mathcal{B}}$ by $+\mathbf{b}$, so $(z_i + \mathbf{b}) - (\mu_{\mathcal{B}} + \mathbf{b}) = z_i - \mu_{\mathcal{B}}$ cancels $\mathbf{b}$ identically! Hence `nn.Conv2d(..., bias=False)` or `nn.Linear(..., bias=False)` is standard before BatchNorm, as BN's own $\beta$ parameter already provides the learnable shift.

</details>
