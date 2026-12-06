# Top High-Yield NPTEL Deep Learning Exam Question Bank (Weeks 01–12)

> **Navigation:** [← Course Home](./README.md)

A curated certification & GATE-DA/CS exam bank spanning all 12 weeks of **NPTEL Deep Learning (IITM–IISc)**.

---

## Section A: Foundations, MLPs & Backpropagation (Weeks 01–03)

### Q1 [NAT]
A linearly separable dataset has maximum input norm $R = 6$ and geometric margin $\gamma = 0.2$. What is the maximum number of Perceptron updates?
<details><summary>Answer</summary>$(R/\gamma)^2 = (6/0.2)^2 = 30^2 = \mathbf{900}$.</details>

### Q2 [MCQ]
Which 2-input Boolean function is **NOT** linearly separable?
- A) NAND
- B) NOR
- C) XOR
- D) IMPLY
<details><summary>Answer</summary>**C (XOR)**.</details>

### Q3 [NAT]
Compute the derivative $\sigma'(0)$ for the logistic sigmoid $\sigma(z) = \frac{1}{1+e^{-z}}$.
<details><summary>Answer</summary>$\sigma(0)(1-\sigma(0)) = 0.5 \times 0.5 = \mathbf{0.25}$.</details>

### Q4 [NAT]
For $\mathbf{a} = [2, 2, 2]$ and one-hot target $\mathbf{t} = [1, 0, 0]$, compute the cross-entropy loss $\mathcal{L} = -\sum_k t_k \ln \text{softmax}(\mathbf{a})_k$.
<details><summary>Answer</summary>All 3 logits are equal $\implies p_1 = 1/3 \implies \mathcal{L} = -\ln(1/3) = \ln 3 \approx \mathbf{1.0986}$.</details>

### Q5 [NAT]
Given $\nabla_{\mathbf{a}} \mathcal{L} = [1, -2]^\top$ and $\mathbf{h} = [5, 3]^\top$, compute $\nabla_{\mathbf{W}} \mathcal{L}$.
<details><summary>Answer</summary>$\begin{bmatrix} 5 & 3 \\ -10 & -6 \end{bmatrix}$.</details>

---

## Section B: Optimization, Regularization & Autoencoders (Weeks 04–06)

### Q6 [MCQ]
Why does Nesterov Accelerated Gradient (NAG) often converge faster with less oscillation than classical momentum?
- A) It computes the gradient at the look-ahead position $\mathbf{w}_t - \beta \mathbf{v}_{t-1}$.
- B) It uses second-order Hessian inversion.
<details><summary>Answer</summary>**A.**</details>

### Q7 [NAT]
A ReLU layer has $n_{\text{in}} = 800$. Under He normal initialization $\text{Var}(W) = \frac{2}{n_{\text{in}}}$, compute $\sigma_W$.
<details><summary>Answer</summary>$\sqrt{2/800} = \sqrt{1/400} = \mathbf{0.05}$.</details>

### Q8 [MCQ]
During `model.eval()` inference, where do BatchNorm's $\mu$ and $\sigma^2$ come from?
- A) Computed from the single test input.
- B) Running exponential moving averages tracked during training.
<details><summary>Answer</summary>**B.**</details>

### Q9 [NAT]
In Inverted Dropout with keep probability $p = 0.8$, active neurons during training are scaled by what factor?
<details><summary>Answer</summary>$1/p = 1/0.8 = \mathbf{1.25}$.</details>

### Q10 [MCQ]
A linear autoencoder with bottleneck $k < d$ trained with MSE learns the subspace of:
- A) Top-$k$ PCA eigenvectors
- B) ICA components
<details><summary>Answer</summary>**A.**</details>

---

## Section C: CNNs, Modern Vision & Sequence Models (Weeks 07–09)

### Q11 [NAT]
Input $128 \times 128 \times 3$, Conv2D with $16$ filters of $5 \times 5$, $P = 2$, $S = 2$. Compute $H_{\text{out}}$ and parameters.
<details><summary>Answer</summary>$H_{\text{out}} = \lfloor(128 + 4 - 5)/2\rfloor + 1 = 63 + 1 = \mathbf{64}$. Params $= (5\times 5\times 3 + 1)\times 16 = \mathbf{1216}$.</details>

### Q12 [NAT]
Compute parameter count of a Depthwise-Separable Conv ($K=3, C_{\text{in}}=32, C_{\text{out}}=64$, no bias).
<details><summary>Answer</summary>$(3\times 3\times 32) + (32\times 64) = 288 + 2048 = \mathbf{2336}$.</details>

### Q13 [MCQ]
Why do ResNet skip connections $\mathbf{y} = \mathcal{F}(\mathbf{x}) + \mathbf{x}$ solve the degradation problem in deep CNNs?
- A) They preserve an identity gradient path $\mathbf{I}$ back to early layers.
- B) They eliminate all non-linearities.
<details><summary>Answer</summary>**A.**</details>

### Q14 [NAT]
An LSTM has input dim $d = 20$ and hidden dim $h = 30$ (with 1 bias per gate). Compute total parameters.
<details><summary>Answer</summary>$4 \times 30 \times (30 + 20 + 1) = 120 \times 51 = \mathbf{6120}$.</details>

### Q15 [NAT]
A gradient $\mathbf{g} = [6, 8]$ is clipped to max norm $c = 5$. Compute $\tilde{\mathbf{g}}$.
<details><summary>Answer</summary>$\|\mathbf{g}\| = 10 > 5 \implies \tilde{\mathbf{g}} = \frac{5}{10}[6, 8] = \mathbf{[3, 4]}$.</details>

---

## Section D: Transformers, Generative Models & SSL (Weeks 10–12)

### Q16 [MCQ]
Why does Scaled Dot-Product Attention divide $\mathbf{Q}\mathbf{K}^\top$ by $\sqrt{d_k}$?
- A) To keep dot-product variance at $1$ and prevent softmax gradient saturation.
- B) To reduce $O(T^2)$ complexity to $O(T)$.
<details><summary>Answer</summary>**A.**</details>

### Q17 [NAT]
Compute $D_{\text{KL}}(\mathcal{N}(0, e) \,\|\, \mathcal{N}(0, 1))$ in 1D ($\mu=0, \sigma^2 = e$).
<details><summary>Answer</summary>$\frac{1}{2}(0 + e - 1 - \ln e) = \frac{e - 2}{2} \approx \mathbf{0.35914}$ nats.</details>

### Q18 [NAT]
In a GAN, if $p_{\text{data}} = p_g$ everywhere, what is the value of $V(D^*, G)$?
<details><summary>Answer</summary>$-\ln 4 \approx \mathbf{-1.38629}$.</details>

### Q19 [NAT]
In DDPM with $\beta_1 = 0.1, \beta_2 = 0.1$, compute $\bar{\alpha}_2$.
<details><summary>Answer</summary>$0.9 \times 0.9 = \mathbf{0.81}$.</details>

### Q20 [MCQ]
Which loss pulls augmented positive pairs together while pushing negative pairs apart on the hypersphere?
- A) InfoNCE (Contrastive Loss)
- B) Huber Loss
<details><summary>Answer</summary>**A.**</details>
