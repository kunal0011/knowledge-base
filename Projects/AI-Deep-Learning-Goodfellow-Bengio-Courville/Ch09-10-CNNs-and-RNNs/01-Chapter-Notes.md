# Chapters 9–10: Convolutional Networks & Sequence Modeling (RNNs / LSTMs)

## 1. Beginner Intuition
- **CNNs (Ch 9):** Share parameters across *space* using three key ideas: **sparse interactions** (small kernels), **parameter sharing** (same weights everywhere), and **equivariant representations** (shifting the input shifts the feature map).
- **RNNs (Ch 10):** Share parameters across *time*! A single recurrent cell processes sequences of arbitrary length by maintaining a hidden state $\mathbf{h}^{(t)} = f(\mathbf{h}^{(t-1)}, \mathbf{x}^{(t)}; \boldsymbol{\theta})$.

## 2. Core Mathematics

### 2.1 Discrete Convolution vs. Cross-Correlation
In deep learning frameworks, "convolution" is usually **cross-correlation** (without flipping the kernel):
$$S(i, j) = (I * K)(i, j) = \sum_m \sum_n I(i + m, j + n) K(m, n).$$
**Pooling:** Max/average pooling makes representations approximately **invariant** to small local translations.

### 2.2 Backpropagation Through Time (BPTT) & Vanishing/Exploding Gradients
For linear recurrence $\mathbf{h}^{(t)} = \mathbf{W}^\top \mathbf{h}^{(t-1)}$, unrolling $T$ steps gives $\mathbf{h}^{(T)} = (\mathbf{W}^T)^\top \mathbf{h}^{(0)}$.
If $\mathbf{W} = \mathbf{Q}\boldsymbol{\Lambda}\mathbf{Q}^{-1}$, then $\mathbf{W}^T = \mathbf{Q}\boldsymbol{\Lambda}^T \mathbf{Q}^{-1}$:
- Eigenvalues $|\lambda_i| < 1$ vanish exponentially ($\lambda_i^T \to 0$).
- Eigenvalues $|\lambda_i| > 1$ explode exponentially ($\lambda_i^T \to \infty$).

### 2.3 Long Short-Term Memory (LSTM) Gating
Instead of multiplying the hidden state by $\mathbf{W}$ at every step, an LSTM maintains a **cell state** $c^{(t)}$ with an **additive** self-loop controlled by forget gate $f^{(t)}$ and input gate $g^{(t)}$:
$$c^{(t)} = f^{(t)} \odot c^{(t-1)} + g^{(t)} \odot \tilde{c}^{(t)}, \qquad h^{(t)} = q^{(t)} \odot \tanh(c^{(t)}).$$

---

## 3. Step-by-Step "Trivial" Details Explained
1. **Why do RNN gradients vanish/explode while LSTM gradients survive?**
   In a vanilla RNN, $\frac{\partial \mathbf{h}^{(t)}}{\partial \mathbf{h}^{(t-1)}} = \text{diag}(1 - \tanh^2(\cdot))\mathbf{W}^\top$. Multiplying this matrix $100$ times shrinks or blows up norms exponentially. In an LSTM, $\frac{\partial c^{(t)}}{\partial c^{(t-1)}} = f^{(t)}$: when the forget gate $f^{(t)} \approx 1$, gradients flow through $100$ steps with almost no decay!
2. **What is Teacher Forcing?**
   During training of an autoregressive sequence model, instead of feeding the model's *own* noisy prediction $\hat{\mathbf{y}}^{(t-1)}$ into step $t$, we feed the **ground-truth target** $\mathbf{y}^{(t-1)}$ so training converges faster and avoids compounding errors early on.
3. **Why use **orthogonal** or **identity** initialization in RNNs?**
   An orthogonal matrix $\mathbf{W}$ has all singular values $= 1$ ($|\lambda_i| = 1$), keeping $\|\mathbf{W}^T \mathbf{v}\| = \|\mathbf{v}\|$ at initialization so gradients neither vanish nor explode!
