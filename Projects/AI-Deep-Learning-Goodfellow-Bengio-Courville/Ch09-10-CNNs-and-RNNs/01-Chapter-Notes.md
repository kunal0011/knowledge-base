# Chapters 9–10: Convolutional Networks & Sequence Modeling (RNNs / LSTMs)

| Field | Details |
|---|---|
| **Module** | [Deep Learning — Goodfellow, Bengio & Courville](../README.md) |
| **Book Chapters** | Part II, Chapters 9–10 (Convolutional Networks, Sequence Modeling: Recurrent and Recursive Nets) |
| **Prerequisites** | [Ch 6–8: Feedforward, Regularization & Optimization](../Ch06-08-Feedforward-Regularization-and-Optimization/01-Chapter-Notes.md) |
| **Companion Lab** | [ch09_10_cnn_rnn.py](ch09_10_cnn_rnn.py) |
| **Solved Numericals** | [02-Solved-Numericals.md](02-Solved-Numericals.md) |
| **Key Concepts** | Cross-correlation, sparse interactions, parameter sharing, translation equivariance, BPTT, vanishing/exploding gradients, LSTM/GRU gating, teacher forcing |

---

## 1. Chapter Overview & Visual Architecture

Chapters 9 and 10 specialize neural architectures for grid-structured and sequential data via **parameter sharing**. Convolutional networks share small kernels across spatial coordinates to exploit local translation structure, while recurrent networks share transition weights across time steps and use gated cell states (LSTM/GRU) to preserve gradients over long horizons.

```mermaid
flowchart LR
    IMG["Spatial Input (B x C_in x H x W)"] --> CONV["Conv2D: Sparse Kernel + Sharing"]
    CONV --> POOL["Pooling: Local Translation Invariance"]
    SEQ["Sequence Input x^(t) in R^(B x d)"] --> CELL["Recurrent / LSTM Cell (Shared theta)"]
    CELL -->|"Hidden h^(t), Cell c^(t)"| CELL
    CELL --> OUT["Sequence Output y^(t)"]
```

---

## 2. Beginner Intuition ("Why This Exists")

- **CNNs (Ch 9):** Share parameters across *space* using three key ideas: **sparse interactions** (small kernels), **parameter sharing** (same weights everywhere), and **equivariant representations** (shifting the input shifts the feature map).
- **RNNs (Ch 10):** Share parameters across *time*! A single recurrent cell processes sequences of arbitrary length by maintaining a hidden state $\mathbf{h}^{(t)} = f(\mathbf{h}^{(t-1)}, \mathbf{x}^{(t)}; \mathbf{\theta})$.

---

## 3. Core Mathematics & Derivations

### 3.1 Discrete Convolution vs. Cross-Correlation

For input tensor $\mathbf{I} \in \mathbb{R}^{B \times C_{\text{in}} \times H \times W}$ and kernel $\mathbf{K} \in \mathbb{R}^{C_{\text{out}} \times C_{\text{in}} \times k_h \times k_w}$, deep learning frameworks implement "convolution" as **cross-correlation** (without flipping the kernel):

$$
S(i, j) = (I * K)(i, j) = \sum_m \sum_n I(i + m, j + n) K(m, n).
$$

With stride $s$ and padding $p$, output spatial height is $H_{\text{out}} = \lfloor \frac{H + 2p - k_h}{s} \rfloor + 1$.

- **Pooling:** Max/average pooling makes representations approximately **invariant** to small local translations.

### 3.2 Backpropagation Through Time (BPTT) & Vanishing/Exploding Gradients

For a linear recurrence $\mathbf{h}^{(t)} = \mathbf{W}^\top \mathbf{h}^{(t-1)}$ with $\mathbf{h}^{(t)} \in \mathbb{R}^{d_h}$ and $\mathbf{W} \in \mathbb{R}^{d_h \times d_h}$, unrolling $T$ steps gives $\mathbf{h}^{(T)} = (\mathbf{W}^T)^\top \mathbf{h}^{(0)}$. If $\mathbf{W} = \mathbf{Q}\mathbf{\Lambda}\mathbf{Q}^{-1}$, then $\mathbf{W}^T = \mathbf{Q}\mathbf{\Lambda}^T \mathbf{Q}^{-1}$:
- Eigenvalues $|\lambda_i| < 1$ vanish exponentially ($\lambda_i^T \to 0$).
- Eigenvalues $|\lambda_i| > 1$ explode exponentially ($\lambda_i^T \to \infty$).

### 3.3 Long Short-Term Memory (LSTM) Gating

Instead of multiplying the hidden state by $\mathbf{W}$ at every step, an LSTM maintains a **cell state** $\mathbf{c}^{(t)} \in \mathbb{R}^{B \times d_h}$ with an **additive** self-loop controlled by forget gate $\mathbf{f}^{(t)} \in (0,1)^{B \times d_h}$, input gate $\mathbf{g}^{(t)} \in (0,1)^{B \times d_h}$, and output gate $\mathbf{q}^{(t)} \in (0,1)^{B \times d_h}$:

$$
\mathbf{c}^{(t)} = \mathbf{f}^{(t)} \odot \mathbf{c}^{(t-1)} + \mathbf{g}^{(t)} \odot \tilde{\mathbf{c}}^{(t)}, \qquad \mathbf{h}^{(t)} = \mathbf{q}^{(t)} \odot \tanh(\mathbf{c}^{(t)}).
$$

### 3.4 Step-by-Step "Trivial" Details Explained

1. **Why do RNN gradients vanish/explode while LSTM gradients survive?**
   In a vanilla RNN, $\frac{\partial \mathbf{h}^{(t)}}{\partial \mathbf{h}^{(t-1)}} = \text{diag}(1 - \tanh^2(\cdot))\mathbf{W}^\top$. Multiplying this matrix $100$ times shrinks or blows up norms exponentially. In an LSTM, $\frac{\partial c^{(t)}}{\partial c^{(t-1)}} = f^{(t)}$: when the forget gate $f^{(t)} \approx 1$, gradients flow through $100$ steps with almost no decay!
2. **What is Teacher Forcing?**
   During training of an autoregressive sequence model, instead of feeding the model's *own* noisy prediction $\hat{\mathbf{y}}^{(t-1)}$ into step $t$, we feed the **ground-truth target** $\mathbf{y}^{(t-1)}$ so training converges faster and avoids compounding errors early on.
3. **Why use orthogonal or identity initialization in RNNs?**
   An orthogonal matrix $\mathbf{W}$ has all singular values $= 1$ ($|\lambda_i| = 1$), keeping $\Vert \mathbf{W}^T \mathbf{v} \Vert_2 = \Vert \mathbf{v} \Vert_2$ at initialization so gradients neither vanish nor explode!

---

## 4. Algorithms, Failure Modes & Edge Cases

### 4.1 Truncated BPTT

For long sequences ($T \gg 100$):
1. Partition the sequence into chunks of length $\tau$ (e.g., $\tau = 32$ or $64$).
2. Forward-propagate hidden state $\mathbf{h}^{(t)}$ across chunk boundaries.
3. Detach $\mathbf{h}^{(t-\tau)}$ from the autograd graph at each chunk boundary so backward passes cost $O(\tau)$ memory and compute instead of $O(T)$.

### 4.2 Failure Modes & Edge Cases

- **Exposure Bias (Teacher Forcing Mismatch):** Training solely with ground-truth $\mathbf{y}^{(t-1)}$ leaves the model unprepared for its own prediction errors at inference time. Mitigate with scheduled sampling or beam search.
- **Forget Gate Bias Initialization:** Initializing LSTM forget gate bias to $0$ yields $f^{(t)} \approx 0.5$ at step $0$, causing $0.5^T$ decay immediately. Initialize forget gate bias to $+1$ or $+2$ so $f^{(t)} \approx 1$ early in training.
- **Conv Padding & Boundary Artifacts:** Zero-padding (`same` mode) introduces artificial zero-edges at image borders, which can bias edge detectors; reflection/replication padding avoids this when boundary fidelity matters.
- **Exploding Gradients in BPTT:** Even with LSTMs, long sequences or large learning rates can trigger gradient spikes; always pair RNN/LSTM training with global norm gradient clipping.

---

## 5. Lab & Companion Walkthrough

- **Companion Lab ([ch09_10_cnn_rnn.py](ch09_10_cnn_rnn.py)):** Computes 1D cross-correlation in `valid` and `same` modes, demonstrates exponential decay vs. explosion of $w^T$ in a scalar RNN, and executes a single forward step of a scalar LSTM cell.
- **Solved Numericals ([02-Solved-Numericals.md](02-Solved-Numericals.md)):** Works out 1D cross-correlation outputs, $0.8^{20}$ vs. $1.25^{20}$ gradient scaling, and exact LSTM gate arithmetic by hand.

---

## 6. Summary, Key Takeaways & Navigation

- **CNNs exploit spatial locality:** Sparse kernels and weight sharing cut parameters from $O(H^2 W^2)$ to $O(k^2 C_{\text{in}} C_{\text{out}})$ while preserving translation equivariance.
- **Vanilla RNNs suffer from $\mathbf{W}^T$ spectrum:** Eigenvalues off the unit circle cause exponential vanishing or explosion across time.
- **LSTMs solve long-range credit assignment:** Additive cell-state updates $\mathbf{c}^{(t)}$ create a gradient highway controlled by the forget gate.

← [Previous: Ch 6–8 Feedforward, Regularization & Optimization](../Ch06-08-Feedforward-Regularization-and-Optimization/01-Chapter-Notes.md) | [Module Index](../README.md) | [Next: Ch 11–12 Practical Methodology & Applications](../Ch11-12-Methodology-and-Applications/01-Chapter-Notes.md) →
