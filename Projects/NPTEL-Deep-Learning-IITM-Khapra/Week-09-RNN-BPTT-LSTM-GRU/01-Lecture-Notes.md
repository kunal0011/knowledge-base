# Week 09: Recurrent Neural Networks (RNNs), BPTT, LSTM, and GRU

> **Course:** Deep Learning (IIT Madras — Prof. Mitesh Khapra NPTEL Style)  
> **Prerequisites:** [Week 08: CNNs & ResNets](../Week-08-CNNs-and-ResNets/01-Lecture-Notes.md)  
> **Companion Lab:** [week09_rnn_lstm_pytorch.py](week09_rnn_lstm_pytorch.py)

---

## 1. Intuition & Motivation (101 Story)

Suppose you are reading a mystery novel: *"The thief who stole the diamond from the museum last Tuesday **was**..."*
To predict the next word, you need to remember **"thief"** (singular $\implies$ *was*, not *were*) from 10 words ago. A feedforward MLP has a fixed input size and no memory across time.

A **Recurrent Neural Network (RNN)** maintains a **hidden state** $\mathbf{h}_t$ that acts as a running summary of everything seen so far, sharing the *exact same* weights $(W_{hh}, W_{xh})$ across every time step $t$:

$$
\mathbf{h}_t = \tanh(W_{hh}\mathbf{h}_{t-1} + W_{xh}\mathbf{x}_t + \mathbf{b}_h)
$$

However, vanilla RNNs suffer from a fatal flaw: when backpropagating across 50 time steps, multiplying by $W_{hh}^T$ 50 times causes gradients to **vanish** (forgetting long-term dependencies like "thief") or **explode**! **LSTM** and **GRU** fix vanishing gradients by introducing a **constant-error-carousel (additive cell state)** controlled by learnable gates.

---

## 2. Key Idea & Geometric Interpretation

### 2.1 Why Vanilla RNNs Forget: Repeated Matrix Multiplication
When you unroll an RNN for $T$ steps, it behaves like a $T$-layer deep network that **shares the exact same weight matrix $W_{hh}$** at every layer!
- If the largest singular value $\sigma_{\max}(W_{hh}) < 1$, gradients shrink exponentially as $\sigma_{\max}^T \to 0$ (**vanishing gradient** $\implies$ model can only learn short-range dependencies).
- If $\sigma_{\max}(W_{hh}) > 1$, gradients blow up as $\sigma_{\max}^T \to \infty$ (**exploding gradient** $\implies$ solved by **Gradient Clipping**).

### 2.2 LSTM's Additive Highway (Like ResNets in Time!)
Look at the **LSTM cell state** update:

$$
\mathbf{c}_t = \mathbf{f}_t \odot \mathbf{c}_{t-1} + \mathbf{i}_t \odot \tilde{\mathbf{c}}_t
$$

Compare this to ResNet ($\mathbf{x}_{l+1} = \mathbf{x}_l + \mathcal{F}(\mathbf{x}_l)$)! When the **forget gate** $\mathbf{f}_t \approx \mathbf{1}$ and $\mathbf{i}_t \approx \mathbf{0}$, $\mathbf{c}_t \approx \mathbf{c}_{t-1}$ copies information across 100+ time steps with **zero** matrix multiplication by $W_{hh}$, creating an uninterrupted **gradient highway** through time!

---

## 3. Mathematical Formulation & Complete Derivations

### 3.1 Backpropagation Through Time (BPTT) & Vanishing/Exploding Proof
Let $\mathbf{h}_t = \tanh(\mathbf{a}_t)$ with $\mathbf{a}_t = W_{hh}\mathbf{h}_{t-1} + W_{xh}\mathbf{x}_t + \mathbf{b}_h$, and total sequence loss $\mathcal{L} = \sum_{t=1}^T \mathcal{L}_t$.
To update $W_{hh}$ from a late loss $\mathcal{L}_T$ back to step $k \ll T$, the chain rule expands over the temporal path:

$$
\frac{\partial \mathcal{L}_T}{\partial \mathbf{h}_k} = \frac{\partial \mathcal{L}_T}{\partial \mathbf{h}_T} \prod_{t=k+1}^T \frac{\partial \mathbf{h}_t}{\partial \mathbf{h}_{t-1}}
$$

What is the one-step Jacobian $\frac{\partial \mathbf{h}_t}{\partial \mathbf{h}_{t-1}}$?

$$
\frac{\partial \mathbf{h}_t}{\partial \mathbf{h}_{t-1}} = \text{diag}\big(1 - \tanh^2(\mathbf{a}_t)\big) W_{hh}
$$

Substituting into the product over $T - k$ steps:

$$
\frac{\partial \mathcal{L}_T}{\partial \mathbf{h}_k} = \frac{\partial \mathcal{L}_T}{\partial \mathbf{h}_T} \prod_{t=k+1}^T \text{diag}\big(1 - \mathbf{h}_t^2\big) W_{hh}
$$

**Pascanu et al. (2013) Condition:** Let $\gamma = \max_t \|\text{diag}(1 - \mathbf{h}_t^2)\|_2 \le 1$.
- If $\sigma_{\max}(W_{hh}) < \frac{1}{\gamma}$ (for $\tanh$, $\gamma \le 1$, so $\sigma_{\max}(W_{hh}) < 1$), then $\left\|\frac{\partial \mathbf{h}_T}{\partial \mathbf{h}_k}\right\|_2 \le (\gamma \sigma_{\max})^{T-k} \to 0$ exponentially!
- If $\sigma_{\max}(W_{hh}) > 1$, the gradient norm can grow exponentially $\to \infty$.

**Gradient Norm Clipping:** To tame exploding gradients without changing gradient direction:

$$
\text{if } \|\mathbf{g}\|_2 > \tau: \quad \mathbf{g} \leftarrow \frac{\tau}{\|\mathbf{g}\|_2} \mathbf{g}
$$

### 3.2 LSTM Equations (Hochreiter & Schmidhuber, 1997)
Given input $\mathbf{x}_t \in \mathbb{R}^{d}$ and previous hidden state $\mathbf{h}_{t-1} \in \mathbb{R}^{h}$, concatenate $[\mathbf{h}_{t-1}; \mathbf{x}_t] \in \mathbb{R}^{h+d}$:

$$
\begin{aligned}
\mathbf{f}_t &= \sigma\big(W_f [\mathbf{h}_{t-1}; \mathbf{x}_t] + \mathbf{b}_f\big) & &\text{(Forget gate: what to erase from }\mathbf{c}_{t-1}\text{)} \\
\mathbf{i}_t &= \sigma\big(W_i [\mathbf{h}_{t-1}; \mathbf{x}_t] + \mathbf{b}_i\big) & &\text{(Input gate: what new candidate to write)} \\
\tilde{\mathbf{c}}_t &= \tanh\big(W_c [\mathbf{h}_{t-1}; \mathbf{x}_t] + \mathbf{b}_c\big) & &\text{(Candidate cell memory)} \\
\mathbf{o}_t &= \sigma\big(W_o [\mathbf{h}_{t-1}; \mathbf{x}_t] + \mathbf{b}_o\big) & &\text{(Output gate: what to expose to }\mathbf{h}_t\text{)} \\
\mathbf{c}_t &= \mathbf{f}_t \odot \mathbf{c}_{t-1} + \mathbf{i}_t \odot \tilde{\mathbf{c}}_t & &\text{(Additive cell state update)} \\
\mathbf{h}_t &= \mathbf{o}_t \odot \tanh(\mathbf{c}_t) & &\text{(Hidden state)}
\end{aligned}
$$

**Parameter Count of an LSTM:** 4 weight matrices of size $h \times (h + d)$ plus 4 bias vectors of size $h$:

$$
\text{Params}_{\text{LSTM}} = 4 \big(h(h + d) + h\big) = 4h(h + d + 1)
$$

### 3.3 GRU Equations (Cho et al., 2014)
GRU merges the cell and hidden states into $\mathbf{h}_t$ and uses only **2 gates** (Update $\mathbf{z}_t$, Reset $\mathbf{r}_t$), reducing parameters by 25%:

$$
\begin{aligned}
\mathbf{z}_t &= \sigma\big(W_z [\mathbf{h}_{t-1}; \mathbf{x}_t] + \mathbf{b}_z\big) & &\text{(Update gate: balances old vs. new)} \\
\mathbf{r}_t &= \sigma\big(W_r [\mathbf{h}_{t-1}; \mathbf{x}_t] + \mathbf{b}_r\big) & &\text{(Reset gate: how much past to ignore)} \\
\tilde{\mathbf{h}}_t &= \tanh\big(W [\mathbf{r}_t \odot \mathbf{h}_{t-1}; \mathbf{x}_t] + \mathbf{b}\big) & &\text{(Candidate hidden state)} \\
\mathbf{h}_t &= (1 - \mathbf{z}_t) \odot \mathbf{h}_{t-1} + \mathbf{z}_t \odot \tilde{\mathbf{h}}_t & &\text{(Convex interpolation)}
\end{aligned}
$$

**Parameter Count of a GRU:** $\text{Params}_{\text{GRU}} = 3h(h + d + 1)$.

---

## 4. Research Context & Landmark Papers

| Paper | Authors & Year | Key Contribution |
| :--- | :--- | :--- |
| **Long Short-Term Memory (LSTM)** | Hochreiter & Schmidhuber (1997) | Constant Error Carousel ($\mathbf{c}_t$) + multiplicative gates solved vanishing gradients. |
| **On the Difficulty of Training RNNs** | Pascanu et al. (2013) | Analyzed Jacobian spectral radius and popularized gradient norm clipping. |
| **Learning Phrase Representations (GRU)** | Cho et al. (2014) | Simplified LSTM to 2 gates with 25% fewer parameters. |

---

## 5. Worked Numericals

### Numerical 1: LSTM vs. GRU Parameter Count
For input dimension $d = 128$ and hidden size $h = 256$, compute the exact parameter counts of a single-layer Vanilla RNN, GRU, and LSTM (including biases).

**Solution:**
- **Vanilla RNN:** $h(h + d + 1) = 256(256 + 128 + 1) = 256 \times 385 = 98,560$.
- **GRU:** $3h(h + d + 1) = 3 \times 98,560 = 295,680$.
- **LSTM:** $4h(h + d + 1) = 4 \times 98,560 = 394,240$.

### Numerical 2: Gradient Norm Clipping
A parameter gradient vector is $\mathbf{g} = [6.0, 8.0]^T$ and the clipping threshold is $\tau = 5.0$. Compute the clipped gradient $\tilde{\mathbf{g}}$.

**Solution:**
1. $\|\mathbf{g}\|_2 = \sqrt{6^2 + 8^2} = \sqrt{100} = 10.0 > 5.0$.
2. Scale by $\frac{\tau}{\|\mathbf{g}\|_2} = \frac{5.0}{10.0} = 0.5$:

$$
\tilde{\mathbf{g}} = 0.5 \times [6.0, 8.0]^T = [3.0, 4.0]^T, \qquad \|\tilde{\mathbf{g}}\|_2 = 5.0
$$

---

### Numerical 3: Single-Step LSTM Cell & Hidden State Calculation

For a 1D LSTM cell ($h = 1$), suppose $c_{t-1} = 2.0$, gates evaluate to $f_t = 0.8, i_t = 0.5, o_t = 0.5$, and candidate $\tilde{c}_t = 0.8$. Compute $c_t$ and $h_t$ (given $\tanh(2.0) \approx 0.9640$).

**Solution:**
1. $c_t = f_t c_{t-1} + i_t \tilde{c}_t = 0.8(2.0) + 0.5(0.8) = 1.6 + 0.4 = \mathbf{2.0}$.
2. $h_t = o_t \tanh(c_t) = 0.5 \tanh(2.0) \approx 0.5(0.9640) = \mathbf{0.4820}$.

### Numerical 4: GRU Convex Interpolation

In a 1D GRU, $h_{t-1} = 4.0$, update gate $z_t = 0.25$, and candidate $\tilde{h}_t = 0.0$. Compute $h_t$.

**Solution:**

$$
h_t = (1 - z_t)h_{t-1} + z_t \tilde{h}_t = 0.75(4.0) + 0.25(0.0) = \mathbf{3.0}
$$

---

## 6. Common Pitfalls & Summary Checklist

- **Pitfall 1 — Forget Gate Bias Initialization:** Initializing $\mathbf{b}_f = \mathbf{0}$ sets $\mathbf{f}_t \approx 0.5$, causing memory to decay by $0.5^T$ at step 0! Always initialize forget gate bias $\mathbf{b}_f = \mathbf{1}$ (Jozefowicz et al., 2015) so $\mathbf{f}_t \approx 0.73$ and gradients flow early in training.
- **Pitfall 2 — Sequential Bottleneck:** Because $\mathbf{h}_t$ depends on $\mathbf{h}_{t-1}$, RNNs/LSTMs cannot parallelize across sequence length $T$ during training—motivating **Transformers** in Week 10!

**Checklist:**
- [ ] Derive the BPTT Jacobian product and Pascanu's vanishing/exploding condition.
- [ ] Write all 6 LSTM equations and 4 GRU equations from memory and compute parameter counts.
- [ ] Run [week09_rnn_lstm_pytorch.py](week09_rnn_lstm_pytorch.py) to compare Vanilla RNN vs. LSTM on long-range sequence copying.
