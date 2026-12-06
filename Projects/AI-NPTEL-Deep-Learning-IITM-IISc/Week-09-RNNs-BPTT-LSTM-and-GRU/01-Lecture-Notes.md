# Week 09: Sequence Modeling — RNNs, BPTT, LSTM & GRU

> **Navigation:** [← Week 08](../Week-08-Modern-CNN-Architectures/01-Lecture-Notes.md) | [Course Home](../README.md) | [Quiz & Solutions →](./02-Weekly-Quiz-and-Solutions.md) | [Python Lab →](./week09_rnn_lstm.py)

## 1. Beginner Intuition
Sequential data (text, audio, time series) has variable length and temporal dependencies. **Recurrent Neural Networks (RNNs)** share the same weights across every time step $t$ via a hidden state $\mathbf{h}_t$, while **LSTMs** and **GRUs** add gated memory highways so gradients survive long sequences.

## 2. Core Mathematics

### 2.1 Vanilla RNN & BPTT Vanishing/Exploding Gradients
$$\mathbf{h}_t = \tanh(\mathbf{W}_{hh}\mathbf{h}_{t-1} + \mathbf{W}_{xh}\mathbf{x}_t + \mathbf{b}_h).$$
Backpropagating from step $T$ to step $k$ multiplies $T - k$ Jacobians:
$$\frac{\partial \mathbf{h}_T}{\partial \mathbf{h}_k} = \prod_{t=k+1}^T \text{diag}(1 - \mathbf{h}_t^2)\mathbf{W}_{hh}^\top.$$
If the largest singular value $\sigma_{\max}(\mathbf{W}_{hh}) < 1$, gradients **vanish**; if $> 1$, they **explode** (mitigated by **gradient norm clipping**).

### 2.2 LSTM (4-Gate Cell Highway)
$$f_t = \sigma(\mathbf{W}_f[\mathbf{h}_{t-1}, \mathbf{x}_t] + \mathbf{b}_f), \quad i_t = \sigma(\mathbf{W}_i[\mathbf{h}_{t-1}, \mathbf{x}_t] + \mathbf{b}_i), \quad o_t = \sigma(\mathbf{W}_o[\mathbf{h}_{t-1}, \mathbf{x}_t] + \mathbf{b}_o),$$
$$\tilde{\mathbf{c}}_t = \tanh(\mathbf{W}_c[\mathbf{h}_{t-1}, \mathbf{x}_t] + \mathbf{b}_c), \quad \mathbf{c}_t = f_t \odot \mathbf{c}_{t-1} + i_t \odot \tilde{\mathbf{c}}_t, \quad \mathbf{h}_t = o_t \odot \tanh(\mathbf{c}_t).$$
**GRU** merges cell and hidden state into $\mathbf{h}_t$ using only **2 gates** (reset $r_t$ and update $z_t$), using $25\%$ fewer parameters!

---

## 3. Step-by-Step "Trivial" Details Explained
1. **How many parameters are in a single-layer LSTM with input dim $d$ and hidden dim $h$?**
   There are $4$ gates/candidates ($f, i, o, \tilde{c}$), each taking $[\mathbf{h}_{t-1}, \mathbf{x}_t]$ of size $h + d$ plus bias:
   $$\text{Params}_{\text{LSTM}} = 4 \times \big(h(h + d) + h\big) = 4h(h + d + 1).$$
   For GRU ($3$ projections: $r, z, \tilde{h}$): $3h(h + d + 1)$.
2. **Why does gradient clipping fix exploding gradients but NOT vanishing gradients?**
   Clipping scales down a huge gradient vector $\mathbf{g} \leftarrow \frac{c}{\|\mathbf{g}\|}\mathbf{g}$ when $\|\mathbf{g}\| > c$. When gradients **vanish** ($\|\mathbf{g}\| \approx 10^{-10}$), clipping does nothing — you need an **additive** cell highway ($\mathbf{c}_t = f_t \odot \mathbf{c}_{t-1} + \dots$).
