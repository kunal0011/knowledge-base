# Week 10: Attention, Seq2Seq & Transformers

> **Navigation:** [← Week 09](../Week-09-RNNs-BPTT-LSTM-and-GRU/01-Lecture-Notes.md) | [Course Home](../README.md) | [Quiz & Solutions →](./02-Weekly-Quiz-and-Solutions.md) | [Python Lab →](./week10_transformers.py)

## 1. Beginner Intuition
Classic Seq2Seq compresses an entire source sentence into **one fixed-size vector**, creating a severe bottleneck on long sentences. **Attention** lets the decoder look directly at *every* source token dynamically — and **Transformers** drop recurrence completely, using **Multi-Head Self-Attention** to connect all tokens in parallel in $O(1)$ path length!

## 2. Core Mathematics

### 2.1 Bahdanau (Additive) vs. Luong / Transformer (Dot-Product) Attention
- **Bahdanau:** $e_{ij} = \mathbf{v}_a^\top \tanh(\mathbf{W}_a \mathbf{s}_{i-1} + \mathbf{U}_a \mathbf{h}_j)$.
- **Scaled Dot-Product (Vaswani et al., 2017):**
  $$\text{Attention}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) = \text{softmax}\!\left(\frac{\mathbf{Q}\mathbf{K}^\top}{\sqrt{d_k}} + \mathbf{M}\right)\mathbf{V}.$$
- **Multi-Head Attention:** $H$ parallel heads with $d_k = d_{\text{model}}/H$, concatenated and projected by $\mathbf{W}_O$.

### 2.2 Sinusoidal & Rotary Positional Encodings
- **Sinusoidal:** $\text{PE}_{(pos, 2i)} = \sin(pos / 10000^{2i/d})$, $\text{PE}_{(pos, 2i+1)} = \cos(pos / 10000^{2i/d})$.
- **Self-Attention vs. RNN Complexity:** Self-attention takes $O(T^2 d)$ FLOPs and **$O(1)$ sequential steps** (fully parallel across $T$), whereas RNNs take $O(T d^2)$ FLOPs and **$O(T)$ sequential steps**.

---

## 3. Step-by-Step "Trivial" Details Explained
1. **Why divide by $\sqrt{d_k}$ in Scaled Dot-Product Attention?**
   If entries of $\mathbf{q}, \mathbf{k}$ have mean $0$ and variance $1$, their dot product has variance $d_k$. Dividing by $\sqrt{d_k}$ restores unit variance so softmax does not saturate into tiny gradients!
2. **Why does Decoder Self-Attention need a causal mask while Encoder Self-Attention does not?**
   The Encoder sees the entire input prompt at once (bidirectional). The Decoder generates tokens left-to-right; during parallel training, causal masking prevents token $t$ from cheating by looking at future tokens $> t$.
