# Chapters 1–2: Tokenization, Embeddings & All Positional Encoding Variants (Deep Dive)

## 1. Beginner Intuition
Transformers are **permutation-equivariant sets** at heart: without positional information, `"Dog bites man"` and `"Man bites dog"` produce the exact same attention outputs!
Modern LLMs solve **what a token is** (Embeddings) and **where it sits** (Positional Encodings) using a rich family of designs that trade off parameter count, memory, and **length extrapolation** (training at $4\text{k}$ tokens and running at $128\text{k}$).

---

## 2. All Embedding Types

| Embedding Type | Formula / Mechanism | Parameters | Used In | Key Trade-off |
|---|---|---|---|---|
| **Token Embedding** | $\mathbf{e}_t = \mathbf{E}_{\text{tok}}[t] \in \mathbb{R}^d$ | $\|V\| \times d$ | All LLMs | Equivalent to one-hot $\times \mathbf{W}$; dominates param count in small LLMs |
| **Weight-Tied Output Head** | $\mathbf{z} = \mathbf{h}^{(L)}\mathbf{E}_{\text{tok}}^\top$ | $0$ extra | GPT-2, Gemma, Qwen-small | Saves $\|V\|d$ params; untied heads slightly better at $>7\text{B}$ scale |
| **Segment / Modality Emb.** | $\mathbf{x} += \mathbf{E}_{\text{seg}}[s]$ | $S \times d$ | BERT, Multimodal | Distinguishes `[USER]`/`[IMAGE]`/`[TEXT]` spans |
| **Factorized / Tied-Rank Emb.** | $\mathbf{E} = \mathbf{U}\mathbf{V}^\top$ ($r \ll d$) | $(\|V\|+d)r$ | ALBERT | Shrinks huge vocab tables when $d$ is large |

---

## 3. All Positional Encoding (PE) Variants

### 3.1 Absolute Learned PE (GPT-2, BERT)
Add a learned vector $\mathbf{p}_m = \mathbf{E}_{\text{pos}}[m]$ to token embedding $\mathbf{x}_m = \mathbf{e}_{t_m} + \mathbf{p}_m$.
- **Limitation:** Hard cutoff at $C_{\max}$ (e.g. $1024$); position $1025$ has never been trained!

### 3.2 Sinusoidal Absolute PE (Vaswani et al., 2017)
Fixed multi-frequency waves with $\omega_j = 10000^{-2j/d}$:
$$\text{PE}(m, 2j) = \sin(m \omega_j), \qquad \text{PE}(m, 2j+1) = \cos(m \omega_j).$$
- **Why?** A linear rotation matrix $T_k$ maps $\text{PE}(m) \to \text{PE}(m+k)$, so relative offsets are linearly representable, though dot products $\text{PE}(m)^\top \text{PE}(n)$ mix with semantic terms $\mathbf{e}_m^\top \mathbf{p}_n$.

### 3.3 Relative Position Bias (T5 / Shaw)
Add a learned scalar bias $b_{m-n}$ (bucketed by logarithmic distance) directly to attention logits:
$$S_{mn} = \frac{\mathbf{q}_m^\top \mathbf{k}_n}{\sqrt{d_h}} + b_{\text{bucket}(m - n)}.$$
- **Pros:** Strong length generalization; **Cons:** Breaks FlashAttention assumptions slightly and adds $O(T^2)$ bias lookups.

### 3.4 ALiBi (Attention with Linear Biases — Press et al., MPT / BLOOM)
No positional embeddings at the input at all! Subtract a **fixed, non-learned linear penalty** proportional to distance $|m - n|$ with head-specific slope $m_h = 2^{-8h/H}$:
$$S_{mn}^{(h)} = \frac{\mathbf{q}_m^{(h)\top} \mathbf{k}_n^{(h)}}{\sqrt{d_h}} - m_h \cdot (m - n) \qquad (m \ge n).$$
- **Pros:** Zero parameters, extrapolates cleanly beyond training length; **Cons:** Slightly weaker on very long-range exact retrieval ("needle in a haystack") than RoPE.

### 3.5 RoPE (Rotary Position Embedding — Llama, Qwen, Mistral, DeepSeek)
Instead of adding position to $\mathbf{x}$, **rotate** $\mathbf{Q}$ and $\mathbf{K}$ (never $\mathbf{V}$!) in $d_h / 2$ 2D subspaces using $\theta_j = \text{base}^{-2j/d_h}$:
$$(\mathbf{R}_{\Theta, m} \mathbf{q})^\top (\mathbf{R}_{\Theta, n} \mathbf{k}) = \mathbf{q}^\top \mathbf{R}_{\Theta, n - m} \mathbf{k}.$$
- **Long-Context RoPE Scaling ($L_{\text{train}} \to L_{\text{target}}$, scale $s = L_{\text{target}} / L_{\text{train}}$):**
  1. **Linear Position Interpolation (PI):** Replace $m \to m / s$. Keeps angles inside trained range, but crowds high-frequency (short-range) rotations together!
  2. **NTK-Aware Scaling:** Increase $\text{base} \to \text{base} \cdot s^{d_h/(d_h - 2)}$. Stretches low-frequency (long-range) dimensions more than high-frequency ones, preserving local token resolution!
  3. **YaRN (Yet another RoPE extensioN):** Splits dimensions into high-freq (no interpolation), mid-freq (ramp), and low-freq (linear interpolation) + scales attention temperature $\sqrt{1/t}$ to restore entropy!

---

## 4. Step-by-Step "Trivial" Details Explained
1. **Why does RoPE rotate $\mathbf{Q}$ and $\mathbf{K}$ in every layer, but NOT $\mathbf{V}$?**
   Because relative position $m - n$ only needs to modulate **how much** token $m$ attends to token $n$ (computed via $\mathbf{q}_m^\top \mathbf{k}_n$). Rotating $\mathbf{V}$ would corrupt the actual semantic content vectors flowing through the residual stream!
2. **Why does ALiBi use geometric slopes $2^{-8/H}, 2^{-16/H}, \dots, 2^{-8}$ across heads?**
   Steep slopes (e.g. $0.5$) force some heads to focus strictly on the last $2$–$5$ tokens (local syntax), while tiny slopes (e.g. $2^{-8} \approx 0.0039$) let other heads attend across thousands of tokens (global context)!
3. **Why does NTK-aware RoPE scaling beat simple Linear Position Interpolation without fine-tuning?**
   Linear PI divides *every* frequency by $s$, blurring the fine phase difference between adjacent tokens ($m$ vs. $m+1$) at high frequencies. NTK scaling increases `base`, which scales low frequencies (long distances) strongly while barely changing high frequencies ($\theta_0 = 1$ stays $1$!).
