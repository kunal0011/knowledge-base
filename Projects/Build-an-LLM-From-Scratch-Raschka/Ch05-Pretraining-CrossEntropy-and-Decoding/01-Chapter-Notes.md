# Chapter 5: Pretraining, Optimization Schedules, Scaling Laws & Decoding (Deep Dive)

## 1. Beginner Intuition
Training an LLM is not just calling `loss.backward()`. You must stabilize early steps with **learning rate warmup**, prevent gradient spikes with **global norm clipping**, decay weights cleanly with **AdamW**, size model vs. tokens using **Chinchilla Scaling Laws**, and shape output distributions at inference with **Temperature, Top-$k$, and Top-$p$**.

## 2. Core Mathematics

### 2.1 AdamW & Cosine LR Schedule with Linear Warmup
Given warmup steps $T_w$, total steps $T_{\max}$, peak LR $\eta_{\max}$, min LR $\eta_{\min} \approx 0.1 \eta_{\max}$:
$$\eta_t = \begin{cases} \eta_{\max}\frac{t}{T_w} & t \le T_w, \\ \eta_{\min} + \frac{1}{2}(\eta_{\max} - \eta_{\min})\left(1 + \cos\!\left(\pi \frac{t - T_w}{T_{\max} - T_w}\right)\right) & t > T_w. \end{cases}$$
**Global Gradient Norm Clipping:** Compute $G = \sqrt{\sum_p \|\nabla_p \mathcal{L}\|_2^2}$. If $G > c$ (typically $c = 1.0$), multiply every gradient by $\frac{c}{G}$ — preserving the exact direction of the joint gradient vector!

### 2.2 Chinchilla Compute-Optimal Scaling Laws (Hoffmann et al., 2022)
Loss follows a power law $L(N, D) = E + \frac{A}{N^\alpha} + \frac{B}{D^\beta}$ ($\alpha \approx 0.34, \beta \approx 0.28$). Under fixed FLOP budget $C = 6ND$:
$$N_{\text{opt}} \propto C^{0.50}, \qquad D_{\text{opt}} \propto C^{0.50} \implies D_{\text{opt}} \approx 20 N_{\text{opt}}.$$
(Note: Modern inference-heavy models like Llama-3 intentionally **overtrain** far beyond $20N$, e.g. $15\text{T}$ tokens on $8\text{B}$ params $\approx 1875N$, to make inference cheaper!)

### 2.3 Decoding Strategies: Beam Search vs. Sampling
- **Greedy / Beam Search:** Maximizes sequence probability $\prod_t P(y_t \mid y_{<t})$, which paradoxically causes **degenerate repetition** on open-ended text.
- **Temperature + Top-$k$ + Top-$p$ (Nucleus):** Filter tail noise by keeping the smallest set $V^{(p)}$ with $\sum_{w \in V^{(p)}} P(w) \ge p$, then sample from the renormalized truncated distribution.

---

## 3. Step-by-Step "Trivial" Details Explained
1. **Why do we use *linear warmup* at the start of LLM training?**
   At step $0$, Adam's second-moment buffer $\mathbf{v}_t$ is cold and noisy, and weights are random. Taking full-size steps $\eta_{\max}$ in early iterations causes attention logits to explode and gradients to spike; warming up over $0.5\%$–$2\%$ of steps lets Adam's variance estimates stabilize first!
2. **Why clip by *global* gradient norm instead of clipping each parameter's gradient independently?**
   Clipping each tensor independently distorts the relative magnitudes between layers (changing the descent direction!). Global norm clipping scales *every* gradient by the same scalar $\frac{c}{G} < 1$, keeping the exact steepest-descent direction.
3. **Why is Perplexity $= \exp(\mathcal{L}_{\text{CE}})$ meaningful across tokenizers? Wait — IS it?**
   **Careful!** Perplexity per token depends on tokenizer granularity (a model with larger tokens has higher per-token loss even at the same bit-per-character compression). To compare models with *different* tokenizers fairly, convert to **bits per byte (BPB)**: $\frac{\mathcal{L}_{\text{CE}} \cdot N_{\text{tokens}}}{N_{\text{bytes}} \cdot \ln 2}$!
