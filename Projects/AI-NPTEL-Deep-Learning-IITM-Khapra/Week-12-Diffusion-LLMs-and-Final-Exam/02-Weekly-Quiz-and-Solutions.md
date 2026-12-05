# Week 12: Weekly Quiz & Final Comprehensive Exam

> **Topic:** DDPM, LoRA, KV Cache, FlashAttention, and Course-Wide Synthesis (Weeks 01–12)  
> **Instructions:** Solve all 6 questions before expanding the solutions.

---

### Question 1
In **LoRA** ($\mathbf{h} = W_0\mathbf{x} + \frac{\alpha}{r} B A \mathbf{x}$), why is $B$ initialized to $\mathbf{0}$ while $A$ is initialized randomly (e.g., Kaiming/Gaussian), rather than initializing *both* $A = \mathbf{0}$ and $B = \mathbf{0}$?
- (A) Because $B = 0$ and $A \sim \mathcal{N}$ ensures $\Delta W = 0$ at step 0 while allowing non-zero gradients to $B$ (if both were $0$, both gradients would be $0$).
- (B) Because PyTorch cannot invert a zero matrix $A$.
- (C) Because $A = 0$ causes division by zero in $\frac{\alpha}{r}$.
- (D) Because $B$ is never updated during training.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(A)**

**Step-by-Step Explanation:**
Let $\mathbf{g} = \frac{\partial \mathcal{L}}{\partial \mathbf{h}}$. By chain rule, $\frac{\partial \mathcal{L}}{\partial B} \propto \mathbf{g} (A\mathbf{x})^T$ and $\frac{\partial \mathcal{L}}{\partial A} \propto B^T \mathbf{g} \mathbf{x}^T$. If $A = \mathbf{0}$ and $B = \mathbf{0}$, both gradients are identically zero! Setting $B = \mathbf{0}$ and $A \neq \mathbf{0}$ keeps $\Delta W = BA = \mathbf{0}$ at initialization (preserving pre-trained behavior) while giving $B$ a non-zero gradient on step 1, which then activates $A$'s gradient on step 2.

</details>

---

### Question 2 (Numerical)
In a **DDPM** forward diffusion process, at timestep $t$ the cumulative product is $\bar{\alpha}_t = 0.36$. Given a clean data value $x_0 = 2.0$ and standard normal noise $\epsilon = -0.5$, compute $x_t$ using the closed-form marginal.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **`0.8`**

**Step-by-Step Explanation:**
Using $x_t = \sqrt{\bar{\alpha}_t}\, x_0 + \sqrt{1 - \bar{\alpha}_t}\, \epsilon$:

$$
x_t = \sqrt{0.36}(2.0) + \sqrt{1 - 0.36}(-0.5) = 0.6(2.0) + \sqrt{0.64}(-0.5) = 1.2 + 0.8(-0.5) = 1.2 - 0.4 = 0.8
$$

</details>

---

### Question 3 (Numerical)
A weight matrix $W_0 \in \mathbb{R}^{1024 \times 2048}$ is adapted using **LoRA** with rank $r = 8$. What percentage of $W_0$'s parameter count does the LoRA adapter ($A$ and $B$ combined) represent? *(Round to 2 decimal places.)*

<details>
<summary>Show Solution</summary>

**Correct Answer:** **`1.17%`**

**Step-by-Step Explanation:**
- Original parameters in $W_0$: $1024 \times 2048 = 2,097,152$.
- LoRA parameters ($A \in \mathbb{R}^{8 \times 2048}, B \in \mathbb{R}^{1024 \times 8}$): $8 \times (1024 + 2048) = 8 \times 3072 = 24,576$.
- Percentage: $\frac{24,576}{2,097,152} \times 100\% \approx 1.1719\% \approx 1.17\%$.

</details>

---

### Question 4 (Numerical)
An LLM has $n_{\text{layers}} = 24$, $n_{\text{kv\_heads}} = 4$ (Grouped Query Attention), $d_{\text{head}} = 128$, and uses `bf16` (`2 bytes` per element). For batch size $B = 2$ and sequence length $T = 1024$, how many **MiB** ($1 \text{ MiB} = 2^{20}$ bytes) does the KV Cache occupy?

<details>
<summary>Show Solution</summary>

**Correct Answer:** **`96 MiB`**

**Step-by-Step Explanation:**

$$
\text{Bytes} = 2\text{ (K\&V)} \times 24 \times 4 \times 128 \times 1024 \times 2\text{ (batch)} \times 2\text{ (bytes)}
$$

Notice $1024 \times 1024 = 2^{20} = 1\text{ MiB}$! Grouping factors of $1024$:

$$
\text{Bytes} = (2 \times 24 \times 4 \times 2 \times 2) \times (128 \times 1024) = (768) \times (128 \times 1024)
$$

Wait—let's factor $2^{20} = 1024 \times 1024$:
$128 \times 2 \times 2 \times 2 = 1024$, so:

$$
\text{MiB} = \frac{2 \times 24 \times 4 \times 128 \times 1024 \times 2 \times 2}{1024 \times 1024} = \frac{2 \times 24 \times 4 \times 128 \times 4}{1024} = \frac{24 \times 4 \times 1024}{1024} = 96\text{ MiB}
$$

</details>

---

### Question 5 (Synthesis — FlashAttention)
How does **FlashAttention** reduce attention memory from $O(T^2)$ to $O(T)$ without any approximation?
- (A) By dropping $90\%$ of the tokens randomly.
- (B) By tiling $Q, K, V$ into fast on-chip SRAM and computing **online Softmax** block-by-block without ever writing the $T \times T$ attention matrix to slow HBM; during backprop it recomputes attention blocks on the fly.
- (C) By replacing Softmax with ReLU.
- (D) By compressing $K, V$ with PCA.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
Standard attention writes the $T \times T$ score and probability matrices to GPU HBM (slow main memory), creating both an $O(T^2)$ memory bottleneck and memory-bandwidth bottleneck. FlashAttention fuses the matmul-softmax-matmul into a single CUDA kernel using SRAM tiling and online running max/sum rescaling, giving exact results with $O(T)$ HBM memory.

</details>

---

### Question 6 (Course-Wide Synthesis)
Which pairing of **(Problem $\to$ Solution)** from Weeks 01–12 is **INCORRECT**?
- (A) Single Perceptron cannot solve XOR $\to$ Multi-Layer Perceptron with nonlinear activations
- (B) Sigmoid saturation & vanishing gradients in deep MLPs $\to$ ReLU + He Initialization + ResNet skip connections
- (C) RNN sequential bottleneck & $O(T)$ path length $\to$ Self-Attention + Positional Encodings
- (D) Ill-conditioned Hessian oscillations in SGD $\to$ Removing all momentum and increasing learning rate $\eta$

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(D)**

**Step-by-Step Explanation:**
Removing momentum and increasing $\eta$ *worsens* oscillations in ill-conditioned valleys (and diverges once $\eta \ge 2/\lambda_{\max}$). Ill-conditioned curvature is solved by **Momentum / NAG** and adaptive per-coordinate scaling (**RMSProp / Adam / AdamW**).

</details>
