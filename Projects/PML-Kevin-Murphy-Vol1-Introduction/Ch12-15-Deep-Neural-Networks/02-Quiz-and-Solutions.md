# Chapters 12–15: Quiz & Detailed Solutions

> **Topic:** GLMs (Canonical Link), MLPs, CNNs, RNNs & Transformers  
> **Instructions:** Solve all 4 questions before expanding the solutions.

---

### Question 1
For *any* Generalized Linear Model (Linear, Logistic, Softmax, Poisson) using its **canonical link** $\eta = \mathbf{w}^T\mathbf{x}$, what is the gradient of the negative log-likelihood for a single sample $(\mathbf{x}, y)$?
- (A) $(y - \mu)^2 \mathbf{x}$
- (B) $(\mu - y)\mathbf{x}$, where $\mu = \mathbb{E}[y \mid \mathbf{x}] = A'(\eta)$
- (C) $A''(\eta)\mathbf{x}$
- (D) $\frac{1}{\mu}\mathbf{x}$

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
Since $\text{NLL} = -\eta y + A(\eta) - \log h(y)$ and $\eta = \mathbf{w}^T\mathbf{x}$, $\nabla_{\mathbf{w}} \text{NLL} = (-y + A'(\eta))\mathbf{x} = (\mu - y)\mathbf{x}$.

</details>

---

### Question 2 (Numerical)
A Poisson GLM has $\eta = \mathbf{w}^T \mathbf{x} = \ln(3)$ and observed count $y = 5$, with $\mathbf{x} = [2, -1]^T$. What is $\nabla_{\mathbf{w}} \text{NLL}$?

<details>
<summary>Show Solution</summary>

**Correct Answer:** **`[-4, 2]`**

**Step-by-Step Explanation:**
Mean prediction $\mu = e^{\eta} = e^{\ln 3} = 3$. Gradient: $(\mu - y)\mathbf{x} = (3 - 5)[2, -1]^T = [-4, 2]^T$.

</details>

---

### Question 3
Which property makes **Scaled Dot-Product Self-Attention** parallelize across sequence length $T$ during training, unlike an **LSTM**?
- (A) Attention has $O(T)$ sequential depth.
- (B) Attention computes all $T \times T$ token-to-token interactions simultaneously via matrix multiplication $QK^T$ ($O(1)$ sequential steps), whereas an LSTM must compute $\mathbf{h}_t$ sequentially from $\mathbf{h}_{t-1}$.
- (C) Attention uses fewer parameters than any RNN.
- (D) Attention does not use Softmax.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
In training (where all $T$ ground-truth tokens are available), $QK^T$ and the causal mask execute in parallel on GPUs in $O(1)$ sequential steps, eliminating the $O(T)$ recurrent dependency.

</details>

---

### Question 4 (Numerical)
A `Conv2d` layer has $C_{\text{in}} = 32$, $C_{\text{out}} = 64$, kernel size $3 \times 3$, and `bias=False`. How many parameters does it have?

<details>
<summary>Show Solution</summary>

**Correct Answer:** **`18,432`**

**Step-by-Step Explanation:**
$64 \times 32 \times 3 \times 3 = 2048 \times 9 = 18,432$ parameters.

</details>
