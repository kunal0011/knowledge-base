# Module 04: Quiz & Detailed Solutions

> **Topic:** Energy-Based Models, Score Matching, DSM & Langevin Dynamics  
> **Instructions:** Solve all 4 questions before expanding the solutions.

---

### Question 1
Why does **Score Matching** avoid computing the intractable partition function $Z_\theta = \int \exp(-E_\theta(\mathbf{x}))\, d\mathbf{x}$?
- (A) Because $Z_\theta$ does not depend on $\mathbf{x}$, so $\nabla_{\mathbf{x}} \log Z_\theta = \mathbf{0}$ when computing $\nabla_{\mathbf{x}} \log p_\theta(\mathbf{x})$.
- (B) Because $Z_\theta$ always equals $1$ for any neural energy $E_\theta$.
- (C) Because Langevin dynamics computes $Z_\theta$ in $O(1)$ time.
- (D) Because Score Matching maximizes the ELBO.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(A)**

**Step-by-Step Explanation:**
$\nabla_{\mathbf{x}} \log p_\theta(\mathbf{x}) = \nabla_{\mathbf{x}}\big(-E_\theta(\mathbf{x}) - \log Z_\theta\big) = -\nabla_{\mathbf{x}} E_\theta(\mathbf{x}) - \mathbf{0} = -\nabla_{\mathbf{x}} E_\theta(\mathbf{x})$.

</details>

---

### Question 2 (Numerical)
For an EBM with $E(x) = \frac{1}{2}(x - 3)^2$, what is the score $s(x)$ at $x = 5$?

<details>
<summary>Show Solution</summary>

**Correct Answer:** **`-2`**

**Step-by-Step Explanation:**
$s(x) = -E'(x) = -(x - 3)$. At $x = 5$, $s(5) = -(5 - 3) = -2$ (pointing toward the mode at $x = 3$).

</details>

---

### Question 3
In **Denoising Score Matching** with $\tilde{\mathbf{x}} = \mathbf{x} + \sigma\boldsymbol{\epsilon}$ ($\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, I)$), what target vector does the score network $\mathbf{s}_\theta(\tilde{\mathbf{x}})$ regress toward?
- (A) $+\mathbf{x}$
- (B) $-\frac{\tilde{\mathbf{x}} - \mathbf{x}}{\sigma^2} = -\frac{\boldsymbol{\epsilon}}{\sigma}$
- (C) $+\boldsymbol{\epsilon}$
- (D) $\mathbf{0}$

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
$\nabla_{\tilde{\mathbf{x}}} \log \mathcal{N}(\tilde{\mathbf{x}}; \mathbf{x}, \sigma^2 I) = -\frac{\tilde{\mathbf{x}} - \mathbf{x}}{\sigma^2} = -\frac{\boldsymbol{\epsilon}}{\sigma}$.

</details>

---

### Question 4
What does **Tweedie's Formula** state for the posterior mean $\mathbb{E}[\mathbf{x} \mid \tilde{\mathbf{x}}]$ under Gaussian noise $\tilde{\mathbf{x}} \mid \mathbf{x} \sim \mathcal{N}(\mathbf{x}, \sigma^2 I)$?
- (A) $\mathbb{E}[\mathbf{x} \mid \tilde{\mathbf{x}}] = \tilde{\mathbf{x}} + \sigma^2 \nabla_{\tilde{\mathbf{x}}} \log q_\sigma(\tilde{\mathbf{x}})$
- (B) $\mathbb{E}[\mathbf{x} \mid \tilde{\mathbf{x}}] = \tilde{\mathbf{x}} - \sigma^2 \nabla_{\tilde{\mathbf{x}}} \log q_\sigma(\tilde{\mathbf{x}})$
- (C) $\mathbb{E}[\mathbf{x} \mid \tilde{\mathbf{x}}] = \mathbf{0}$
- (D) $\mathbb{E}[\mathbf{x} \mid \tilde{\mathbf{x}}] = \tilde{\mathbf{x}} / \sigma^2$

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(A)**

**Step-by-Step Explanation:**
Differentiating $q_\sigma(\tilde{\mathbf{x}}) = \int p(\mathbf{x}) \mathcal{N}(\tilde{\mathbf{x}}; \mathbf{x}, \sigma^2 I) d\mathbf{x}$ w.r.t. $\tilde{\mathbf{x}}$ brings down $\frac{\mathbf{x} - \tilde{\mathbf{x}}}{\sigma^2}$, yielding $\nabla_{\tilde{\mathbf{x}}}\log q_\sigma(\tilde{\mathbf{x}}) = \frac{\mathbb{E}[\mathbf{x}\mid\tilde{\mathbf{x}}] - \tilde{\mathbf{x}}}{\sigma^2}$, so $\mathbb{E}[\mathbf{x}\mid\tilde{\mathbf{x}}] = \tilde{\mathbf{x}} + \sigma^2 \nabla_{\tilde{\mathbf{x}}}\log q_\sigma(\tilde{\mathbf{x}})$.

</details>
