# Chapter 03 Quiz & Detailed Solutions

> **Topic:** Double Descent, Marchenko-Pastur Spike, Rademacher Complexity & Scaling Laws  
> **Instructions:** Solve all 6 questions before expanding the solutions.

---

### Question 1
In **Double Descent**, why does test MSE spike sharply right at the **interpolation threshold** ($P \approx N$)?
- (A) Because gradient descent stops converging at $P = N$.
- (B) Because the smallest singular value $s_{\min}(X)$ of an $N \times N$ random feature matrix approaches $0$, causing minimum-norm noise amplification $\sigma^2 \sum 1/s_i^2$ to blow up when forced to fit $N$ noisy labels with $N$ parameters.
- (C) Because $L_2$ regularization is too strong.
- (D) Because $P = N$ has infinitely many zero-loss solutions.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
At $P = N$, there is a unique interpolator $X^{-1}\mathbf{y}$, and because $s_{\min}(X) \approx 0$ (Marchenko-Pastur), inverting $X$ amplifies label noise $\boldsymbol{\epsilon}$ massively. For $P \gg N$, $s_{\min}(X)$ grows again and extra parameters absorb noise smoothly.

</details>

---

### Question 2 (Numerical)
Using the Chinchilla compute formula $C \approx 6 N D$ and compute-optimal ratio $D = 20 N$, what is the compute-optimal model size $N$ for a training budget of $C = 1.2 \times 10^{21}$ FLOPs?

<details>
<summary>Show Solution</summary>

**Correct Answer:** **`3.16 Billion` parameters** ($\sqrt{10^{19}} \approx 3.16 \times 10^9$)

**Step-by-Step Explanation:**
$$1.2 \times 10^{21} = 6 N (20 N) = 120 N^2 \implies N^2 = 10^{19} \implies N = \sqrt{10} \times 10^9 \approx 3.16 \times 10^9$$

</details>

---

### Question 3
How can the **Double Descent peak** at $P \approx N$ be eliminated in practice?
- (A) By applying optimal **$L_2$ regularization (weight decay)** or early stopping, which damps $1/s_{\min}$ via $\frac{s_i}{s_i^2 + \lambda}$.
- (B) By removing all regularization.
- (C) By increasing label noise.
- (D) By using batch size $1$.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(A)**

**Step-by-Step Explanation:**
Adding Ridge penalty $\lambda > 0$ replaces $1/s_i$ with $\frac{s_i}{s_i^2 + \lambda}$, capping noise amplification even when $s_{\min} \to 0$ at $P = N$.

</details>

---

### Question 4 (Numerical)
If a scaling law has $L(N, D) = 1.5 + \frac{100}{N^{0.5}} + \frac{100}{D^{0.5}}$, by what factor does the reducible loss $L(N, D) - 1.5$ shrink if you multiply **both** $N$ and $D$ by $4$ ($16\times$ compute)?

<details>
<summary>Show Solution</summary>

**Correct Answer:** **`2x` reduction** (halved)

**Step-by-Step Explanation:**
Since $(4N)^{-0.5} = \frac{1}{2} N^{-0.5}$ and $(4D)^{-0.5} = \frac{1}{2} D^{-0.5}$, the reducible loss drops by $\frac{1}{\sqrt{4}} = \frac{1}{2}$.

</details>

---

### Question 5
Why do norm-based **Rademacher Complexity** bounds ($\hat{\mathfrak{R}}_S \le \frac{BR}{\sqrt{N}}$) explain generalization in overparameterized networks better than **VC Dimension**?
- (A) Because VC dimension scales with parameter count $P$ (becoming vacuous when $P \gg N$), whereas Rademacher complexity depends on the **weight norm $B$**, which remains small under regularization/implicit bias.
- (B) Because Rademacher complexity does not depend on $N$.
- (C) Because VC dimension is always $0$ for deep nets.
- (D) Because Rademacher complexity ignores the loss function.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(A)**

**Step-by-Step Explanation:**
For $P = 10^9$ parameters and $N = 10^6$ samples, VC bounds $\sqrt{P/N} > 30$ are useless, whereas norm-bounded Rademacher bounds $\frac{BR}{\sqrt{N}}$ can remain small regardless of $P$.

</details>

---

### Question 6
Why do modern open-weight models (like Llama-3 8B trained on 15T tokens) intentionally train far **past** the Chinchilla 20-tokens-per-parameter ratio?
- (A) Because Chinchilla minimizes *training* FLOPs only, whereas serving an 8B model to millions of users makes **inference cost** dominate—rewarding a smaller, over-trained model!
- (B) Because 15T tokens reduces training FLOPs.
- (C) Because 8B models cannot overfit.
- (D) Because Chinchilla only applies to CNNs.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(A)**

**Step-by-Step Explanation:**
When total inference FLOPs exceed training FLOPs, spending extra training compute on a smaller model (8B) yields a faster, cheaper-to-serve model with strong accuracy.

</details>
