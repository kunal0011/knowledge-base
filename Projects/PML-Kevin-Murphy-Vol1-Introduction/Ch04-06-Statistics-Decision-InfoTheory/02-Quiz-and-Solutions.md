# Chapters 4–6: Quiz & Detailed Solutions

> **Topic:** Conjugate Priors, Bayes Risk, Asymmetric Costs, Reject Option & Information Theory  
> **Instructions:** Solve all 5 questions before expanding the solutions.

---

### Question 1
Which optimal point estimate minimizes the posterior expected **absolute error** $L_1(y, a) = |y - a|$?
- (A) Posterior Mean $\mathbb{E}[Y \mid \mathbf{x}]$
- (B) Posterior **Median**
- (C) Posterior Mode (MAP)
- (D) Posterior Variance

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
Setting $\frac{d}{da}\mathbb{E}[|Y - a| \mid \mathbf{x}] = 0$ yields $P(Y \le a \mid \mathbf{x}) - P(Y > a \mid \mathbf{x}) = 0 \iff P(Y \le a \mid \mathbf{x}) = 0.5$, the **Posterior Median**.

</details>

---

### Question 2 (Numerical)
A binary classifier has posterior probability $p = P(Y=1 \mid \mathbf{x})$. Suppose predicting $1$ when $Y=0$ (False Positive) costs $2$, and predicting $0$ when $Y=1$ (False Negative) costs $8$. What is the minimum threshold $p^*$ above which you should predict $\hat{y} = 1$?

<details>
<summary>Show Solution</summary>

**Correct Answer:** **`0.20`**

**Step-by-Step Explanation:**
- Expected cost of predicting $\hat{y} = 1$: $(1 - p) \cdot C_{\text{FP}} = 2(1 - p)$.
- Expected cost of predicting $\hat{y} = 0$: $p \cdot C_{\text{FN}} = 8p$.
- Predict $1$ iff $2(1 - p) < 8p \iff 2 < 10p \iff p > 0.20$.

</details>

---

### Question 3 (Numerical)
You start with a $\text{Beta}(3, 7)$ prior on a click-through rate $\theta$ and observe $12$ clicks out of $40$ impressions. What is the **posterior predictive probability** that the 41st user clicks?

<details>
<summary>Show Solution</summary>

**Correct Answer:** **`0.30`** ($\frac{15}{50} = 0.30$)

**Step-by-Step Explanation:**
Posterior is $\text{Beta}(3 + 12,\; 7 + (40 - 12)) = \text{Beta}(15, 35)$.
Posterior predictive probability equals the posterior mean:
$$P(\tilde{x}=1 \mid \mathcal{D}) = \frac{15}{15 + 35} = \frac{15}{50} = 0.30$$

</details>

---

### Question 4
Why is the **MAP estimate** $\hat{\theta}_{\text{MAP}} = \arg\max_\theta p(\theta \mid \mathcal{D})$ *not* invariant under nonlinear reparameterizations $\phi = g(\theta)$, whereas **MLE** is?
- (A) Because the likelihood $p(\mathcal{D} \mid \theta)$ does not multiply by a Jacobian determinant $|\det J_g^{-1}|$, whereas the posterior density $p(\theta \mid \mathcal{D})$ does!
- (B) Because MAP ignores the data.
- (C) Because MLE always equals the posterior mean.
- (D) Because priors cannot be continuous.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(A)**

**Step-by-Step Explanation:**
Under a nonlinear change of variables $\phi = g(\theta)$, the density transforms as $p_\Phi(\phi \mid \mathcal{D}) = p_\Theta(g^{-1}(\phi)\mid \mathcal{D}) |\frac{d\theta}{d\phi}|$, shifting the peak (mode)! By contrast, $p(\mathcal{D} \mid \theta)$ is a function of $\theta$ (not a density over $\theta$), so its maximum stays at $g(\hat{\theta}_{\text{MLE}})$.

</details>

---

### Question 5
In a 4-class problem with reject cost $\lambda = 0.30$, you observe $\max_c p(y = c \mid \mathbf{x}) = 0.72$. Should you classify or reject?
- (A) Reject, because $0.72 < 0.75$
- (B) **Classify**, because the expected 0-1 error $1 - 0.72 = 0.28 < \lambda = 0.30$
- (C) Reject, because $0.72 > 0.30$
- (D) Cannot be determined

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
Optimal decision rule: classify iff $\max_c p(y=c\mid\mathbf{x}) \ge 1 - \lambda = 1 - 0.30 = 0.70$. Since $0.72 \ge 0.70$ (expected misclassification cost $0.28 < 0.30$), we **classify**.

</details>
