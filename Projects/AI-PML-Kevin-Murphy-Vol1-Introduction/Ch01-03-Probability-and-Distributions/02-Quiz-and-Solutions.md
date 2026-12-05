# Chapters 1–3: Quiz & Detailed Solutions

> **Topic:** Inverse Probability, Change of Variables, Linear-Gaussian Systems, Exponential Families  
> **Instructions:** Solve all 5 questions before expanding the solutions.

---

### Question 1
For an Exponential Family distribution $p(\mathbf{x} \mid \boldsymbol{\eta}) = h(\mathbf{x})\exp(\boldsymbol{\eta}^T \boldsymbol{\phi}(\mathbf{x}) - A(\boldsymbol{\eta}))$, what does the Hessian $\nabla_{\boldsymbol{\eta}}^2 A(\boldsymbol{\eta})$ equal?
- (A) $\mathbb{E}[\boldsymbol{\phi}(\mathbf{x})]$
- (B) $\text{Cov}\big(\boldsymbol{\phi}(\mathbf{x})\big)$, proving $A(\boldsymbol{\eta})$ is always convex
- (C) $-\boldsymbol{\eta}$
- (D) $0$

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
Differentiating $A(\boldsymbol{\eta}) = \log Z(\boldsymbol{\eta})$ once gives $\mathbb{E}[\boldsymbol{\phi}(\mathbf{x})]$, and differentiating a second time gives $\mathbb{E}[\boldsymbol{\phi}\boldsymbol{\phi}^T] - \mathbb{E}[\boldsymbol{\phi}]\mathbb{E}[\boldsymbol{\phi}]^T = \text{Cov}(\boldsymbol{\phi}(\mathbf{x})) \succeq 0$. Since the Hessian is always PSD, $A(\boldsymbol{\eta})$ is convex!

</details>

---

### Question 2 (Numerical)
A prior belief over a scalar parameter $x$ is $x \sim \mathcal{N}(\mu_0 = 10, \sigma_0^2 = 2)$. We observe a measurement $y = 4$ with likelihood $y \mid x \sim \mathcal{N}(x, \sigma_y^2 = 2)$. What is the posterior distribution $p(x \mid y=4)$?

<details>
<summary>Show Solution</summary>

**Correct Answer:** **$\mathcal{N}(7.0,\; 1.0)$**

**Step-by-Step Explanation:**
1. Prior precision $\tau_0 = 1/2 = 0.5$, likelihood precision $\tau_y = 1/2 = 0.5$.
2. Posterior precision: $\tau_{\text{post}} = 0.5 + 0.5 = 1.0 \implies \sigma_{\text{post}}^2 = 1.0$.
3. Posterior mean: $\mu_{\text{post}} = \frac{0.5(10) + 0.5(4)}{1.0} = 7.0$.

</details>

---

### Question 3 (Numerical)
Let $X \sim \text{Uniform}(0, 1)$ and define the bijective transformation $Y = 3X + 2$ on $(2, 5)$. What is the constant density $p_Y(y)$ for $y \in (2, 5)$?

<details>
<summary>Show Solution</summary>

**Correct Answer:** **`1/3`**

**Step-by-Step Explanation:**
Inverse: $x = \frac{y - 2}{3}$, so $\left|\frac{dx}{dy}\right| = \frac{1}{3}$. Since $p_X(x) = 1$ on $(0, 1)$, $p_Y(y) = 1 \cdot \frac{1}{3} = \frac{1}{3}$.

</details>

---

### Question 4
For a **Poisson($\lambda$)** distribution $p(x \mid \lambda) = \frac{\lambda^x e^{-\lambda}}{x!}$, what is the natural parameter $\eta$ and log-partition function $A(\eta)$?
- (A) $\eta = \lambda$, $A(\eta) = \lambda$
- (B) $\eta = \ln\lambda$, $A(\eta) = e^\eta$
- (C) $\eta = 1/\lambda$, $A(\eta) = -\ln\eta$
- (D) $\eta = \lambda$, $A(\eta) = \ln(1 + e^\eta)$

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
Rewrite $\frac{\lambda^x e^{-\lambda}}{x!} = \frac{1}{x!} \exp(x \ln\lambda - \lambda)$. Setting $\eta = \ln\lambda$ gives $\lambda = e^\eta$, so $A(\eta) = e^\eta$. Check: $A'(\eta) = e^\eta = \lambda = \mathbb{E}[X]$ and $A''(\eta) = e^\eta = \lambda = \text{Var}(X)$!

</details>

---

### Question 5
In a medical test, disease prevalence is $P(D=1) = 0.01$. Test sensitivity is $P(T=1 \mid D=1) = 0.99$, and false-positive rate is $P(T=1 \mid D=0) = 0.05$. If a patient tests positive ($T=1$), what is $P(D=1 \mid T=1)$? *(Round to 3 decimal places.)*

<details>
<summary>Show Solution</summary>

**Correct Answer:** **`0.167`** ($\frac{0.0099}{0.0594} = \frac{1}{6} \approx 0.167$)

**Step-by-Step Explanation:**
By Bayes' rule:
$$P(T=1) = P(T=1\mid D=1)P(D=1) + P(T=1\mid D=0)P(D=0) = 0.99(0.01) + 0.05(0.99) = 0.0099 + 0.0495 = 0.0594$$
$$P(D=1 \mid T=1) = \frac{0.0099}{0.0594} = \frac{1}{6} \approx 0.167 \text{ (16.7\%)}$$
Even with a $99\%$ sensitive test, base-rate neglect causes false positives to outnumber true positives 5-to-1!

</details>
