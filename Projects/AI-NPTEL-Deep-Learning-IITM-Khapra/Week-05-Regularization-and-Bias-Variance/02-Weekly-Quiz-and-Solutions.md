# Week 05: Weekly Quiz & Detailed Solutions

> **Topic:** Bias-Variance Tradeoff, $L_1/L_2$ Regularization, Early Stopping, Dropout, Label Smoothing  
> **Instructions:** Solve all 6 questions before expanding the solutions.

---

### Question 1
In the Bias-Variance decomposition of expected MSE $\mathbb{E}[(Y - \hat{f}(\mathbf{x}))^2] = \text{Bias}^2 + \text{Var} + \sigma^2$, what does increasing the $L_2$ regularization strength $\lambda$ typically do?
- (A) Decreases Bias and increases Variance
- (B) Increases Bias and decreases Variance
- (C) Decreases both Bias and Variance to zero
- (D) Increases $\sigma^2$

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
Stronger $L_2$ regularization constrains the hypothesis space (shrinking weights toward zero), making the model less sensitive to fluctuations in the training set $\mathcal{D}$ (**lower variance**) at the cost of a systematically simpler fit (**higher bias**). The irreducible noise $\sigma^2$ is a property of the data distribution and cannot be changed by any model.

</details>

---

### Question 2
Why does **$L_1$ regularization** produce sparse weight vectors (exact zeros) whereas **$L_2$ regularization** generally does not?
- (A) Because $L_1$ has a diamond-shaped constraint ball whose corners lie on the coordinate axes, and its subgradient $\pm\lambda$ does not vanish as $w_i \to 0$.
- (B) Because $L_1$ is strictly convex everywhere.
- (C) Because $L_2$ has discontinuous derivatives at $w_i = 0$.
- (D) Because $L_1$ multiplies weights by $(1 - \eta\lambda)$ at every step.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(A)**

**Step-by-Step Explanation:**
In $L_2$, the penalty gradient is $\lambda w_i$, which shrinks toward $0$ as $w_i \to 0$, so small weights decay asymptotically without hitting exact $0$. In $L_1$, the subgradient is $\lambda\,\text{sign}(w_i)$, which applies a constant push $\pm\lambda$ all the way to $w_i = 0$, snapping small weights to exact zero.

</details>

---

### Question 3 (Numerical)
In **Inverted Dropout** with drop probability $p = 0.25$, an activation value before dropout is $h = 6.0$ and the unit is **kept** ($m = 1$) during training. What is the scaled output $\tilde{h}$ during training, and what is $\mathbb{E}[\tilde{h}]$?

<details>
<summary>Show Solution</summary>

**Correct Answer:** **$\tilde{h} = 8.0$, $\mathbb{E}[\tilde{h}] = 6.0$**

**Step-by-Step Explanation:**
During training, kept units are scaled by $\frac{1}{1 - p} = \frac{1}{1 - 0.25} = \frac{1}{0.75} = \frac{4}{3}$:

$$
\tilde{h} = \frac{6.0}{0.75} = 8.0
$$

Expectation: $\mathbb{E}[\tilde{h}] = (1 - p)(8.0) + p(0) = 0.75 \times 8.0 = 6.0 = h$. At test time, no scaling is needed!

</details>

---

### Question 4 (Numerical)
A 10-class classifier uses **Label Smoothing** with $\epsilon = 0.2$. What is the smoothed target value assigned to the true class $c$, and what is the value assigned to each of the 9 incorrect classes?

<details>
<summary>Show Solution</summary>

**Correct Answer:** **`0.82` for true class, `0.02` for each incorrect class**

**Step-by-Step Explanation:**
Using $y_k^{\text{smooth}} = (1 - \epsilon) y_k + \frac{\epsilon}{K}$ with $K = 10, \epsilon = 0.2$:
- True class ($y_c = 1$): $(1 - 0.2)(1) + \frac{0.2}{10} = 0.80 + 0.02 = 0.82$.
- Incorrect classes ($y_j = 0$): $0 + \frac{0.2}{10} = 0.02$.
Check: $0.82 + 9 \times 0.02 = 0.82 + 0.18 = 1.00$.

</details>

---

### Question 5 (Numerical)
At a test point $\mathbf{x}$, a regression model has $\text{Bias}[\hat{f}(\mathbf{x})] = 0.6$, $\text{Var}(\hat{f}(\mathbf{x})) = 0.25$, and irreducible label noise standard deviation $\sigma = 0.4$. What is the expected test MSE at $\mathbf{x}$?

<details>
<summary>Show Solution</summary>

**Correct Answer:** **`0.77`**

**Step-by-Step Explanation:**

$$
\text{MSE} = \text{Bias}^2 + \text{Var} + \sigma^2 = (0.6)^2 + 0.25 + (0.4)^2 = 0.36 + 0.25 + 0.16 = 0.77
$$

</details>

---

### Question 6
In a quadratic loss landscape $\mathcal{L}(\mathbf{w}) = \mathcal{L}(\mathbf{w}^*) + \frac{1}{2}(\mathbf{w} - \mathbf{w}^*)^T H (\mathbf{w} - \mathbf{w}^*)$, how does **Early Stopping** relate to **$L_2$ regularization**?
- (A) Early stopping is equivalent to $L_1$ sparsity on the final layer.
- (B) Stopping gradient descent after $T$ steps with step size $\eta$ acts similarly to $L_2$ regularization with penalty $\alpha \propto \frac{1}{\eta T}$, shrinking flat (low-curvature) directions first.
- (C) Early stopping increases the effective learning rate exponentially.
- (D) Early stopping only affects the bias term.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
Starting from $\mathbf{w}_0 = \mathbf{0}$, after $T$ GD steps, component $i$ along eigenvector $\mathbf{q}_i$ of $H$ reaches $\big(1 - (1 - \eta\lambda_i)^T\big) w_i^*$. For small $\lambda_i$, $(1 - \eta\lambda_i)^T \approx 1 - \eta\lambda_i T$, so the weight stays near $0$, mirroring $L_2$ shrinkage $\frac{\lambda_i}{\lambda_i + \alpha}$ with $\alpha \approx \frac{1}{\eta T}$.

</details>
