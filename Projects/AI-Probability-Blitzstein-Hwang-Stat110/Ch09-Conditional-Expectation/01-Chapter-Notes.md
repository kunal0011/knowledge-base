# Chapter 9: Conditional Expectation

> **Reference:** Blitzstein & Hwang, *Introduction to Probability*, Ch. 9  
> **Solved Numericals:** [02-Solved-Numericals.md](02-Solved-Numericals.md) | **Lab:** [ch09_cond_exp.py](ch09_cond_exp.py)

---

## 9.1 Conditional Expectation as a Random Variable ($\mathbb{E}[Y \mid X]$)

### Beginner's Intuition: Number vs. Random Variable!
- $\mathbb{E}[Y \mid X = x]$ is a **number** (a function $g(x)$ of the observed value $x$).
- $\mathbb{E}[Y \mid X] = g(X)$ is a **Random Variable** (before you observe $X$, the best guess of $Y$ is itself random because $X$ is random!).

### Key Properties of $\mathbb{E}[Y \mid X]$
1. **Linearity:** $\mathbb{E}[aY_1 + bY_2 \mid X] = a\mathbb{E}[Y_1 \mid X] + b\mathbb{E}[Y_2 \mid X]$.
2. **Independence:** If $X \perp Y$, then $\mathbb{E}[Y \mid X] = \mathbb{E}[Y]$.
3. **Taking Out What Is Known:** $\mathbb{E}[h(X) Y \mid X] = h(X) \mathbb{E}[Y \mid X]$! *(Once you condition on $X$, any function $h(X)$ behaves like a known constant!)*
4. **Best $L^2$ Predictor:** Among all functions $h(X)$, $\hat{Y} = \mathbb{E}[Y \mid X]$ minimizes the Mean Squared Error $\mathbb{E}[(Y - h(X))^2]$!

---

## 9.2 Adam's Law (Law of Total Expectation) & Eve's Law (Total Variance)

### Adam's Law (Tower Property)
To find the overall average $\mathbb{E}[Y]$, first take the average inside each group ($\mathbb{E}[Y \mid X]$), then average across groups:

$$
\mathbb{E}[Y] = \mathbb{E}\big[\mathbb{E}[Y \mid X]\big]
$$

### Eve's Law (Law of Total Variance)
Why is total variance **more** than just the average within-group variance? Because the group means themselves vary!

$$
\operatorname{Var}(Y) = \underbrace{\mathbb{E}\big[\operatorname{Var}(Y \mid X)\big]}_{\text{within-group variance}} + \underbrace{\operatorname{Var}\big(\mathbb{E}[Y \mid X]\big)}_{\text{between-group variance}}
$$

*(Mnemonic: **E**xpected **V**ariance + **V**ariance of **E**xpectation = **EVVE** $\to$ **Eve's Law**!)*

---

## 9.3 Step-by-Step "Trivial" Details Explained

- **Step-by-step proof of Adam's Law $\mathbb{E}[\mathbb{E}[Y \mid X]] = \mathbb{E}[Y]$ (discrete case):**
  Recall $g(x) = \mathbb{E}[Y \mid X = x] = \sum_y y P(Y = y \mid X = x)$. Now take $\mathbb{E}[g(X)]$:

$$
\mathbb{E}[g(X)] = \sum_x g(x) P(X = x) = \sum_x \left(\sum_y y \frac{P(X=x, Y=y)}{P(X=x)}\right) P(X=x) = \sum_y y \sum_x P(X=x, Y=y) = \sum_y y P(Y=y) = \mathbb{E}[Y]
$$

- **Step-by-step proof of Eve's Law $\operatorname{Var}(Y) = \mathbb{E}[\operatorname{Var}(Y \mid X)] + \operatorname{Var}(\mathbb{E}[Y \mid X])$:**
  Use $\operatorname{Var}(Z) = \mathbb{E}[Z^2] - (\mathbb{E}[Z])^2$ on both terms:
  1. $\mathbb{E}[\operatorname{Var}(Y \mid X)] = \mathbb{E}\big[\mathbb{E}[Y^2 \mid X] - (\mathbb{E}[Y \mid X])^2\big] = \mathbb{E}[Y^2] - \mathbb{E}[(\mathbb{E}[Y \mid X])^2]$ (by Adam's Law!).
  2. $\operatorname{Var}(\mathbb{E}[Y \mid X]) = \mathbb{E}[(\mathbb{E}[Y \mid X])^2] - (\mathbb{E}[\mathbb{E}[Y \mid X]])^2 = \mathbb{E}[(\mathbb{E}[Y \mid X])^2] - (\mathbb{E}[Y])^2$.
  Add (1) and (2): the middle term $\mathbb{E}[(\mathbb{E}[Y \mid X])^2]$ cancels, leaving $\mathbb{E}[Y^2] - (\mathbb{E}[Y])^2 = \operatorname{Var}(Y)$!
