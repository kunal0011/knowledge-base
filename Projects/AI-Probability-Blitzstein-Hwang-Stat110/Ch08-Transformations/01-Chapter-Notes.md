# Chapter 8: Transformations

> **Reference:** Blitzstein & Hwang, *Introduction to Probability*, Ch. 8  
> **Solved Numericals:** [02-Solved-Numericals.md](02-Solved-Numericals.md) | **Lab:** [ch08_transforms.py](ch08_transforms.py)

---

## 8.1 Change of Variables (1D and Multivariable Jacobian)

### Beginner's Intuition: Stretching Space Stretches Density!
When you transform a continuous RV $X$ into $Y = g(X)$, why isn't $f_Y(y)$ simply $f_X(g^{-1}(y))$?
Because probability mass $f_X(x)\,dx$ is conserved! If $g$ stretches an interval $dx$ into $dy = 2\,dx$, the same probability is spread over **twice** the width, so the density must be **halved**!

- **1D Formula (Strictly Monotone $g$):**

$$
f_Y(y) = f_X(x) \left| \frac{dx}{dy} \right|, \quad x = g^{-1}(y)
$$

- **Multivariable Formula ($Y = g(X)$ invertible):**

$$
f_Y(y) = f_X(x) \left| \det \frac{\partial x}{\partial y} \right| = f_X(x) \left| \det \frac{\partial y}{\partial x} \right|^{-1}
$$

---

## 8.2 Convolution (Sum of Independent RVs)

If $X$ and $Y$ are independent, the PDF of $T = X + Y$ is the **convolution** of $f_X$ and $f_Y$:

$$
f_T(t) = \int_{-\infty}^\infty f_X(x) f_Y(t - x) \, dx
$$

---

## 8.3 Beta & Gamma Distributions (The Bank-Post Office Story)

- **Gamma $\operatorname{Gamma}(a, \lambda)$:** Sum of $a$ independent $\operatorname{Expo}(\lambda)$ waiting times!
  $f(x) = \frac{\lambda^a}{\Gamma(a)} x^{a - 1} e^{-\lambda x}$ ($x > 0$), $\mathbb{E}[X] = \frac{a}{\lambda}$, $\operatorname{Var}(X) = \frac{a}{\lambda^2}$.
- **Beta $\operatorname{Beta}(a, b)$:** Models random probabilities on $(0, 1)$:
  $f(x) = \frac{\Gamma(a+b)}{\Gamma(a)\Gamma(b)} x^{a-1}(1-x)^{b-1}$, $\mathbb{E}[X] = \frac{a}{a+b}$.
- **Bank–Post Office Story:** Let $X \sim \operatorname{Gamma}(a, \lambda)$ (wait at bank) and $Y \sim \operatorname{Gamma}(b, \lambda)$ (wait at post office) be independent. Then:
  1. **Total time** $T = X + Y \sim \operatorname{Gamma}(a + b, \lambda)$.
  2. **Fraction of time at bank** $W = \frac{X}{X + Y} \sim \operatorname{Beta}(a, b)$.
  3. **$T$ and $W$ are INDEPENDENT!**

---

## 8.4 Order Statistics

Let $X_1, \dots, X_n \stackrel{\text{i.i.d.}}{\sim} F$ (continuous with PDF $f$), sorted as $X_{(1)} \le X_{(2)} \le \dots \le X_{(n)}$:
- **Max:** $P(X_{(n)} \le x) = [F(x)]^n \implies f_{X_{(n)}}(x) = n [F(x)]^{n-1} f(x)$.
- **Min:** $P(X_{(1)} > x) = [1 - F(x)]^n \implies f_{X_{(1)}}(x) = n [1 - F(x)]^{n-1} f(x)$.
- **$j$-th Order Statistic:** $f_{X_{(j)}}(x) = n \binom{n-1}{j-1} [F(x)]^{j-1} [1 - F(x)]^{n-j} f(x)$.
  *(Special case: for $U_1, \dots, U_n \stackrel{\text{i.i.d.}}{\sim} \operatorname{Unif}(0, 1)$, $U_{(j)} \sim \operatorname{Beta}(j, n - j + 1)$ with mean $\frac{j}{n+1}$!)*

---

## 8.5 Step-by-Step "Trivial" Details Explained

- **Why is there an *absolute value* $|dx/dy|$ in $f_Y(y) = f_X(x) |dx/dy|$?**
  Suppose $Y = -X$ (strictly decreasing!). Then $dx/dy = -1$. Without absolute value, $f_Y(y)$ would be **negative**! Why did the minus sign appear? Because $P(Y \le y) = P(-X \le y) = P(X \ge -y) = 1 - F_X(-y)$, and differentiating $1 - F_X(-y)$ gives $-f_X(-y)(-1) = +f_X(-y)$! The two minus signs cancel, which is exactly what $|dx/dy|$ guarantees.
- **Why is $\mathbb{E}[U_{(j)}] = \frac{j}{n+1}$ for $n$ Uniforms on $[0, 1]$?**
  *Symmetry Trick:* Pick $n + 1$ i.i.d. Uniform points on a **circle** of circumference $1$. Cut the circle at one random point (call it $0$ and $1$). By symmetry, the $n + 1$ gaps between adjacent points all have the **exact same** expected length $\frac{1}{n+1}$! Walking from $0$ to the $j$-th point crosses $j$ gaps, so $\mathbb{E}[U_{(j)}] = \frac{j}{n+1}$!
