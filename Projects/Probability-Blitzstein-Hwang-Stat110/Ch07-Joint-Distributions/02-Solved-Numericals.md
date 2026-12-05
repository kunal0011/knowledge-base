# Chapter 7: Solved Numericals (All Problem Varieties)

> **Notes:** [01-Chapter-Notes.md](01-Chapter-Notes.md) | **Lab:** [ch07_joint.py](ch07_joint.py)

---

### Type 1: Joint PDF on a Triangle (Marginals, Conditionals & Independence)
**Problem:** Let $f_{X, Y}(x, y) = c$ on the triangle $0 < x < y < 1$ and $0$ otherwise. Find $c$, $f_X(x)$, $f_{Y \mid X}(y \mid x)$, and check if $X, Y$ are independent.

**Solution:**
- Area of triangle $0 < x < y < 1$ is $\frac{1}{2}$, so $\iint c \, dy \, dx = c \cdot \frac{1}{2} = 1 \implies c = 2$.
- **Marginal $f_X(x)$:** For $0 < x < 1$, integrate $y$ from $x$ to $1$: $f_X(x) = \int_x^1 2 \, dy = 2(1 - x)$.
- **Conditional $f_{Y \mid X}(y \mid x)$:** For $x < y < 1$: $f_{Y \mid X}(y \mid x) = \frac{2}{2(1 - x)} = \frac{1}{1 - x}$, i.e., $Y \mid (X = x) \sim \operatorname{Unif}(x, 1)$!
- **Independence:** **No!** The support $x < y$ is a triangle (not a rectangle), and $Y \mid X$ depends on $x$.

---

### Type 2: Covariance & Correlation of Dependent RVs
**Problem:** Flip a fair coin $3$ times. Let $X$ = heads in first 2 flips, $Y$ = heads in last 2 flips. Find $\operatorname{Cov}(X, Y)$ and $\operatorname{Corr}(X, Y)$.

**Solution:**
Write $X = I_1 + I_2$ and $Y = I_2 + I_3$ where $I_1, I_2, I_3 \stackrel{\text{i.i.d.}}{\sim} \operatorname{Bern}(1/2)$:
- $\operatorname{Cov}(X, Y) = \operatorname{Cov}(I_1 + I_2, I_2 + I_3) = \operatorname{Var}(I_2) = \frac{1}{2} \cdot \frac{1}{2} = \frac{1}{4}$ (by bilinearity; all other pairs are independent!).
- $\operatorname{Var}(X) = \operatorname{Var}(Y) = 2 \cdot \frac{1}{4} = \frac{1}{2}$.
- $\operatorname{Corr}(X, Y) = \frac{1/4}{\sqrt{1/2}\sqrt{1/2}} = \frac{1}{2}$.

---

### Type 3: Multinomial Covariance
**Problem:** Roll a fair 6-sided die $n = 60$ times. Let $X_1$ = count of `1`s and $X_2$ = count of `2`s. Find $\operatorname{Var}(X_1 - X_2)$.

**Solution:**
- $\operatorname{Var}(X_1) = \operatorname{Var}(X_2) = 60 \cdot \frac{1}{6} \cdot \frac{5}{6} = \frac{50}{6} = \frac{25}{3}$.
- $\operatorname{Cov}(X_1, X_2) = -n p_1 p_2 = -60 \cdot \frac{1}{6} \cdot \frac{1}{6} = -\frac{5}{3}$.
- $\operatorname{Var}(X_1 - X_2) = \operatorname{Var}(X_1) + \operatorname{Var}(X_2) - 2\operatorname{Cov}(X_1, X_2) = \frac{25}{3} + \frac{25}{3} - 2\left(-\frac{5}{3}\right) = \frac{60}{3} = 20$.
