# Chapter 8: Solved Numericals (All Problem Varieties)

> **Notes:** [01-Chapter-Notes.md](01-Chapter-Notes.md) | **Lab:** [ch08_transforms.py](ch08_transforms.py)

---

### Type 1: 1D Change of Variables (Log-Normal & Non-Monotone $Y = X^2$)
**Problem:** Let $Z \sim \mathcal{N}(0, 1)$. Find the PDF of (a) $Y = e^Z$ and (b) $W = Z^2$ ($\chi_1^2$).

**Solution:**
- **(a) Monotone $Y = e^Z$ ($y > 0$):** $z = \ln y$, $\frac{dz}{dy} = \frac{1}{y} \implies f_Y(y) = \frac{1}{y\sqrt{2\pi}} e^{-(\ln y)^2/2}$.
- **(b) Non-monotone $W = Z^2$ ($w > 0$):** Two preimages $z = \pm \sqrt{w}$! Use CDF first:
  $F_W(w) = P(-\sqrt{w} \le Z \le \sqrt{w}) = \Phi(\sqrt{w}) - \Phi(-\sqrt{w}) = 2\Phi(\sqrt{w}) - 1$.
  Differentiate: $f_W(w) = 2 \varphi(\sqrt{w}) \cdot \frac{1}{2\sqrt{w}} = \frac{1}{\sqrt{2\pi w}} e^{-w/2} \sim \operatorname{Gamma}(1/2, 1/2) = \chi_1^2$.

---

### Type 2: Box-Muller 2D Jacobian Transformation
**Problem:** Let $U_1, U_2 \stackrel{\text{i.i.d.}}{\sim} \operatorname{Unif}(0, 1)$. Define $R = \sqrt{-2\ln U_1}$, $\Theta = 2\pi U_2$, and $X = R\cos\Theta, Y = R\sin\Theta$. Show $X, Y \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, 1)$.

**Solution:**
Invert: $U_1 = e^{-(X^2 + Y^2)/2}$, $U_2 = \frac{1}{2\pi}\arctan(Y/X)$.
Notice $R^2 = X^2 + Y^2 \sim \operatorname{Expo}(1/2)$ and $\Theta \sim \operatorname{Unif}(0, 2\pi)$ independently.
Polar Jacobian: $dx\,dy = r\,dr\,d\theta$, so:

$$
f_{X,Y}(x, y) = \frac{1}{2\pi} \cdot \frac{1}{2} e^{-r^2/2} \cdot \frac{1}{r} \cdot (2r) = \left(\frac{1}{\sqrt{2\pi}} e^{-x^2/2}\right)\left(\frac{1}{\sqrt{2\pi}} e^{-y^2/2}\right)
$$

---

### Type 3: Order Statistics of Uniform RVs
**Problem:** Pick $n = 4$ points i.i.d. from $\operatorname{Unif}(0, 1)$. Find $\mathbb{E}[U_{(1)}]$, $\mathbb{E}[U_{(4)}]$, and $P(U_{(4)} > 0.8)$.

**Solution:**
- $U_{(j)} \sim \operatorname{Beta}(j, 5 - j) \implies \mathbb{E}[U_{(1)}] = \frac{1}{5} = 0.2$, $\mathbb{E}[U_{(4)}] = \frac{4}{5} = 0.8$.
- $P(U_{(4)} > 0.8) = 1 - P(U_{(4)} \le 0.8) = 1 - (0.8)^4 = 1 - 0.4096 = 0.5904$.
