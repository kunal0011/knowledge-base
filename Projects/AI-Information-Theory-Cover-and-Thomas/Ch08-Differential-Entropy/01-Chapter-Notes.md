# Chapter 8: Differential Entropy

> **Reference:** Cover & Thomas, *Elements of Information Theory*, Ch. 8  
> **Solved Numericals:** [02-Solved-Numericals.md](02-Solved-Numericals.md) | **Lab:** [ch08_diff_entropy.py](ch08_diff_entropy.py)

---

## 8.1 Differential Entropy $h(X)$ vs. Discrete Entropy $H(X)$

For a continuous RV $X$ with PDF $f(x)$:

$$
h(X) = -\int_{-\infty}^\infty f(x) \ln f(x) \, dx \quad (\text{nats, or } \log_2 \text{ for bits})
$$

### Crucial Differences from Discrete Entropy
1. **$h(X)$ can be NEGATIVE!** For $X \sim \operatorname{Unif}(0, a)$, $h(X) = \ln a$, which is $< 0$ whenever $a < 1$!
2. **Scaling Changes $h(X)$:** $h(a X + b) = h(X) + \ln |a|$ (unlike discrete $H(aX) = H(X)$!).
3. **Why $h(X)$ still matters:** **Differential Mutual Information** $I(X; Y) = h(X) - h(X \mid Y)$ and **Continuous KL Divergence** $D(f \| g) = \int f \ln \frac{f}{g} \, dx \ge 0$ are **scale-invariant** and always $\ge 0$!

---

## 8.2 Gaussian Maximizes Entropy for Fixed Variance

Among all continuous RVs on $\mathbb{R}$ with fixed variance $\sigma^2$, the **Gaussian $\mathcal{N}(\mu, \sigma^2)$ maximizes differential entropy**:

$$
h(X) \le \frac{1}{2} \ln(2\pi e \sigma^2), \qquad \text{Multivariate: } h(\mathcal{N}(\mu, \Sigma)) = \frac{1}{2}\ln\big((2\pi e)^n \det(\Sigma)\big)
$$

---

## 8.3 Step-by-Step "Trivial" Details Explained

- **Why is $h(\mathcal{N}(\mu, \sigma^2)) = \frac{1}{2}\ln(2\pi e \sigma^2)$?**
  Write $\ln f(x) = -\frac{1}{2}\ln(2\pi\sigma^2) - \frac{(x-\mu)^2}{2\sigma^2}$. Take $-\mathbb{E}[\ln f(X)]$:

$$
h(X) = \frac{1}{2}\ln(2\pi\sigma^2) + \frac{\mathbb{E}[(X-\mu)^2]}{2\sigma^2} = \frac{1}{2}\ln(2\pi\sigma^2) + \frac{\sigma^2}{2\sigma^2} = \frac{1}{2}\ln(2\pi\sigma^2) + \frac{1}{2}\ln e = \frac{1}{2}\ln(2\pi e \sigma^2)
$$

- **Why does $h(aX) = h(X) + \ln|a|$?**
  $Y = aX$ has PDF $f_Y(y) = \frac{1}{|a|} f_X(y/a)$, so $-\mathbb{E}[\ln f_Y(Y)] = -\mathbb{E}[\ln f_X(X) - \ln|a|] = h(X) + \ln|a|$.
