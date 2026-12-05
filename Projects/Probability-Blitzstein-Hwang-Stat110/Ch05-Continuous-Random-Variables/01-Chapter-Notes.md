# Chapter 5: Continuous Random Variables

> **Reference:** Blitzstein & Hwang, *Introduction to Probability*, Ch. 5  
> **Solved Numericals:** [02-Solved-Numericals.md](02-Solved-Numericals.md) | **Lab:** [ch05_continuous.py](ch05_continuous.py)

---

## 5.1 PDFs, CDFs & Why $P(X = x) = 0$

### Beginner's Intuition: Density Is Not Probability!
If you spin a wheel of fortune from $0$ to $1$, what is the chance it lands on *exact* $0.50000000\dots$? **Zero!** There are uncountably many points, so any single point has probability $0$.
Instead, we measure probability over **intervals** using a **Probability Density Function (PDF)** $f_X(x)$:

$$
P(a \le X \le b) = \int_a^b f_X(x) \, dx, \qquad F_X(x) = \int_{-\infty}^x f_X(t) \, dt, \qquad f_X(x) = F_X'(x)
$$

- **Valid PDF rules:** $f_X(x) \ge 0$ everywhere and $\int_{-\infty}^\infty f_X(x) \, dx = 1$. *(Note: $f_X(x)$ CAN be $> 1$ on a narrow interval, e.g., $\operatorname{Unif}(0, 0.5)$ has $f(x) = 2$!)*
- **Continuous Expectation & LOTUS:** $\mathbb{E}[g(X)] = \int_{-\infty}^\infty g(x) f_X(x) \, dx$.

---

## 5.2 Uniform & Universality of the Uniform (The Simulation Engine)

- **Uniform $U \sim \operatorname{Unif}(a, b)$:** $f(x) = \frac{1}{b - a}$ on $[a, b]$, $\mathbb{E}[U] = \frac{a+b}{2}$, $\operatorname{Var}(U) = \frac{(b-a)^2}{12}$.
- **Universality of the Uniform (Inverse Transform Sampling):**
  Let $U \sim \operatorname{Unif}(0, 1)$ and let $F$ be any strictly increasing CDF. Then:
  1. $X = F^{-1}(U)$ has CDF **$F$**! (Check: $P(F^{-1}(U) \le x) = P(U \le F(x)) = F(x)$!)
  2. Conversely, for any continuous RV $X$ with CDF $F$, **$F(X) \sim \operatorname{Unif}(0, 1)$**!

---

## 5.3 Normal (Gaussian) Distribution $\mathcal{N}(\mu, \sigma^2)$

- **Standard Normal $Z \sim \mathcal{N}(0, 1)$:** $\varphi(z) = \frac{1}{\sqrt{2\pi}} e^{-z^2/2}$, CDF $\Phi(z) = \int_{-\infty}^z \varphi(t)\,dt$.
- **Location-Scale Standardization:** Any $X \sim \mathcal{N}(\mu, \sigma^2)$ can be written $X = \mu + \sigma Z$, so:

$$
Z = \frac{X - \mu}{\sigma} \sim \mathcal{N}(0, 1), \qquad P(a \le X \le b) = \Phi\!\left(\frac{b-\mu}{\sigma}\right) - \Phi\!\left(\frac{a-\mu}{\sigma}\right)
$$

- **68–95–99.7 Rule:** Within $1\sigma, 2\sigma, 3\sigma$ of $\mu$ lie $\approx 68\%, 95\%, 99.7\%$ of the mass.

---

## 5.4 Exponential Distribution & Memorylessness

$T \sim \operatorname{Expo}(\lambda)$ models waiting time until the next random event:
- **PDF:** $f(t) = \lambda e^{-\lambda t}$ ($t \ge 0$), **CDF:** $F(t) = 1 - e^{-\lambda t}$, **Survival:** $P(T > t) = e^{-\lambda t}$.
- **Mean & Variance:** $\mathbb{E}[T] = \frac{1}{\lambda}$, $\operatorname{Var}(T) = \frac{1}{\lambda^2}$.
- **Memoryless Property:** Waiting $s$ minutes without an event doesn't change the remaining wait time!

$$
P(T > s + t \mid T > s) = \frac{P(T > s + t)}{P(T > s)} = \frac{e^{-\lambda(s+t)}}{e^{-\lambda s}} = e^{-\lambda t} = P(T > t)
$$

*(Exponential is the **only** continuous memoryless distribution; Geometric is the **only** discrete one!)*

---

## 5.5 Step-by-Step "Trivial" Details Explained

- **How can $f_X(x) > 1$ if probabilities are always $\le 1$?**
  $f_X(x)$ is **density** (probability per unit length), *not* probability! Just like gold has density $19.3\text{ g/cm}^3$ without weighing $19.3\text{ g}$ if the piece is tiny, $\operatorname{Unif}(0, 0.2)$ has height $f(x) = 5$ over width $0.2$, so total area $= 5 \times 0.2 = 1$.
- **Why does $P(F^{-1}(U) \le x) = P(U \le F(x)) = F(x)$ in Universality of the Uniform?**
  Because $F$ is strictly increasing, applying $F$ to both sides of the inequality $F^{-1}(U) \le x$ preserves the $\le$ sign: $F(F^{-1}(U)) \le F(x) \iff U \le F(x)$. Since $U \sim \operatorname{Unif}(0, 1)$ and $0 \le F(x) \le 1$, $P(U \le u) = u$, so $P(U \le F(x)) = F(x)$!
- **Why does $\mathbb{E}[T] = 1/\lambda$ for $T \sim \operatorname{Expo}(\lambda)$?**
  Integrate by parts ($u = t$, $dv = \lambda e^{-\lambda t} dt \implies du = dt$, $v = -e^{-\lambda t}$):

$$
\int_0^\infty t \lambda e^{-\lambda t} \, dt = \Big[-t e^{-\lambda t}\Big]_0^\infty + \int_0^\infty e^{-\lambda t} \, dt = 0 + \left[-\frac{e^{-\lambda t}}{\lambda}\right]_0^\infty = \frac{1}{\lambda}
$$
