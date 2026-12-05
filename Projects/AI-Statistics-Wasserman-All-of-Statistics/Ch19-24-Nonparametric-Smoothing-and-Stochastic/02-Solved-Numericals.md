# Chapters 19–24: Solved Numericals

> **Notes:** [01-Chapter-Notes.md](01-Chapter-Notes.md) | **Lab:** [ch19_24_nonparam.py](ch19_24_nonparam.py)

---

### Type 1: Gaussian KDE Evaluation & Bandwidth Scaling
**Problem:** Given 3 data points $\{1, 2, 4\}$ and Gaussian kernel $K(u) = \frac{1}{\sqrt{2\pi}} e^{-u^2/2}$ with bandwidth $h = 1$, evaluate $\hat{f}_3(2)$.

**Solution:**

$$
\hat{f}_3(2) = \frac{1}{3(1)} \big[ K(1) + K(0) + K(-2) \big] = \frac{1}{3\sqrt{2\pi}} \left( e^{-1/2} + 1 + e^{-2} \right) \approx \frac{0.6065 + 1 + 0.1353}{3(2.5066)} \approx 0.2316
$$

---

### Type 2: Nadaraya–Watson Kernel Regression
**Problem:** Given $(x_i, y_i) = \{(0, 1), (1, 3), (2, 7)\}$ with Gaussian kernel $K(u) = e^{-u^2/2}$ (normalizing constant cancels!) and $h = 1$, predict $\hat{r}(1)$.

**Solution:**
Weights at $x = 1$: $w_1 = e^{-1/2} \approx 0.6065$, $w_2 = e^0 = 1.0$, $w_3 = e^{-1/2} \approx 0.6065$.

$$
\hat{r}(1) = \frac{0.6065(1) + 1.0(3) + 0.6065(7)}{0.6065 + 1.0 + 0.6065} = \frac{7.852}{2.213} \approx 3.548
$$

---

### Type 3: Curse of Dimensionality Sample Size Scaling
**Problem:** If $n = 1{,}000$ samples give MSE $\approx 0.01$ in $d = 1$ dimension ($n^{-4/(4+d)} = n^{-4/5}$), roughly how many samples are needed for the same rate in $d = 4$ dimensions ($n^{-4/8} = n^{-1/2}$)?

**Solution:**
Match $n_4^{-1/2} \approx 1000^{-4/5} = 10^{-2.4} \implies n_4 \approx 10^{4.8} \approx 63{,}096$ samples!
