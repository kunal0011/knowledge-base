# Week 03: Backpropagation & Loss Functions

> **Navigation:** [← Week 02](../Week-02-MLPs-Activations-and-Universal-Approximation/01-Lecture-Notes.md) | [Course Home](../README.md) | [Quiz & Solutions →](./02-Weekly-Quiz-and-Solutions.md) | [Python Lab →](./week03_backprop_pytorch.py)

## 1. Beginner Intuition
**Backpropagation** is simply the **reverse-mode chain rule** applied systematically on a computation graph. Instead of recomputing derivatives for every single weight from scratch ($O(P)$ forward passes), reverse-mode autodiff computes the gradient of **all $P$ parameters in a single backward pass** ($O(1)$ forward + backward pass)!

## 2. Core Mathematics

### 2.1 Matrix-Form Backpropagation Equations
For layer $l$: $\mathbf{a}^{(l)} = \mathbf{W}^{(l)} \mathbf{h}^{(l-1)} + \mathbf{b}^{(l)}$, $\mathbf{h}^{(l)} = g(\mathbf{a}^{(l)})$:
$$\nabla_{\mathbf{a}^{(l)}} \mathcal{L} = \big((\mathbf{W}^{(l+1)})^\top \nabla_{\mathbf{a}^{(l+1)}} \mathcal{L}\big) \odot g'(\mathbf{a}^{(l)}),$$
$$\nabla_{\mathbf{W}^{(l)}} \mathcal{L} = (\nabla_{\mathbf{a}^{(l)}} \mathcal{L}) (\mathbf{h}^{(l-1)})^\top, \qquad \nabla_{\mathbf{b}^{(l)}} \mathcal{L} = \nabla_{\mathbf{a}^{(l)}} \mathcal{L}.$$

### 2.2 Loss Functions: MSE vs. Huber vs. Cross-Entropy
- **MSE:** $\frac{1}{2}(\hat{y} - y)^2$ (sensitive to outliers; gradient grows linearly with error).
- **Huber Loss:** Quadratic for $|e| \le \delta$, linear $\delta(|e| - \frac{1}{2}\delta)$ for $|e| > \delta$ (robust to outliers!).
- **Softmax + Cross-Entropy:** $\hat{\mathbf{y}} = \text{softmax}(\mathbf{a})$, $\mathcal{L} = -\sum_k y_k \ln \hat{y}_k \implies \nabla_{\mathbf{a}}\mathcal{L} = \hat{\mathbf{y}} - \mathbf{y}$.

---

## 3. Step-by-Step "Trivial" Details Explained
1. **Why does Cross-Entropy + Sigmoid cancel $\sigma'(z)$ while MSE + Sigmoid does not?**
   With MSE $E = \frac{1}{2}(\sigma(z) - y)^2$, $\frac{\partial E}{\partial z} = (\sigma(z) - y)\sigma(z)(1-\sigma(z))$ — if $\sigma(z) \approx 1$ when $y = 0$ (maximally wrong!), $\sigma(z)(1-\sigma(z)) \approx 0$ so learning stalls! With BCE $E = -y\ln\sigma(z) - (1-y)\ln(1-\sigma(z))$, $\frac{\partial E}{\partial z} = \sigma(z) - y$ — large error gives a large gradient!
2. **How do we verify backprop code has zero bugs?**
   Compare analytic gradients against **central finite differences** $\frac{\mathcal{L}(\theta + \epsilon) - \mathcal{L}(\theta - \epsilon)}{2\epsilon}$ ($\epsilon = 10^{-5}$); relative error should be $< 10^{-6}$.
