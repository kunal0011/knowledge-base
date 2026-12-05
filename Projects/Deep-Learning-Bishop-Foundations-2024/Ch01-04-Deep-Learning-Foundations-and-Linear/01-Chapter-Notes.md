# Chapters 1–4: Deep Learning Foundations, Probabilities & Single-Layer Networks

## 1. Beginner Intuition: Why Probabilistic Thinking?
A neural network is not just a curve-fitter; in Bishop's view, it is a **parametric model of a conditional probability distribution** $p(t \mid \mathbf{x}, \mathbf{w})$.
- For **regression**, predicting a mean $\mu(\mathbf{x}, \mathbf{w})$ and assuming Gaussian noise $t \sim \mathcal{N}(\mu, \sigma^2)$ yields **Mean Squared Error (MSE)** directly from Maximum Likelihood Estimation (MLE).
- For **classification**, predicting class probabilities $\pi_k(\mathbf{x}, \mathbf{w})$ via **softmax** and assuming a Categorical distribution yields **Cross-Entropy Loss** directly from MLE.

## 2. Core Mathematics

### 2.1 Gaussian MLE $\implies$ Squared Error
Given i.i.d. data $\{(\mathbf{x}_n, t_n)\}_{n=1}^N$ and $p(t \mid \mathbf{x}, \mathbf{w}, \beta) = \mathcal{N}(t \mid y(\mathbf{x}, \mathbf{w}), \beta^{-1})$ (where $\beta = 1/\sigma^2$ is precision):
$$\ln p(\mathbf{t} \mid \mathbf{X}, \mathbf{w}, \beta) = -\frac{\beta}{2} \sum_{n=1}^N \big(y(\mathbf{x}_n, \mathbf{w}) - t_n\big)^2 + \frac{N}{2}\ln\beta - \frac{N}{2}\ln(2\pi).$$
Maximizing this log-likelihood over $\mathbf{w}$ is identical to minimizing $E(\mathbf{w}) = \frac{1}{2}\sum_{n=1}^N (y(\mathbf{x}_n, \mathbf{w}) - t_n)^2$.

### 2.2 Sigmoid, Softmax & Cross-Entropy
- **Binary (Logistic Sigmoid):** $\sigma(a) = \frac{1}{1 + e^{-a}}$, with derivative $\sigma'(a) = \sigma(a)(1 - \sigma(a))$.
- **Multiclass (Softmax):**
  $$y_k(\mathbf{a}) = \frac{e^{a_k}}{\sum_{j=1}^K e^{a_j}}.$$
- **Cross-Entropy Loss (one-hot targets $t_{nk} \in \{0,1\}$):**
  $$E(\mathbf{w}) = -\sum_{n=1}^N \sum_{k=1}^K t_{nk} \ln y_k(\mathbf{x}_n, \mathbf{w}).$$
- **Clean Gradient Property:** For linear logits $a_k = \mathbf{w}_k^\top \boldsymbol{\phi}(\mathbf{x})$,
  $$\frac{\partial E_n}{\partial a_k} = y_k - t_k.$$

### 2.3 Bayesian Linear Regression & MAP $\implies$ Weight Decay
With Gaussian prior $p(\mathbf{w}) = \mathcal{N}(\mathbf{w} \mid \mathbf{0}, \alpha^{-1}\mathbf{I})$, maximizing $\ln p(\mathbf{w} \mid \mathbf{t})$ adds $-\frac{\alpha}{2}\|\mathbf{w}\|^2$ to the log-likelihood, yielding **L2 regularization (weight decay)** $\lambda = \alpha/\beta$.

---

## 3. Step-by-Step "Trivial" Details Explained
1. **Why does $\sigma'(a) = \sigma(a)(1-\sigma(a))$?**
   Write $\sigma(a) = (1 + e^{-a})^{-1}$. By chain rule:
   $$\frac{d\sigma}{da} = -1\cdot(1+e^{-a})^{-2}\cdot(-e^{-a}) = \frac{e^{-a}}{(1+e^{-a})^2} = \frac{1}{1+e^{-a}} \cdot \frac{e^{-a}}{1+e^{-a}} = \sigma(a)(1 - \sigma(a)).$$
2. **Why does softmax + cross-entropy simplify to $y_k - t_k$?**
   For one sample, $E = -\sum_j t_j \ln y_j$. Using $\frac{\partial y_j}{\partial a_k} = y_j(\delta_{jk} - y_k)$:
   $$\frac{\partial E}{\partial a_k} = -\sum_{j=1}^K \frac{t_j}{y_j} y_j(\delta_{jk} - y_k) = -\sum_{j=1}^K t_j(\delta_{jk} - y_k) = -t_k + y_k \underbrace{\sum_{j=1}^K t_j}_{=1} = y_k - t_k.$$
3. **Why subtract $\max_j a_j$ in numerical softmax?**
   Adding a constant $c$ to every logit gives $\frac{e^{a_k - c}}{\sum_j e^{a_j - c}} = \frac{e^{-c}e^{a_k}}{e^{-c}\sum_j e^{a_j}} = \frac{e^{a_k}}{\sum_j e^{a_j}}$. Choosing $c = \max_j a_j$ guarantees all exponents are $\le 0$, preventing `exp()` overflow (`inf`/`nan`).
