# Chapters 1–4: Deep Learning Foundations, Probabilities & Single-Layer Networks

| Field | Details |
|---|---|
| **Module** | [Deep Learning — Bishop & Bishop (2024)](../README.md) |
| **Book Chapters** | Chapters 1–4 |
| **Prerequisites** | Linear Algebra, Basic Probability & Calculus |
| **Companion Lab** | [ch01_04_foundations.py](ch01_04_foundations.py) |
| **Solved Numericals** | [02-Solved-Numericals.md](02-Solved-Numericals.md) |
| **Key Concepts** | Conditional Likelihood, Gaussian MLE, Softmax, Cross-Entropy, MAP Weight Decay |

---

## 1. Chapter Overview & Visual Architecture

Chapters 1–4 establish the probabilistic lens that unifies all of deep learning in Bishop & Bishop (2024). Rather than treating loss functions as ad-hoc heuristics, we derive Mean Squared Error (MSE) and Cross-Entropy directly from Maximum Likelihood Estimation (MLE), and L2 regularization directly from Maximum A Posteriori (MAP) estimation. These single-layer linear models form the output head of every deep neural network studied in later chapters.

```mermaid
flowchart LR
    X["Input Features x (R^D)"] --> Phi["Basis / Linear Map a = W^T phi(x)"]
    Phi --> Reg["Regression Head: y = a (Gaussian MLE -> MSE)"]
    Phi --> Cls["Classification Head: y = softmax(a) (Categorical MLE -> Cross-Entropy)"]
    Prior["Gaussian Prior p(w)"] --> MAP["MAP Objective (+ L2 Weight Decay)"]
    Reg --> MAP
    Cls --> MAP
```

---

## 2. Beginner Intuition: Why Probabilistic Thinking?

A neural network is not just a curve-fitter; in Bishop's view, it is a **parametric model of a conditional probability distribution** $p(t \mid \mathbf{x}, \mathbf{w})$.
- For **regression**, predicting a mean $\mu(\mathbf{x}, \mathbf{w})$ and assuming Gaussian noise $t \sim \mathcal{N}(\mu, \sigma^2)$ yields **Mean Squared Error (MSE)** directly from Maximum Likelihood Estimation (MLE).
- For **classification**, predicting class probabilities $\pi_k(\mathbf{x}, \mathbf{w})$ via **softmax** and assuming a Categorical distribution yields **Cross-Entropy Loss** directly from MLE.
- Without a probabilistic framing, choosing between MSE, cross-entropy, or L2 penalties feels arbitrary; with it, every objective corresponds to an explicit assumption about data noise and parameter priors.

---

## 3. Core Mathematics & Derivations

Let the dataset consist of $N$ i.i.d. observations $\{(\mathbf{x}_n, t_n)\}_{n=1}^N$ with design/feature matrix $\mathbf{\Phi} \in \mathbb{R}^{N \times M}$ (where row $n$ is $\mathbf{\phi}(\mathbf{x}_n)^\top \in \mathbb{R}^{1 \times M}$) and weight vector $\mathbf{w} \in \mathbb{R}^M$ (or weight matrix $\mathbf{W} \in \mathbb{R}^{M \times K}$ for $K$-class classification).

### 3.1 Gaussian MLE $\implies$ Squared Error
Given $p(t \mid \mathbf{x}, \mathbf{w}, \beta) = \mathcal{N}(t \mid y(\mathbf{x}, \mathbf{w}), \beta^{-1})$ where $\beta = 1/\sigma^2$ is the precision:

$$
\ln p(\mathbf{t} \mid \mathbf{X}, \mathbf{w}, \beta) = -\frac{\beta}{2} \sum_{n=1}^N \big(y(\mathbf{x}_n, \mathbf{w}) - t_n\big)^2 + \frac{N}{2}\ln\beta - \frac{N}{2}\ln(2\pi).
$$

Maximizing this log-likelihood over $\mathbf{w}$ is identical to minimizing $E(\mathbf{w}) = \frac{1}{2}\sum_{n=1}^N (y(\mathbf{x}_n, \mathbf{w}) - t_n)^2$. For a linear model $\mathbf{y} = \mathbf{\Phi}\mathbf{w} \in \mathbb{R}^N$, setting $\nabla_{\mathbf{w}} E = \mathbf{0}$ yields the normal equations and MLE noise variance:

$$
\mathbf{w}_{\text{MLE}} = (\mathbf{\Phi}^\top \mathbf{\Phi})^{-1}\mathbf{\Phi}^\top \mathbf{t}, \qquad \sigma_{\text{MLE}}^2 = \frac{1}{N}\sum_{n=1}^N \big(y(\mathbf{x}_n, \mathbf{w}_{\text{MLE}}) - t_n\big)^2.
$$

### 3.2 Sigmoid, Softmax & Cross-Entropy
- **Binary (Logistic Sigmoid):** $\sigma(a) = \frac{1}{1 + e^{-a}}$, with derivative $\sigma'(a) = \sigma(a)(1 - \sigma(a))$.
- **Multiclass (Softmax):** For logits $\mathbf{a} \in \mathbb{R}^K$:

$$
y_k(\mathbf{a}) = \frac{e^{a_k}}{\sum_{j=1}^K e^{a_j}}.
$$

- **Cross-Entropy Loss (one-hot targets $\mathbf{t}_n \in \{0,1\}^K$):**

$$
E(\mathbf{w}) = -\sum_{n=1}^N \sum_{k=1}^K t_{nk} \ln y_k(\mathbf{x}_n, \mathbf{w}).
$$

- **Clean Gradient Property:** For linear logits $a_k = \mathbf{w}_k^\top \mathbf{\phi}(\mathbf{x})$,

$$
\frac{\partial E_n}{\partial a_k} = y_k - t_k.
$$

### 3.3 Bayesian Linear Regression & MAP $\implies$ Weight Decay
With Gaussian prior $p(\mathbf{w}) = \mathcal{N}(\mathbf{w} \mid \mathbf{0}, \alpha^{-1}\mathbf{I}_M)$, maximizing $\ln p(\mathbf{w} \mid \mathbf{t}) = \ln p(\mathbf{t} \mid \mathbf{w}) + \ln p(\mathbf{w}) + \text{const}$ adds $-\frac{\alpha}{2}\Vert\mathbf{w}\Vert_2^2$ to the log-likelihood, yielding **L2 regularization (weight decay)** $\lambda = \alpha/\beta$:

$$
\mathbf{w}_{\text{MAP}} = (\mathbf{\Phi}^\top \mathbf{\Phi} + \lambda \mathbf{I}_M)^{-1}\mathbf{\Phi}^\top \mathbf{t}.
$$

### 3.4 Step-by-Step "Trivial" Details Explained
1. **Why does $\sigma'(a) = \sigma(a)(1-\sigma(a))$?**
   Write $\sigma(a) = (1 + e^{-a})^{-1}$. By the chain rule:

$$
\frac{d\sigma}{da} = -1\cdot(1+e^{-a})^{-2}\cdot(-e^{-a}) = \frac{e^{-a}}{(1+e^{-a})^2} = \frac{1}{1+e^{-a}} \cdot \frac{e^{-a}}{1+e^{-a}} = \sigma(a)(1 - \sigma(a)).
$$

2. **Why does softmax + cross-entropy simplify to $y_k - t_k$?**
   For one sample, $E = -\sum_j t_j \ln y_j$. Applying the quotient rule to $y_j = e^{a_j} / \sum_m e^{a_m}$ gives $\frac{\partial y_j}{\partial a_k} = y_j(\delta_{jk} - y_k)$, where $\delta_{jk}$ is the Kronecker delta ($\delta_{jk} = 1$ if $j=k$, else $0$):

$$
\frac{\partial E}{\partial a_k} = -\sum_{j=1}^K \frac{t_j}{y_j} y_j(\delta_{jk} - y_k) = -\sum_{j=1}^K t_j(\delta_{jk} - y_k) = -t_k + y_k \underbrace{\sum_{j=1}^K t_j}_{=1} = y_k - t_k.
$$

3. **Why subtract $\max_j a_j$ in numerical softmax?**
   Adding a constant $c$ to every logit gives $\frac{e^{a_k - c}}{\sum_j e^{a_j - c}} = \frac{e^{-c}e^{a_k}}{e^{-c}\sum_j e^{a_j}} = \frac{e^{a_k}}{\sum_j e^{a_j}}$. Choosing $c = \max_j a_j$ guarantees all exponents are $\le 0$, preventing `exp()` overflow (`inf`/`nan`).

---

## 4. Algorithms, Failure Modes & Edge Cases

### Log-Sum-Exp Stabilized Softmax & Cross-Entropy
Never compute `exp(a)` directly on raw logits. Compute $m = \max_j a_j$, evaluate $\ln \sum_j e^{a_j - m} + m$, and compute cross-entropy directly in log-space (`log_softmax`) to avoid $\ln(0)$ underflow when a predicted probability rounds to zero.

### Common Failure Modes
- **Rank-Deficient $\mathbf{\Phi}^\top \mathbf{\Phi}$:** When $M > N$ or features are collinear, $(\mathbf{\Phi}^\top \mathbf{\Phi})^{-1}$ is singular. Adding $\lambda \mathbf{I}_M$ (MAP / Ridge) guarantees strict positive-definiteness and invertibility.
- **MLE Variance Underestimation:** $\sigma_{\text{MLE}}^2$ divides by $N$ rather than $N - M$, systematically underestimating true noise variance in small samples.
- **Sigmoid Saturation:** For $|a| \gg 0$, $\sigma'(a) \approx 0$. Pairing sigmoid/softmax with MSE instead of cross-entropy reintroduces the $\sigma'(a)$ factor into the gradient and stalls learning.

---

## 5. Lab & Companion Walkthrough

- **Solved Numericals ([02-Solved-Numericals.md](02-Solved-Numericals.md)):** Works through three hand-computed problems: (1) Gaussian MLE precision and optimal weights, (2) stabilized softmax, cross-entropy, and logit gradients, and (3) MAP weight decay shrinkage.
- **Python Verification Lab ([ch01_04_foundations.py](ch01_04_foundations.py)):** Implements `stable_softmax` and numerically verifies `w_mle`, `sigma2_mle`, cross-entropy `ce`, logit gradient `grad_a`, and `w_map` against the closed-form solutions.

---

## 6. Summary & Key Takeaways

- **Losses come from likelihoods:** Gaussian noise $\implies$ MSE; Categorical targets $\implies$ Cross-Entropy.
- **Regularization comes from priors:** A zero-mean isotropic Gaussian prior on $\mathbf{w}$ produces L2 weight decay $\lambda = \alpha/\beta$.
- **Clean output gradients:** Combining canonical links (linear + MSE, softmax + cross-entropy) yields simple linear error signals $\mathbf{y} - \mathbf{t}$.
- **Numerical stability is mandatory:** Always shift logits by $\max_j a_j$ before exponentiating.

---
← Start of Module | [Module Index](../README.md) | [Next: Ch 05–08 MLPs, Backprop & Regularization →](../Ch05-08-MLPs-Backprop-and-Regularization/01-Chapter-Notes.md)
