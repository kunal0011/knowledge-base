# Chapters 19–20: Solved Numericals

## Numerical 1: Mean-Field Update on a 2-Variable Coupled Binary Posterior
Suppose the true conditional over $h_1, h_2 \in \{0, 1\}$ has log-joint $\ln \tilde{p}(h_1, h_2) = 2 h_1 h_2 - 0.5 h_1 - 0.5 h_2$, and we fit $q(h_1, h_2) = q_1(h_1) q_2(h_2)$ with $\mu_i = q_i(h_i = 1)$:
1. Hold $\mu_2$ fixed. Expected log-joint as a function of $h_1$:
   $\mathbb{E}_{q_2}[\ln \tilde{p}(h_1, h_2)] = (2\mu_2 - 0.5) h_1 - 0.5\mu_2$.
2. Optimal $\mu_1^* = \sigma(2\mu_2 - 0.5)$. Similarly, $\mu_2^* = \sigma(2\mu_1 - 0.5)$.
3. Starting at $\mu_2 = 0.8$: $\mu_1 \leftarrow \sigma(1.6 - 0.5) = \sigma(1.1) = 0.75026$.
   Next $\mu_2 \leftarrow \sigma(2(0.75026) - 0.5) = \sigma(1.00052) = 0.73116$, converging to the fixed point $\mu_1 = \mu_2 \approx 0.713$.

## Numerical 2: Autoregressive Exact Joint Probability
For a 3-bit binary vector $\mathbf{x} = (1, 0, 1)$ under an autoregressive model:
- $p(x_1 = 1) = 0.6$.
- $p(x_2 = 0 \mid x_1 = 1) = 0.7$.
- $p(x_3 = 1 \mid x_1 = 1, x_2 = 0) = 0.8$.
Exact joint probability: $p(\mathbf{x}) = 0.6 \times 0.7 \times 0.8 = 0.336$, $\ln p(\mathbf{x}) = -1.09064$ nats (no partition function needed!).
