# Week 05: NPTEL Quiz & Worked Solutions

> **Navigation:** [← Lecture Notes](./01-Lecture-Notes.md) | [Course Home](../README.md) | [Python Lab →](./week05_reg_norm.py)

### Q1 [NAT] — He Initialization Standard Deviation
A ReLU dense layer has $n_{\text{in}} = 200$ inputs. Under He normal initialization $\mathcal{N}(0, 2/n_{\text{in}})$, what is the standard deviation $\sigma$?
<details><summary>Solution</summary>$\text{Var}(W) = \frac{2}{200} = 0.01 \implies \sigma = \sqrt{0.01} = \mathbf{0.1}$.</details>

### Q2 [NAT] — BatchNorm Output
A feature across a batch of size 4 is $[2, 4, 6, 8]$. With $\gamma = 2, \beta = 1, \epsilon = 0$, compute the BatchNorm output for the element $x = 8$.
<details><summary>Solution</summary>Mean $\mu = 5$, variance $\sigma^2 = \frac{9+1+1+9}{4} = 5$, $\sigma = \sqrt{5}$. $\hat{x} = \frac{8-5}{\sqrt{5}} = \frac{3}{\sqrt{5}} \approx 1.34164$. Output $y = 2(1.34164) + 1 = \mathbf{3.68328}$.</details>
