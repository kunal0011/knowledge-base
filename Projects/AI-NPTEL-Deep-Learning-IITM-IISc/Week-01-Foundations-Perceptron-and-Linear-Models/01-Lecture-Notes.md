# Week 01: Foundations, McCulloch-Pitts, Perceptron & Linear Models

> **Navigation:** [Course Home](../README.md) | [Quiz & Solutions →](./02-Weekly-Quiz-and-Solutions.md) | [Python Lab →](./week01_perceptron.py)

## 1. Beginner Intuition
Every deep neural network is built out of tiny computational units inspired by biological neurons. Week 01 traces the evolution from **threshold logic gates** (McCulloch-Pitts, 1943) to **learnable hyperplanes** (Rosenblatt's Perceptron, 1958) and **probabilistic linear classifiers** (Logistic Regression).

## 2. Core Mathematics

### 2.1 McCulloch-Pitts Neuron & Linear Separability
Given binary inputs $x_i \in \{0, 1\}$ (with optional inhibitory inputs that veto output to $0$):
$$y = \mathbb{I}\!\left(\sum_{i=1}^d x_i \ge \theta\right).$$
A single threshold unit implements **AND** ($\theta = d$), **OR** ($\theta = 1$), and **NOT**, **but fails on XOR** because $(0,0), (1,1)$ and $(0,1), (1,0)$ are not linearly separable in $\mathbb{R}^2$.

### 2.2 Rosenblatt's Perceptron & Convergence Theorem
With real weights $\mathbf{w} \in \mathbb{R}^d$, bias $b$, and labels $y \in \{-1, +1\}$:
$$\hat{y} = \text{sign}(\mathbf{w}^\top \mathbf{x} + b).$$
**Perceptron Update Rule** (only on misclassified point $y_i(\mathbf{w}^\top \mathbf{x}_i + b) \le 0$):
$$\mathbf{w} \leftarrow \mathbf{w} + \eta y_i \mathbf{x}_i, \qquad b \leftarrow b + \eta y_i.$$
**Novikoff's Convergence Theorem:** If data is linearly separable with margin $\gamma > 0$ and $\|\mathbf{x}_i\| \le R$, the Perceptron makes at most $\left(\frac{R}{\gamma}\right)^2$ mistakes before converging!

### 2.3 Linear & Logistic Regression
- **Linear Regression (MSE):** $\hat{\mathbf{w}} = (\mathbf{X}^\top \mathbf{X})^{-1}\mathbf{X}^\top \mathbf{y}$.
- **Logistic Regression:** $P(y=1 \mid \mathbf{x}) = \sigma(\mathbf{w}^\top \mathbf{x} + b) = \frac{1}{1 + e^{-(\mathbf{w}^\top \mathbf{x} + b)}}$, trained via Binary Cross-Entropy.

---

## 3. Step-by-Step "Trivial" Details Explained
1. **Why does adding $y_i \mathbf{x}_i$ fix a misclassified point?**
   Before update: $y_i(\mathbf{w}^\top \mathbf{x}_i) \le 0$. After $\mathbf{w}_{\text{new}} = \mathbf{w} + y_i \mathbf{x}_i$:
   $$y_i(\mathbf{w}_{\text{new}}^\top \mathbf{x}_i) = y_i(\mathbf{w}^\top \mathbf{x}_i) + \underbrace{y_i^2}_{=1} \|\mathbf{x}_i\|^2 > y_i(\mathbf{w}^\top \mathbf{x}_i).$$
   The signed margin strictly increases by $\|\mathbf{x}_i\|^2$!
2. **Why can't a single Perceptron solve XOR?**
   Suppose $w_1 x_1 + w_2 x_2 + b$ separates $(0,1), (1,0)$ ($\ge 0$) from $(0,0), (1,1)$ ($< 0$). Then:
   $b < 0$, $w_1 + b \ge 0$, $w_2 + b \ge 0$, $w_1 + w_2 + b < 0$. Adding the two middle inequalities gives $w_1 + w_2 + 2b \ge 0$, which contradicts $b < 0$ and $w_1 + w_2 + b < 0$!
