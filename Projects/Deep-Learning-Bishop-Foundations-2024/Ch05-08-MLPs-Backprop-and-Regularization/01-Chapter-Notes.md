# Chapters 5–8: MLPs, Backpropagation, Optimization & Regularization

## 1. Beginner Intuition: Deep Networks as Composed Feature Maps
A linear model relies on hand-crafted features $\boldsymbol{\phi}(\mathbf{x})$. A **Multilayer Perceptron (MLP)** learns those features automatically by stacking affine transformations and elementwise nonlinearities:
$$\mathbf{z}^{(l)} = h\big(\mathbf{W}^{(l)} \mathbf{z}^{(l-1)} + \mathbf{b}^{(l)}\big).$$
Without a nonlinearity $h(\cdot)$, stacking linear layers collapses into a single matrix $\mathbf{W}^{(L)}\cdots \mathbf{W}^{(1)}$. With $h(\cdot)$ (ReLU, GELU, $\tanh$), an MLP is a **universal approximator** of continuous functions on compact sets.

## 2. Core Mathematics

### 2.1 Forward & Backward Pass (Backpropagation)
For layer $l$: $\mathbf{a}^{(l)} = \mathbf{W}^{(l)} \mathbf{z}^{(l-1)} + \mathbf{b}^{(l)}$, $\mathbf{z}^{(l)} = h(\mathbf{a}^{(l)})$.
Define the **error signal** $\boldsymbol{\delta}^{(l)} = \frac{\partial E}{\partial \mathbf{a}^{(l)}}$:
1. **Output layer:** $\boldsymbol{\delta}^{(L)} = \frac{\partial E}{\partial \mathbf{a}^{(L)}}$ (e.g. $\mathbf{y} - \mathbf{t}$ for MSE/softmax-CE).
2. **Backpropagate error:**
   $$\boldsymbol{\delta}^{(l)} = \big((\mathbf{W}^{(l+1)})^\top \boldsymbol{\delta}^{(l+1)}\big) \odot h'(\mathbf{a}^{(l)}).$$
3. **Parameter gradients:**
   $$\frac{\partial E}{\partial \mathbf{W}^{(l)}} = \boldsymbol{\delta}^{(l)} (\mathbf{z}^{(l-1)})^\top, \qquad \frac{\partial E}{\partial \mathbf{b}^{(l)}} = \boldsymbol{\delta}^{(l)}.$$

### 2.2 Optimization: Momentum & Adam
- **SGD with Momentum:** $\mathbf{v}_t = \mu \mathbf{v}_{t-1} - \eta \mathbf{g}_t$, $\mathbf{w}_{t+1} = \mathbf{w}_t + \mathbf{v}_t$.
- **Adam (Adaptive Moment Estimation):**
  $$\mathbf{m}_t = \beta_1 \mathbf{m}_{t-1} + (1-\beta_1)\mathbf{g}_t, \quad \mathbf{v}_t = \beta_2 \mathbf{v}_{t-1} + (1-\beta_2)\mathbf{g}_t^2,$$
  $$\hat{\mathbf{m}}_t = \frac{\mathbf{m}_t}{1-\beta_1^t}, \quad \hat{\mathbf{v}}_t = \frac{\mathbf{v}_t}{1-\beta_2^t}, \quad \mathbf{w}_{t+1} = \mathbf{w}_t - \eta \frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t} + \epsilon}.$$

### 2.3 Regularization & Normalization
- **Inverted Dropout:** During training, mask activations with $r_i \sim \text{Bernoulli}(p)$ and scale by $1/p$ so $\mathbb{E}[r_i z_i / p] = z_i$ at test time without rescaling.
- **BatchNorm / LayerNorm:** Normalize activations to zero mean, unit variance, then apply learnable scale $\gamma$ and shift $\beta$ to preserve expressive power and stabilize gradients.

---

## 3. Step-by-Step "Trivial" Details Explained
1. **Why is $\frac{\partial E}{\partial W_{ij}^{(l)}} = \delta_i^{(l)} z_j^{(l-1)}$?**
   Because $a_i^{(l)} = \sum_k W_{ik}^{(l)} z_k^{(l-1)} + b_i^{(l)}$. Changing $W_{ij}^{(l)}$ affects *only* $a_i^{(l)}$, with partial derivative $\frac{\partial a_i^{(l)}}{\partial W_{ij}^{(l)}} = z_j^{(l-1)}$. By chain rule, $\frac{\partial E}{\partial W_{ij}^{(l)}} = \frac{\partial E}{\partial a_i^{(l)}} \frac{\partial a_i^{(l)}}{\partial W_{ij}^{(l)}} = \delta_i^{(l)} z_j^{(l-1)}$.
2. **Why does Adam divide by $1 - \beta_1^t$?**
   At $t=1$ with $\mathbf{m}_0 = \mathbf{0}$ and $\beta_1 = 0.9$, $\mathbf{m}_1 = 0.1 \mathbf{g}_1$ is $10\times$ too small! Dividing by $1 - 0.9^1 = 0.1$ gives $\hat{\mathbf{m}}_1 = \mathbf{g}_1$, removing initialization bias.
3. **Why use He/Kaiming initialization $\text{Var}(W) = \frac{2}{n_{\text{in}}}$ for ReLU?**
   ReLU zeroes out half the activations (assuming symmetric pre-activations), cutting variance by $1/2$. Setting $\text{Var}(W) = \frac{2}{n_{\text{in}}}$ keeps $\text{Var}(z^{(l)}) \approx \text{Var}(z^{(l-1)})$ across deep layers.
