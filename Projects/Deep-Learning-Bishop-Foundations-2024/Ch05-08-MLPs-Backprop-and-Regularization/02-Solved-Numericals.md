# Chapters 5–8: Solved Numericals

## Numerical 1: Hand-Tracing Backprop on a 1-2-1 ReLU MLP
Let $x = 2.0$, target $t = 5.0$, squared error $E = \frac{1}{2}(y - t)^2$.
Layer 1: $\mathbf{W}^{(1)} = [1.0, -0.5]^\top$, $\mathbf{b}^{(1)} = [0.0, 1.5]^\top$, ReLU activation.
Layer 2: $\mathbf{W}^{(2)} = [2.0, -1.0]$, $b^{(2)} = 0.5$, linear output.
1. **Forward:**
   - $\mathbf{a}^{(1)} = [1.0(2)+0, -0.5(2)+1.5]^\top = [2.0, 0.5]^\top$.
   - $\mathbf{z}^{(1)} = \text{ReLU}(\mathbf{a}^{(1)}) = [2.0, 0.5]^\top$.
   - $y = 2.0(2.0) - 1.0(0.5) + 0.5 = 4.0$.
   - Loss $E = \frac{1}{2}(4.0 - 5.0)^2 = 0.5$.
2. **Backward:**
   - $\delta^{(2)} = y - t = -1.0$.
   - $\nabla_{\mathbf{W}^{(2)}} E = \delta^{(2)} (\mathbf{z}^{(1)})^\top = [-2.0, -0.5]$, $\frac{\partial E}{\partial b^{(2)}} = -1.0$.
   - $\boldsymbol{\delta}^{(1)} = ((\mathbf{W}^{(2)})^\top \delta^{(2)}) \odot \mathbb{I}(\mathbf{a}^{(1)} > 0) = [-2.0, 1.0]^\top \odot [1, 1]^\top = [-2.0, 1.0]^\top$.
   - $\nabla_{\mathbf{W}^{(1)}} E = \boldsymbol{\delta}^{(1)} x = [-4.0, 2.0]^\top$, $\nabla_{\mathbf{b}^{(1)}} E = [-2.0, 1.0]^\top$.

## Numerical 2: One Step of Adam
Suppose at $t=1$, scalar gradient $g_1 = 2.0$, $\eta = 0.1$, $\beta_1 = 0.9$, $\beta_2 = 0.999$, $\epsilon = 10^{-8}$, $m_0 = v_0 = 0$:
- $m_1 = 0.1(2.0) = 0.2 \implies \hat{m}_1 = \frac{0.2}{1 - 0.9} = 2.0$.
- $v_1 = 0.001(4.0) = 0.004 \implies \hat{v}_1 = \frac{0.004}{1 - 0.999} = 4.0$.
- Update: $\Delta w = -0.1 \cdot \frac{2.0}{\sqrt{4.0} + 10^{-8}} \approx -0.1$.

## Numerical 3: LayerNorm on a Single Feature Vector
Given $\mathbf{x} = [2.0, 4.0, 6.0]$:
- Mean $\mu = 4.0$, variance $\sigma^2 = \frac{(-2)^2 + 0^2 + 2^2}{3} = \frac{8}{3} \approx 2.6667$, std $\sigma \approx 1.6330$.
- Normalized $\hat{\mathbf{x}} = [-1.2247, 0.0, 1.2247]$.
