# Week 04: Optimization, Momentum & Adaptive Methods

> **Navigation:** [← Week 03](../Week-03-Backpropagation-and-Losses/01-Lecture-Notes.md) | [Course Home](../README.md) | [Quiz & Solutions →](./02-Weekly-Quiz-and-Solutions.md) | [Python Lab →](./week04_optimizers.py)

## 1. Beginner Intuition
Plain gradient descent zig-zags violently across steep narrow valleys (**ill-conditioned loss surfaces**). Modern optimizers fix this in two ways:
1. **Momentum / Nesterov NAG:** Add velocity to smooth out oscillations and accelerate along consistent directions.
2. **AdaGrad / RMSProp / Adam / AdamW:** Adapt the learning rate **per parameter** using the history of squared gradients.

## 2. Core Mathematics

### 2.1 Momentum & Nesterov Accelerated Gradient (NAG)
- **Classical Momentum:** $\mathbf{v}_t = \beta \mathbf{v}_{t-1} + \eta \nabla \mathcal{L}(\mathbf{w}_t)$, $\mathbf{w}_{t+1} = \mathbf{w}_t - \mathbf{v}_t$.
- **Nesterov NAG ("look ahead before computing gradient"):**
  $$\mathbf{v}_t = \beta \mathbf{v}_{t-1} + \eta \nabla \mathcal{L}(\mathbf{w}_t - \beta \mathbf{v}_{t-1}), \qquad \mathbf{w}_{t+1} = \mathbf{w}_t - \mathbf{v}_t.$$

### 2.2 RMSProp & Adam / AdamW
- **RMSProp:** $\mathbf{s}_t = \rho \mathbf{s}_{t-1} + (1-\rho)\mathbf{g}_t^2$, $\mathbf{w}_{t+1} = \mathbf{w}_t - \frac{\eta}{\sqrt{\mathbf{s}_t} + \epsilon}\mathbf{g}_t$.
- **Adam:** Combines Momentum ($\mathbf{m}_t$) + RMSProp ($\mathbf{v}_t$) + bias correction ($\hat{\mathbf{m}}_t = \frac{\mathbf{m}_t}{1-\beta_1^t}$, $\hat{\mathbf{v}}_t = \frac{\mathbf{v}_t}{1-\beta_2^t}$).
- **AdamW:** Decouples weight decay $-\eta \lambda \mathbf{w}_t$ from the adaptive gradient step.

---

## 3. Step-by-Step "Trivial" Details Explained
1. **Why does AdaGrad stop learning on deep networks, and how does RMSProp fix it?**
   AdaGrad sums *all* past squared gradients $\mathbf{s}_t = \sum_{\tau=1}^t \mathbf{g}_\tau^2$, which grows monotonically forever until $\frac{\eta}{\sqrt{\mathbf{s}_t}} \to 0$. RMSProp uses an **exponential moving average** $\rho \mathbf{s}_{t-1} + (1-\rho)\mathbf{g}_t^2$ so old gradients decay away!
2. **Why does Nesterov NAG overshoot less than Classical Momentum?**
   Classical Momentum computes the gradient *before* taking the momentum jump. Nesterov jumps first ($\mathbf{w}_t - \beta \mathbf{v}_{t-1}$) and measures the slope at the *landing spot* — if it's about to climb the opposite wall, the gradient immediately applies brakes!
