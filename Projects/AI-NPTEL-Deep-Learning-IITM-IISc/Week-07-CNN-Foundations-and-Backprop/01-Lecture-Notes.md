# Week 07: CNN Foundations, Receptive Fields & Conv Backpropagation

> **Navigation:** [← Week 06](../Week-06-Autoencoders-Representation-and-MidSem/01-Lecture-Notes.md) | [Course Home](../README.md) | [Quiz & Solutions →](./02-Weekly-Quiz-and-Solutions.md) | [Python Lab →](./week07_cnn_conv.py)

## 1. Beginner Intuition
Flattening a $224 \times 224 \times 3$ image into a dense MLP requires millions of weights in layer 1 alone and loses 2D spatial structure. **Convolutional Neural Networks (CNNs)** exploit **sparse connectivity** and **parameter sharing**, sliding small filters across the image to detect local patterns anywhere.

## 2. Core Mathematics

### 2.1 Output Dimensions & Dilated Convolutions
For input $H_{\text{in}}$, kernel $K$, padding $P$, stride $S$, dilation $D$:
$$K_{\text{eff}} = D(K - 1) + 1, \qquad H_{\text{out}} = \left\lfloor \frac{H_{\text{in}} + 2P - K_{\text{eff}}}{S} \right\rfloor + 1.$$

### 2.2 Receptive Field Growth
With stride $S_l$, kernel $K_l$, and cumulative stride $J_{l-1} = \prod_{i=1}^{l-1} S_i$:
$$r_l = r_{l-1} + (K_l - 1) J_{l-1}.$$
Two stacked $3 \times 3$ convs ($S=1$) have the exact same $5 \times 5$ receptive field as one $5 \times 5$ conv, with fewer params ($18 C^2$ vs $25 C^2$) and $2\times$ the nonlinearities!

### 2.3 Backprop Through Conv2D & MaxPool
- **Conv2D backward:** Gradient w.r.t. input is a **transposed (full) convolution** with the $180^\circ$-rotated kernel!
- **MaxPool backward:** Routes $100\%$ of the upstream gradient strictly to the winning $\arg\max$ index inside each pooling window (`0` elsewhere).

---

## 3. Step-by-Step "Trivial" Details Explained
1. **How many parameters are in a Conv2D layer vs. a Dense layer?**
   A Conv2D layer with $C_{\text{in}}$ input channels, $C_{\text{out}}$ filters of size $K\times K$ has $(K \cdot K \cdot C_{\text{in}} + 1) C_{\text{out}}$ parameters — **completely independent of image height $H$ and width $W$**!
2. **Why does MaxPool route gradients only to the winning pixel?**
   Because $y = \max(x_1, x_2, x_3, x_4)$ depends locally only on whichever $x_i$ is strictly largest ($\frac{\partial y}{\partial x_{i^*}} = 1$, and $\frac{\partial y}{\partial x_{j \ne i^*}} = 0$).
