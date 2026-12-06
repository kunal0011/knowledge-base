# Week 08: Modern CNN Architectures (VGG, Inception, ResNet, MobileNet)

> **Navigation:** [← Week 07](../Week-07-CNN-Foundations-and-Backprop/01-Lecture-Notes.md) | [Course Home](../README.md) | [Quiz & Solutions →](./02-Weekly-Quiz-and-Solutions.md) | [Python Lab →](./week08_modern_cnn.py)

## 1. Beginner Intuition
Simply stacking more Conv layers eventually makes **training error** *worse* (the **degradation problem**), not because of overfitting, but because optimization struggles through deep nonlinear chains. Week 08 covers the architectural breakthroughs that solved scale and efficiency.

## 2. Core Mathematics

### 2.1 Classic Evolution
- **LeNet-5 / AlexNet:** ReLU + Dropout + GPU training.
- **VGG-16:** Uniform $3 \times 3$ convs; most parameters sit in the final Dense FC layers!
- **GoogLeNet / Inception:** Parallel $1\times 1, 3\times 3, 5\times 5$ branches, using **$1\times 1$ bottleneck convs** to slash channel count before expensive $3\times 3 / 5\times 5$ convs.
- **ResNet (He et al., 2015):** Learn residual $\mathcal{F}(\mathbf{x}) = \mathcal{H}(\mathbf{x}) - \mathbf{x}$ via skip connection $\mathbf{y} = \mathcal{F}(\mathbf{x}) + \mathbf{x}$, creating an identity gradient highway!
- **MobileNet (Depthwise-Separable Convolutions):** Factor a standard $K \times K \times C_{\text{in}} \times C_{\text{out}}$ conv into:
  1. **Depthwise** ($K \times K \times C_{\text{in}}$, spatial filtering per channel), +
  2. **Pointwise** ($1 \times 1 \times C_{\text{in}} \times C_{\text{out}}$, channel mixing).
  Compute ratio: $\frac{1}{C_{\text{out}}} + \frac{1}{K^2}$ ($\sim 8\times$–$9\times$ fewer FLOPs for $3\times 3$!).

---

## 3. Step-by-Step "Trivial" Details Explained
1. **Why is Depthwise-Separable Conv $\sim 8$–$9\times$ cheaper than standard $3\times 3$ Conv?**
   Standard conv cost per pixel: $K^2 \cdot C_{\text{in}} \cdot C_{\text{out}}$.
   Depthwise-separable cost per pixel: $K^2 \cdot C_{\text{in}} + C_{\text{in}} \cdot C_{\text{out}}$.
   Dividing the two gives $\frac{1}{C_{\text{out}}} + \frac{1}{K^2}$. For $K=3$ and large $C_{\text{out}} = 256$, $\frac{1}{256} + \frac{1}{9} \approx 0.115$ ($\sim 8.7\times$ reduction!).
2. **Why does a ResNet bottleneck block use $1\times 1 \to 3\times 3 \to 1\times 1$?**
   To run the expensive $3\times 3$ conv on a $4\times$-compressed channel count ($256 \xrightarrow{1\times 1} 64 \xrightarrow{3\times 3} 64 \xrightarrow{1\times 1} 256$).
