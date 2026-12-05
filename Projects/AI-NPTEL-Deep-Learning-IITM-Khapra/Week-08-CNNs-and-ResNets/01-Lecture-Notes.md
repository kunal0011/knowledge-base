# Week 08: Convolutional Neural Networks (CNNs) and Residual Networks (ResNets)

> **Course:** Deep Learning (IIT Madras — Prof. Mitesh Khapra NPTEL Style)  
> **Prerequisites:** [Week 07: Normalization & Initialization](../Week-07-Normalization-and-Initialization/01-Lecture-Notes.md)  
> **Companion Lab:** [week08_cnn_pytorch.py](week08_cnn_pytorch.py)

---

## 1. Intuition & Motivation (101 Story)

Suppose you feed a $224 \times 224$ RGB image ($224 \times 224 \times 3 = 150,528$ pixels) into a standard MLP with a 1,000-unit hidden layer:
- That **single first layer** needs $150,528 \times 1,000 \approx \mathbf{150\text{ million}}$ parameters!
- Worse, if a cat shifts 5 pixels to the right, every weight sees a completely different input index—the MLP has no **translation invariance**.

**Convolutional Neural Networks (CNNs)** exploit two physical priors of images:
1. **Local Connectivity:** Nearby pixels form edges and textures; a $3 \times 3$ kernel looks only at a local patch.
2. **Weight Sharing:** An edge detector useful in the top-left corner is equally useful in the bottom-right corner—so slide the **same** $3 \times 3$ filter across the entire image!

Later, when researchers stacked 56 convolutional layers, they hit a shocking paradox (**Degradation Problem**): a 56-layer plain CNN had *higher training error* than a 20-layer CNN—not overfitting, but an optimization failure! **ResNets (He et al., 2016)** solved this with **skip (residual) connections** $\mathbf{y} = \mathcal{F}(\mathbf{x}) + \mathbf{x}$, creating a direct gradient superhighway.

---

## 2. Key Idea & Geometric Interpretation

### 2.1 Convolution, Receptive Field, and Equivariance
- **Translation Equivariance:** Shifting the input image by $(\Delta x, \Delta y)$ shifts the feature map by $(\Delta x, \Delta y)$ without changing the extracted features. Pooling (Max/Avg Pool) + Global Average Pooling then turns equivariance into **translation invariance**.
- **Receptive Field Growth:** A $3 \times 3$ filter sees a $3 \times 3$ patch. Two stacked $3 \times 3$ layers have a $5 \times 5$ effective receptive field using only $2 \times 9 = 18$ weights (vs. $25$ for a single $5 \times 5$ filter) and two nonlinearities instead of one!

### 2.2 Why Residual Connections Work (Gradient Superhighway)
In a plain network, learning the identity function $H(\mathbf{x}) = \mathbf{x}$ through nonlinear ReLU layers is surprisingly hard. In a **Residual Block**, we reparameterize $H(\mathbf{x}) = \mathcal{F}(\mathbf{x}) + \mathbf{x}$: if an extra layer isn't needed, the optimizer simply pushes $\mathcal{F}(\mathbf{x}) \to \mathbf{0}$ (which $L_2$ weight decay helps naturally!). Moreover, backward gradients flow directly through the $+1$ identity branch without decaying!

---

## 3. Mathematical Formulation & Complete Derivations

### 3.1 Output Spatial Dimension & Parameter Count Formulas
For an input of size $H_{\text{in}} \times W_{\text{in}} \times C_{\text{in}}$, $C_{\text{out}}$ kernels of spatial size $K_h \times K_w$, padding $P$, stride $S$, and dilation $D$:

$$
H_{\text{out}} = \left\lfloor \frac{H_{\text{in}} + 2P - D(K_h - 1) - 1}{S} \right\rfloor + 1
$$

(When $D = 1$, standard convolution: $H_{\text{out}} = \lfloor \frac{H_{\text{in}} + 2P - K_h}{S} \rfloor + 1$.)

**Parameter Count:** Each of the $C_{\text{out}}$ filters spans **all** $C_{\text{in}}$ input channels:

$$
\text{Params} = C_{\text{out}} \times (K_h \times K_w \times C_{\text{in}} + 1) \quad (\text{or without }+1 \text{ if } \texttt{bias=False})
$$

**$1 \times 1$ Convolutions (Network-in-Network / Bottleneck):** A $1 \times 1$ conv acts as a per-pixel MLP across channels, projecting $C_{\text{in}} \to C_{\text{out}}$ with $C_{\text{in}} C_{\text{out}}$ parameters to reduce channel dimensionality before expensive $3 \times 3$ convolutions (e.g., ResNet-50 bottleneck: $1\times 1$ reduce $\to 3\times 3 \to 1\times 1$ expand).

**Depthwise Separable Convolutions (MobileNet):** Factorizes a standard $K \times K \times C_{\text{in}} \to C_{\text{out}}$ conv into:
1. **Depthwise:** $C_{\text{in}}$ spatial $K \times K$ filters (1 per channel): $K^2 C_{\text{in}}$ params.
2. **Pointwise:** $1 \times 1$ conv mixing channels: $C_{\text{in}} C_{\text{out}}$ params.
Compute/parameter reduction ratio: $\frac{K^2 C_{\text{in}} + C_{\text{in}} C_{\text{out}}}{K^2 C_{\text{in}} C_{\text{out}}} = \frac{1}{C_{\text{out}}} + \frac{1}{K^2}$ ($\approx 8\text{--}9\times$ cheaper for $K=3$!).

### 3.2 Effective Receptive Field Recursion
Let $r_l$ be the receptive field size after layer $l$, and $j_l = \prod_{i=1}^l S_i$ be the cumulative stride ("jump") up to layer $l$ (with $r_0 = 1, j_0 = 1$):

$$
r_l = r_{l-1} + (K_l - 1) \cdot j_{l-1}, \qquad j_l = j_{l-1} \cdot S_l
$$

### 3.3 Exact Gradient Flow in ResNets
Consider $L$ stacked residual blocks: $\mathbf{x}_{l+1} = \mathbf{x}_l + \mathcal{F}(\mathbf{x}_l, W_l)$. Unrolling from $l$ to $L$:

$$
\mathbf{x}_L = \mathbf{x}_l + \sum_{i=l}^{L-1} \mathcal{F}(\mathbf{x}_i, W_i)
$$

Differentiating the loss $\mathcal{L}$ with respect to $\mathbf{x}_l$:

$$
\frac{\partial \mathcal{L}}{\partial \mathbf{x}_l} = \frac{\partial \mathcal{L}}{\partial \mathbf{x}_L} \frac{\partial \mathbf{x}_L}{\partial \mathbf{x}_l} = \frac{\partial \mathcal{L}}{\partial \mathbf{x}_L} \left(I + \frac{\partial}{\partial \mathbf{x}_l} \sum_{i=l}^{L-1} \mathcal{F}(\mathbf{x}_i, W_i)\right)
$$

Even if the weight-path Jacobian $\frac{\partial}{\partial \mathbf{x}_l}\sum \mathcal{F}$ is tiny or badly conditioned, the **$I$ (identity)** term guarantees that $\frac{\partial \mathcal{L}}{\partial \mathbf{x}_L}$ flows directly back to **every** earlier layer $\mathbf{x}_l$ undiminished!

---

## 4. Research Context & Landmark Papers

| Paper | Authors & Year | Key Contribution |
| :--- | :--- | :--- |
| **LeNet-5** | LeCun et al. (1998) | Pioneered conv + pooling + backprop for handwritten digit recognition. |
| **AlexNet / VGGNet** | Krizhevsky et al. (2012); Simonyan & Zisserman (2014) | Proved deep $3 \times 3$ stacked CNNs dominate ImageNet. |
| **Deep Residual Learning (ResNet)** | He et al. (2016) | Skip connections $\mathcal{F}(\mathbf{x}) + \mathbf{x}$ enabled 152+ layer networks. |
| **MobileNets** | Howard et al. (2017) | Depthwise separable convolutions for $8\text{--}9\times$ fewer FLOPs. |

---

## 5. Worked Numericals

### Numerical 1: Output Shape & Parameter Count
An input tensor of shape $(B, 3, 64, 64)$ passes through `Conv2d(in_channels=3, out_channels=16, kernel_size=5, stride=2, padding=2, bias=True)`. Compute the output spatial size $(H_{\text{out}}, W_{\text{out}})$ and total parameters.

**Solution:**
- $H_{\text{out}} = \left\lfloor \frac{64 + 2(2) - 5}{2} \right\rfloor + 1 = \left\lfloor \frac{63}{2} \right\rfloor + 1 = 31 + 1 = 32$. Output shape: $(B, 16, 32, 32)$.
- Parameters: $16 \times (5 \times 5 \times 3 + 1) = 16 \times (75 + 1) = 16 \times 76 = 1,216$.

### Numerical 2: Receptive Field Calculation
Compute the receptive field $r_3$ after:
1. Layer 1: $3 \times 3$ conv, $S_1 = 1$
2. Layer 2: $2 \times 2$ max-pool, $S_2 = 2$
3. Layer 3: $3 \times 3$ conv, $S_3 = 1$

**Solution:**
- Start: $r_0 = 1, j_0 = 1$.
- Layer 1: $r_1 = 1 + (3 - 1)(1) = 3$, $j_1 = 1 \times 1 = 1$.
- Layer 2: $r_2 = 3 + (2 - 1)(1) = 4$, $j_2 = 1 \times 2 = 2$.
- Layer 3: $r_3 = 4 + (3 - 1)(2) = 4 + 4 = 8$, $j_3 = 2 \times 1 = 2$.

---

### Numerical 3: Dilated Convolution Output Shape & Receptive Field

An input of size $32 \times 32$ passes through `Conv2d(kernel_size=3, padding=2, dilation=2, stride=1)`. Compute $H_{\text{out}}$ and the effective kernel footprint.

**Solution:**
- Effective dilated kernel span: $D(K - 1) + 1 = 2(3 - 1) + 1 = \mathbf{5}$.
- Output height:

$$
H_{\text{out}} = \left\lfloor \frac{32 + 2(2) - 2(3 - 1) - 1}{1} \right\rfloor + 1 = 32 + 4 - 4 - 1 + 1 = \mathbf{32}
$$

### Numerical 4: ResNet-50 Bottleneck FLOPs Savings

Compare MACs (multiply-accumulates per pixel) of a standard $3 \times 3$ conv ($256 \to 256$) vs. a ResNet Bottleneck ($1\times 1: 256 \to 64$, $3\times 3: 64 \to 64$, $1\times 1: 64 \to 256$).

**Solution:**
- **Standard $3\times 3$:** $9 \times 256 \times 256 = \mathbf{589{,}824}$.
- **Bottleneck:** $(256 \times 64) + (9 \times 64 \times 64) + (64 \times 256) = 16{,}384 + 36{,}864 + 16{,}384 = \mathbf{69{,}632}$ (**$8.47\times$ fewer MACs**!).

---

## 6. Common Pitfalls & Summary Checklist

- **Pitfall 1 — Confusing Cross-Correlation with Mathematical Convolution:** Deep learning libraries (`nn.Conv2d`) actually compute **cross-correlation** (no kernel flipping); since kernels are learned, flipping makes zero difference.
- **Pitfall 2 — Dimension Mismatch in ResNet Skip Connections:** When stride $S=2$ downsamples spatial size or channels double ($C \to 2C$), $\mathbf{x}$ and $\mathcal{F}(\mathbf{x})$ have different shapes, requiring a $1 \times 1$ projection shortcut $W_s \mathbf{x}$ with stride $2$.

**Checklist:**
- [ ] Compute output spatial dimensions, FLOPs, parameter counts, and receptive fields.
- [ ] Derive why ResNet skip connections prevent vanishing gradients via the $I + \frac{\partial}{\partial \mathbf{x}_l}\sum \mathcal{F}$ identity.
- [ ] Run [week08_cnn_pytorch.py](week08_cnn_pytorch.py) to verify CNN shapes and residual blocks.
