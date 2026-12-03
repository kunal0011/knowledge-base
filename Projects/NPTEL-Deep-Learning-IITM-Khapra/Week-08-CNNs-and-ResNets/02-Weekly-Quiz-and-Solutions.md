# Week 08: Weekly Quiz & Detailed Solutions

> **Topic:** CNNs, Receptive Fields, Depthwise Separable Convolutions, ResNets  
> **Instructions:** Solve all 6 questions before expanding the solutions.

---

### Question 1
An input image of size $32 \times 32 \times 3$ is passed through a `Conv2d` layer with $64$ filters of size $3 \times 3$, padding $P = 1$, stride $S = 2$, and `bias=False`. What is the output tensor shape (excluding batch)?
- (A) $16 \times 16 \times 64$
- (B) $15 \times 15 \times 64$
- (C) $32 \times 32 \times 64$
- (D) $17 \times 17 \times 64$

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(A)**

**Step-by-Step Explanation:**

$$
H_{\text{out}} = \left\lfloor \frac{32 + 2(1) - 3}{2} \right\rfloor + 1 = \left\lfloor \frac{31}{2} \right\rfloor + 1 = 15 + 1 = 16
$$

With $64$ output channels, the output shape is $16 \times 16 \times 64$.

</details>

---

### Question 2 (Numerical)
How many trainable parameters are in a **Depthwise Separable Convolution** layer mapping $C_{\text{in}} = 64$ channels to $C_{\text{out}} = 128$ channels with a $3 \times 3$ spatial kernel (`bias=False`)? Compare this to a standard $3 \times 3$ convolution (`bias=False`).

<details>
<summary>Show Solution</summary>

**Correct Answer:** **`8,768` parameters** (vs. `73,728` for standard Conv2d — an $8.41\times$ reduction!)

**Step-by-Step Explanation:**
1. **Depthwise stage** ($64$ separate $3 \times 3$ spatial filters):

$$
64 \times 3 \times 3 = 576
$$

2. **Pointwise stage** ($128$ filters of $1 \times 1 \times 64$):

$$
128 \times 64 \times 1 \times 1 = 8,192
$$

3. **Total Depthwise Separable:** $576 + 8,192 = 8,768$.
4. **Standard Conv2d:** $128 \times 64 \times 3 \times 3 = 73,728$.

</details>

---

### Question 3 (Numerical)
Starting from $r_0 = 1, j_0 = 1$, compute the receptive field $r_2$ after two consecutive $3 \times 3$ convolutional layers, both with stride $S = 1$.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **`5`** ($5 \times 5$)

**Step-by-Step Explanation:**
- After Layer 1: $r_1 = 1 + (3 - 1)(1) = 3$, $j_1 = 1$.
- After Layer 2: $r_2 = 3 + (3 - 1)(1) = 5$, $j_2 = 1$.
Two $3 \times 3$ layers achieve the same $5 \times 5$ receptive field as one $5 \times 5$ layer, with fewer parameters ($18C^2$ vs. $25C^2$) and two nonlinearities!

</details>

---

### Question 4
Why did a 56-layer plain CNN perform *worse* on **training error** than a 20-layer plain CNN in He et al. (2016)?
- (A) Severe overfitting to the training set
- (B) The Degradation Problem: deep plain networks are harder to optimize (hard to learn identity mappings and propagate gradients), which skip connections $\mathcal{F}(\mathbf{x}) + \mathbf{x}$ solve
- (C) Too many parameters caused GPU memory overflow
- (D) Weight sharing failed in deeper layers

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
Overfitting causes low training error and high test error. In He et al. (2016), the 56-layer plain net had **higher training error** than the 20-layer net—meaning optimization itself stalled! Residual connections $\mathbf{x}_{l+1} = \mathbf{x}_l + \mathcal{F}(\mathbf{x}_l)$ give $\frac{\partial \mathbf{x}_L}{\partial \mathbf{x}_l} = I + \frac{\partial}{\partial \mathbf{x}_l}\sum \mathcal{F}$, guaranteeing an unimpeded identity gradient path.

</details>

---

### Question 5
What is the primary purpose of **$1 \times 1$ convolutions** inside a ResNet-50 **Bottleneck** block ($1 \times 1 \to 3 \times 3 \to 1 \times 1$)?
- (A) To increase the spatial receptive field
- (B) To project channels down (e.g., $256 \to 64$) before the expensive $3 \times 3$ convolution and project back up ($64 \to 256$), dramatically reducing FLOPs
- (C) To replace Batch Normalization
- (D) To perform max pooling

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
A $3 \times 3$ conv on $256 \to 256$ channels costs $9 \times 256^2 = 589,824$ FLOPs/pixel. Using $1\times 1$ ($256 \to 64$), $3\times 3$ ($64 \to 64$), $1\times 1$ ($64 \to 256$) costs $256(64) + 9(64^2) + 64(256) = 16,384 + 36,864 + 16,384 = 69,632$ FLOPs/pixel—an **$8.5\times$ speedup**!

</details>

---

### Question 6
If an input image is shifted right by 2 pixels and passed through a `Conv2d` layer (without boundary effects), what happens to its output feature map?
- (A) It remains completely unchanged (shift-invariant).
- (B) It shifts right by 2 pixels (for stride $1$), demonstrating **translation equivariance**.
- (C) Its values are doubled.
- (D) All features are rotated by $90^\circ$.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
Convolution is **translation equivariant**: $f(T_{\Delta} x) = T_{\Delta} f(x)$. Translation *invariance* (output unchanged) is achieved later by pooling / Global Average Pooling over spatial dimensions.

</details>
