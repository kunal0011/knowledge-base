# Chapter 01 (DL Math Analysis): ReLU Linear Regions, Folding Geometry, and Depth Separation

> **Books:** Simon J. D. Prince (*Understanding Deep Learning*, Ch. 3–4) & Bishop & Bishop (*Deep Learning*, Ch. 6)  
> **Companion Lab:** [ch01_relu_regions_pytorch.py](ch01_relu_regions_pytorch.py)

---

## 1. Key Intuition (Prince's Folding & Linear Regions Picture)

How does a ReLU neural network $f_\theta(\mathbf{x})$ actually warp space?
Each ReLU neuron $\text{ReLU}(\mathbf{w}_j^T \mathbf{x} + b_j)$ splits $\mathbb{R}^d$ along a hyperplane $\mathbf{w}_j^T \mathbf{x} + b_j = 0$: on one side it is linear; on the other side it **folds space flat to zero**!
- **1-Hidden-Layer Network (Width $D$):** Slices $\mathbb{R}^d$ with $D$ hyperplanes into convex polytopes (**linear regions**). On every single region, the network is just a simple **affine function** $\mathbf{a}_r^T \mathbf{x} + c_r$!
- **Deep Network (Depth $L$, Width $D$):** Each subsequent layer **folds the folded space again**, multiplying the number of linear regions **exponentially** in depth $L$, whereas width $D$ only grows polynomially in $D^d$!

---

## 2. Rigorous Mathematical Formulations & Derivations

### 2.1 Exact Count of Linear Regions (Zaslavsky's Theorem & Montufar et al., 2014)
1. **Shallow ReLU Network ($L=1$ hidden layer, width $D$, input dim $d$):**
   $D$ hyperplanes in general position partition $\mathbb{R}^d$ into at most:
   $$R_{\text{shallow}}(d, D) = \sum_{j=0}^{d} \binom{D}{j} = O\big(D^d\big) \text{ regions}$$
   - For $d = 1$: $D + 1$ linear segments.
   - For $d = 2$: $\binom{D}{0} + \binom{D}{1} + \binom{D}{2} = 1 + D + \frac{D(D-1)}{2} = \frac{D^2 + D + 2}{2}$ regions.

2. **Deep ReLU Network ($L$ hidden layers of width $D \ge d$, Montufar et al., 2014):**
   By constructing "space-folding" sawtooth layers, the maximum number of linear regions scales **exponentially in depth $L$**:
   $$R_{\text{deep}}(d, D, L) \ge \left\lfloor \frac{D}{d} \right\rfloor^{(L-1)d} \sum_{j=0}^{d}\binom{D}{j} = \Omega\left(\left(\frac{D}{d}\right)^{d(L-1)} D^d\right)$$

### 2.2 Telgarsky's Depth Separation Theorem (2016)
Consider the 1D triangle-wave (sawtooth) function $f_{\text{saw}}(x) = \text{ReLU}(2x) - \text{ReLU}(4x - 2)$ on $[0, 1]$, which has 2 linear pieces (1 peak). Composing $f_{\text{saw}}$ with itself $k$ times ($L = 2k$ layers, width $D = 2$, total $O(k)$ parameters) creates a function with **$2^k$ oscillations**!
- **Lower Bound:** Any shallow 1-hidden-layer ReLU network approximating this $2k$-layer function within constant $L_1$ error must have width **$D_{\text{shallow}} = \Omega(2^k)$**!

---

## 3. Worked Numericals

### Numerical 1: Counting Shallow vs. Deep Linear Regions
Compare the maximum linear regions of:
1. A **shallow** 2D-input ($d=2$) ReLU net with $D = 12$ hidden neurons in 1 layer.
2. A **deep** 2D-input ($d=2$) ReLU net with $L = 3$ hidden layers of width $D = 4$ each (same total $12$ hidden neurons!).

**Solution:**
- **Shallow ($D=12, d=2$):** $\binom{12}{0} + \binom{12}{1} + \binom{12}{2} = 1 + 12 + 66 = \mathbf{79}$ regions.
- **Deep ($L=3, D=4, d=2$):** Lower bound from Montufar's folding construction: $\lfloor 4/2 \rfloor^{(3-1)\cdot 2} \big(1 + 4 + \binom{4}{2}\big) = 2^4 \times 11 = 16 \times 11 = \mathbf{176}$ regions (more than $2.2\times$ as many regions with the *exact same* 12 neurons!).

---

## 4. Checklist
- [ ] Apply Zaslavsky's formula $\sum_{j=0}^d \binom{D}{j}$ to count shallow ReLU linear regions.
- [ ] Explain Telgarsky's $O(k)$ vs. $\Omega(2^k)$ depth separation via sawtooth composition.
- [ ] Run [ch01_relu_regions_pytorch.py](ch01_relu_regions_pytorch.py) to count actual linear regions of 1D/2D ReLU networks.
