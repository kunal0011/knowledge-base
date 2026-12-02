# Chapter 01 (DL Math Analysis): ReLU Linear Regions, Folding Geometry, and Depth Separation

> **Books & References:**
> - Simon J. D. Prince, *Understanding Deep Learning* (MIT Press, 2023), Ch. 3–4 (Shallow & Deep Neural Networks)
> - Christopher M. Bishop & Hugh Bishop, *Deep Learning: Foundations and Concepts* (Springer, 2024), Ch. 6 (Deep Neural Networks)
> - Montufar et al. (2014), *On the Number of Linear Regions of Deep Neural Networks*
> - Telgarsky (2016), *Benefits of Depth in Neural Networks*
> **Companion Lab:** [ch01_relu_regions_pytorch.py](ch01_relu_regions_pytorch.py)

---

## 1. Intuition & Motivation (Prince's Space-Folding Picture)

Why can a 10-layer narrow neural network easily learn functions that would require **millions** of neurons in a 1-hidden-layer network, even though the Universal Approximation Theorem says 1 hidden layer is already universal?

Simon Prince (*Understanding Deep Learning*, Ch. 3–4) gives the clearest geometric answer in all of Deep Learning: **Piecewise Linear Region Counting & Space Folding**.
- Each ReLU neuron $h_j(\mathbf{x}) = \text{ReLU}(\mathbf{w}_j^T \mathbf{x} + b_j)$ acts like a **crease/fold** along the hyperplane $\mathbf{w}_j^T \mathbf{x} + b_j = 0$: on one half-space it is linear; on the other half-space it collapses to $0$.
- **Shallow (1-hidden-layer) ReLU network:** Places $D$ straight creases onto the input space $\mathbb{R}^d$ independently. Inside every convex polytope (**linear region**), the network is a single **affine map** $\mathbf{a}_r^T \mathbf{x} + c_r$.
- **Deep ($L$-layer) ReLU network:** Layer 1 folds $\mathbb{R}^d$; Layer 2 cuts across the *already folded* space, so a single hyperplane in Layer 2 slices through **multiple** unfolded pieces at once—multiplying the number of linear regions **exponentially** in depth $L$!

```mermaid
flowchart LR
    X["Input Space R^d"] -->|"Layer 1 (D hyperplanes)"| L1["O(D^d) Polytopes"]
    L1 -->|"Layer 2 folds onto same range"| L2["Each Layer-2 hyperplane cuts MANY Layer-1 regions!"]
    L2 -->|"Repeat L layers"| LL["Omega((D/d)^(d(L-1)) D^d) Linear Regions"]
```

---

## 2. Rigorous Mathematical Formulations & Complete Proofs

### 2.1 Piecewise-Affine Representation on Every Region
Consider an $L$-hidden-layer ReLU MLP mapping $\mathbf{x} \in \mathbb{R}^d \to y \in \mathbb{R}$:
$$\mathbf{h}^{(l)} = \text{ReLU}\big(W^{(l)} \mathbf{h}^{(l-1)} + \mathbf{b}^{(l)}\big), \qquad \mathbf{h}^{(0)} = \mathbf{x}, \qquad \hat{y} = \mathbf{v}^T \mathbf{h}^{(L)} + c$$
For any fixed input $\mathbf{x}$, each ReLU unit $(l, j)$ is either **active** ($> 0$, slope $1$) or **inactive** ($\le 0$, slope $0$). Collect the binary activation pattern of layer $l$ into a diagonal matrix $D^{(l)}(\mathbf{x}) \in \{0, 1\}^{d_l \times d_l}$. Inside any connected region where all $D^{(l)}(\mathbf{x}) = D^{(l)}$ remain constant:
$$\hat{y}(\mathbf{x}) = \mathbf{v}^T \Big(D^{(L)} W^{(L)} \cdots D^{(1)} W^{(1)}\Big)\mathbf{x} + \tilde{c} = \mathbf{a}_r^T \mathbf{x} + \tilde{c}_r$$
Thus **every ReLU network is a Continuous Piecewise-Affine (CPWA) function**, and its expressivity is bounded by the **number of distinct linear regions** it can create!

### 2.2 Zaslavsky's Hyperplane Arrangement Theorem (Exact Shallow Bound)
**Theorem (Zaslavsky, 1975):** $D$ hyperplanes in general position in $\mathbb{R}^d$ partition $\mathbb{R}^d$ into **at most**:
$$R_{\text{shallow}}(d, D) = \sum_{j=0}^{d} \binom{D}{j}$$
linear regions.

**Proof by Induction on $(d, D)$:**
Let $f(d, D)$ be the maximum regions formed by $D$ hyperplanes in $\mathbb{R}^d$.
- Base cases: $f(d, 0) = 1$ (whole space, $\binom{0}{0}=1$) and $f(1, D) = D + 1 = \binom{D}{0} + \binom{D}{1}$ ($D$ points cut a line into $D+1$ segments).
- Inductive step: Add the $D$-th hyperplane $H_D$ to $D-1$ existing hyperplanes. $H_D$ is a $(d-1)$-dimensional space, and the existing $D-1$ hyperplanes intersect $H_D$ in $D-1$ hyperplanes of dimension $d-2$, cutting $H_D$ into $f(d-1, D-1)$ facets! Each facet splits one existing $d$-dimensional region into two, adding $f(d-1, D-1)$ new regions:
  $$f(d, D) = f(d, D-1) + f(d-1, D-1)$$
- By Pascal's identity $\binom{D}{j} = \binom{D-1}{j} + \binom{D-1}{j-1}$, summing $\sum_{j=0}^d \binom{D}{j}$ satisfies this exact recurrence! $\qquad \blacksquare$

**Key Takeaway:** For fixed input dimension $d$, a shallow network's region count grows **polynomially** as $O(D^d)$ (e.g., for $d=1$, $D+1$ pieces).

### 2.3 Montufar's Exponential Depth Lower Bound (2014)
Suppose each hidden layer has width $D \ge d$. Partition layer $l$'s $D$ neurons into $d$ groups of size $p = \lfloor D/d \rfloor$. Construct each group of $p$ neurons to compute a **1D sawtooth fold** mapping $[0, 1] \to [0, 1]$ back and forth $p$ times!
- Layer 1 folds $\mathbb{R}^d$ $p$-to-$1$ along each of the $d$ coordinate axes, creating $p^d$ pre-images for every point in $[0, 1]^d$.
- Composing $L - 1$ such folding layers produces $p^{(L-1)d}$ copies of $[0, 1]^d$, and the final layer $L$ partitions $[0, 1]^d$ into $\sum_{j=0}^d \binom{D}{j}$ regions, giving:
$$R_{\text{deep}}(d, D, L) \ge \left\lfloor \frac{D}{d} \right\rfloor^{(L-1)d} \sum_{j=0}^{d}\binom{D}{j}$$
Notice $R_{\text{deep}}$ grows **exponentially in depth $L$**, while total parameters scale only **linearly** in $L$ ($O(L D^2)$)!

### 2.4 Telgarsky's Depth Separation Theorem (2016)
Define the 1D triangle-wave (mirror) map $\Delta : [0, 1] \to [0, 1]$ using 2 ReLU units:
$$\Delta(x) = \text{ReLU}(2x) - \text{ReLU}(4x - 2) = \begin{cases} 2x & x \in [0, 1/2] \\ 2(1 - x) & x \in [1/2, 1] \end{cases}$$
Composing $\Delta^{(k)}(x) = \underbrace{\Delta \circ \Delta \circ \dots \circ \Delta}_{k \text{ times}}(x)$ takes $2k$ layers of width $2$ ($O(k)$ parameters) and creates a sawtooth wave with **$2^{k-1}$ peaks** ($2^k$ linear pieces) oscillating between $0$ and $1$.
- **Approximation Lower Bound:** Any function $g$ with $m$ linear pieces (e.g., a 1-hidden-layer ReLU net of width $m-1$) has at most $m$ monotone segments, so it must make constant $L_1$ error $\ge \frac{1}{8}$ whenever $m \ll 2^k$. Hence approximating $\Delta^{(k)}$ within error $< 1/16$ requires **shallow width $\Omega(2^k)$** vs. **deep width $2$, depth $2k$**!

---

## 3. Worked Numericals

### Numerical 1: Shallow vs. Deep Region Efficiency (Fixed Neuron Budget)
You have a budget of **16 hidden ReLU neurons** for a 2D input ($d = 2$):
1. **Shallow ($L=1, D=16$):** $R_{\text{shallow}} = \binom{16}{0} + \binom{16}{1} + \binom{16}{2} = 1 + 16 + 120 = \mathbf{137}$ regions.
2. **Deep ($L=4$ layers of width $D=4$):** By Montufar's bound ($\lfloor 4/2 \rfloor = 2$),
   $$R_{\text{deep}} \ge 2^{(4-1)\cdot 2} \left(\binom{4}{0} + \binom{4}{1} + \binom{4}{2}\right) = 2^6 \times (1 + 4 + 6) = 64 \times 11 = \mathbf{704\text{ regions}}$$
With the **exact same 16 neurons**, depth gives over **$5\times$** more linear regions!

### Numerical 2: Telgarsky Sawtooth Composition
How many linear pieces and peaks does $\Delta^{(5)}(x)$ have on $[0, 1]$, and how many parameters does the deep ReLU network need vs. a 1-hidden-layer network with the same piece count?

**Solution:**
- Deep net: $k = 5 \implies 2k = 10$ layers of width $2$ ($\sim 40$ parameters), producing $2^5 = \mathbf{32}$ linear pieces (**16 peaks**).
- Shallow 1-hidden-layer 1D net: needs $D \ge 31$ hidden neurons ($3 \times 31 + 1 = 94$ parameters). At $k = 20$, deep needs $\sim 160$ parameters while shallow needs **$> 1{,}000{,}000$**!

---

## 4. Common Pitfalls & Summary Checklist

- **Pitfall 1 — Exponential Regions Does Not Mean All Regions Are Used:** At random initialization, actual region density along a 1D slice grows roughly *linearly* in total neurons (Hanin & Rolnick, 2019), not exponentially—exponential folding is a *worst-case expressivity* bound showing what depth *can* represent.
- **Pitfall 2 — Hessian of a ReLU Net Is Zero Inside Every Region:** Because $f_\theta(\mathbf{x})$ is affine inside each polytope, $\nabla_{\mathbf{x}}^2 f_\theta(\mathbf{x}) = \mathbf{0}$ almost everywhere!

**Checklist:**
- [ ] Prove Zaslavsky's formula $\sum_{j=0}^d \binom{D}{j}$ by induction on $(d, D)$.
- [ ] Explain Montufar's space-folding construction and Telgarsky's $\Delta^{(k)}$ separation.
- [ ] Run [ch01_relu_regions_pytorch.py](ch01_relu_regions_pytorch.py) to verify sawtooth composition in PyTorch.
