# Chapter 01 Quiz & Detailed Solutions

> **Topic:** ReLU Linear Regions, Zaslavsky's Formula, Space Folding & Telgarsky Depth Separation  
> **Instructions:** Solve all 6 questions before expanding the solutions.

---

### Question 1 (Numerical)
Using Zaslavsky's formula, what is the maximum number of linear regions created by a 1-hidden-layer ReLU network with input dimension $d = 3$ and hidden width $D = 5$?

<details>
<summary>Show Solution</summary>

**Correct Answer:** **`26`**

**Step-by-Step Explanation:**
$$R_{\text{shallow}}(3, 5) = \sum_{j=0}^3 \binom{5}{j} = \binom{5}{0} + \binom{5}{1} + \binom{5}{2} + \binom{5}{3} = 1 + 5 + 10 + 10 = 26$$

</details>

---

### Question 2
In **Telgarsky's Depth Separation Theorem**, why can a $2k$-layer ReLU network of width $2$ represent a function that requires $\Omega(2^k)$ width in any 1-hidden-layer network?
- (A) Because each 2-layer triangle-wave block $\Delta(x)$ **doubles** the number of oscillations when composed, yielding $2^k$ linear pieces in $O(k)$ layers.
- (B) Because shallow networks cannot represent piecewise linear functions.
- (C) Because ReLU is infinitely differentiable.
- (D) Because deep networks have $O(2^k)$ parameters per layer.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(A)**

**Step-by-Step Explanation:**
Composing $\Delta(x) = \text{ReLU}(2x) - \text{ReLU}(4x - 2)$ $k$ times yields $2^k$ linear pieces (oscillations) using $O(k)$ layers of width $2$, whereas a 1-hidden-layer 1D ReLU net of width $D$ has at most $D + 1$ linear pieces, forcing $D = \Omega(2^k)$.

</details>

---

### Question 3
On any single linear region (fixed ReLU activation pattern) of a deep ReLU network $f_\theta(\mathbf{x})$, what is the input-space Hessian $\nabla_{\mathbf{x}}^2 f_\theta(\mathbf{x})$?
- (A) Strictly positive definite
- (B) **Identically zero ($\mathbf{0}$)**, because $f_\theta(\mathbf{x})$ is purely affine inside each region
- (C) Diagonal with entries $+1$
- (D) Equal to $W^{(1)T} W^{(1)}$

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
Inside a fixed linear region, every ReLU mask $D^{(l)} \in \{0, 1\}^{d_l \times d_l}$ is constant, so $f_\theta(\mathbf{x}) = \mathbf{a}_r^T \mathbf{x} + c_r$ is affine in $\mathbf{x}$, and its second derivative w.r.t. $\mathbf{x}$ is $\mathbf{0}$ everywhere in the interior.

</details>

---

### Question 4 (Numerical)
Using Montufar's lower bound $\lfloor D/d \rfloor^{(L-1)d} \sum_{j=0}^d \binom{D}{j}$, compute the guaranteed lower bound on linear regions for $d = 2$, $D = 6$, and $L = 3$ hidden layers.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **`1,782`**

**Step-by-Step Explanation:**
1. Folding factor: $\lfloor 6/2 \rfloor^{(3-1)\cdot 2} = 3^4 = 81$.
2. Final-layer regions: $\sum_{j=0}^2 \binom{6}{j} = 1 + 6 + 15 = 22$.
3. Product: $81 \times 22 = 1,782$ linear regions.

</details>

---

### Question 5
In Zaslavsky's inductive proof $f(d, D) = f(d, D-1) + f(d-1, D-1)$, what does the term $f(d-1, D-1)$ represent geometrically?
- (A) The number of regions on the $(d-1)$-dimensional new hyperplane $H_D$ carved out by the previous $D-1$ hyperplanes, each of which splits one existing $d$-dimensional region in two.
- (B) The number of parallel hyperplanes.
- (C) The number of ReLU weights equal to zero.
- (D) The bias parameters in layer $1$.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(A)**

**Step-by-Step Explanation:**
Adding the $D$-th hyperplane $H_D$ intersects the first $D-1$ hyperplanes in $D-1$ $(d-2)$-planes inside $H_D$, dividing $H_D$ into $f(d-1, D-1)$ facets. Each facet bisects one existing region, increasing the total region count by $f(d-1, D-1)$.

</details>

---

### Question 6
If $d = 100$ (high-dimensional input) and a shallow ReLU net has $D = 10$ hidden neurons ($D < d$), what is the maximum number of linear regions $\sum_{j=0}^{100} \binom{10}{j}$?
- (A) $100$
- (B) **$2^{10} = 1{,}024$** (since $\binom{10}{j} = 0$ for $j > 10$!)
- (C) $10^{100}$
- (D) $11$

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
When $D \le d$, $\sum_{j=0}^d \binom{D}{j} = \sum_{j=0}^D \binom{D}{j} = 2^D = 2^{10} = 1{,}024$ (each of the $10$ hyperplanes can be on either side independently!).

</details>
