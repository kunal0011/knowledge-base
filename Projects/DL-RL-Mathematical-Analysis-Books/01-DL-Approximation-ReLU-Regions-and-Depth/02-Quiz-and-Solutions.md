# Chapter 01 Quiz & Detailed Solutions

> **Topic:** ReLU Linear Regions, Zaslavsky's Formula & Depth Separation  
> **Instructions:** Solve all 4 questions before expanding the solutions.

---

### Question 1 (Numerical)
Using Zaslavsky's formula, what is the maximum number of linear regions created by a 1-hidden-layer ReLU network with input dimension $d = 3$ and hidden width $D = 5$?

<details>
<summary>Show Solution</summary>

**Correct Answer:** **`26`**

**Step-by-Step Explanation:**
$$R(3, 5) = \binom{5}{0} + \binom{5}{1} + \binom{5}{2} + \binom{5}{3} = 1 + 5 + 10 + 10 = 26$$

</details>

---

### Question 2
In **Telgarsky's Depth Separation Theorem**, why can a $2k$-layer ReLU network of width $2$ represent a function that requires $\Omega(2^k)$ width in any 1-hidden-layer network?
- (A) Because each 2-layer triangle-wave block **doubles** the number of oscillations when composed, yielding $2^k$ pieces in $O(k)$ layers.
- (B) Because shallow networks cannot represent piecewise linear functions.
- (C) Because ReLU is infinitely differentiable.
- (D) Because deep networks have $O(2^k)$ parameters per layer.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(A)**

**Step-by-Step Explanation:**
Composing a 2-piece triangle wave $k$ times produces $2^k$ oscillations (linear pieces), whereas a 1-hidden-layer ReLU net with $D$ units has at most $D + 1$ pieces in 1D, forcing $D = \Omega(2^k)$.

</details>

---

### Question 3
On any single linear region (activation pattern) of a ReLU neural network $f_\theta(\mathbf{x})$, what kind of function is $f_\theta(\mathbf{x})$?
- (A) A quadratic polynomial
- (B) A strictly **affine** function $\mathbf{a}_r^T \mathbf{x} + c_r$ (whose Hessian $\nabla_{\mathbf{x}}^2 f_\theta(\mathbf{x}) = \mathbf{0}$)
- (C) An exponential function
- (D) A constant function

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
Inside a fixed region, every ReLU's binary on/off mask $D^{(l)} \in \{0, 1\}^{d_l \times d_l}$ is constant, so $f_\theta(\mathbf{x})$ is a composition of fixed affine maps—hence affine!

</details>

---

### Question 4 (Numerical)
Using Montufar's lower bound $\lfloor D/d \rfloor^{(L-1)d} \sum_{j=0}^d \binom{D}{j}$, compute the guaranteed lower bound on linear regions for $d = 2$, $D = 6$, and $L = 3$ hidden layers.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **`1,782`**

**Step-by-Step Explanation:**
1. $\lfloor D/d \rfloor^{(L-1)d} = \lfloor 6/2 \rfloor^{(3-1)\cdot 2} = 3^4 = 81$.
2. $\sum_{j=0}^2 \binom{6}{j} = 1 + 6 + 15 = 22$.
3. Product: $81 \times 22 = 1,782$ regions!

</details>
