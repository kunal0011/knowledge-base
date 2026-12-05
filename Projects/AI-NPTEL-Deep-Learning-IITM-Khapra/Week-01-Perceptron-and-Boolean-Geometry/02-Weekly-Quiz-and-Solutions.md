# Week 01: Weekly Quiz & Detailed Solutions

> **Topic:** McCulloch-Pitts Neuron, Perceptron, Linear Separability & Novikoff Bound  
> **Instructions:** Solve all 6 questions before expanding the solutions.

---

### Question 1
Out of the $2^{2^2} = 16$ Boolean functions of 2 binary variables $x_1, x_2 \in \{0, 1\}$, how many are **linearly separable** (representable by a single Perceptron)?
- (A) 8
- (B) 12
- (C) 14
- (D) 16

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(C)**

**Step-by-Step Explanation:**
There are $2^{2^2} = 16$ total 2-variable Boolean functions. On the unit square $\{0, 1\}^2$, **only two** functions assign one label to $(0,0), (1,1)$ and the opposite label to $(0,1), (1,0)$:
1. **XOR** ($0, 1, 1, 0$)
2. **XNOR** ($1, 0, 0, 1$)

All other $16 - 2 = 14$ Boolean functions (including constants, single-variable functions, AND, OR, NAND, NOR, implication, etc.) can be separated by a single straight line.

</details>

---

### Question 2
In a McCulloch-Pitts neuron with $n$ excitatory inputs $x_1, \dots, x_n \in \{0, 1\}$ and $1$ inhibitory input $z \in \{0, 1\}$, the neuron fires ($y=1$) iff $z = 0$ and $\sum_{i=1}^n x_i \ge \theta$. Which Boolean function can an MP neuron with $n=2$ and **no inhibitory inputs** compute?
- (A) XOR
- (B) NAND
- (C) AND
- (D) XNOR

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(C)**

**Step-by-Step Explanation:**
Without inhibitory inputs, an MP neuron fires iff $x_1 + x_2 \ge \theta$, which is monotonically non-decreasing in $x_1, x_2$. Neither NAND (non-monotone: $(0,0)\to 1, (1,1)\to 0$), XOR, nor XNOR is monotone. Only **AND** ($\theta = 2$) and **OR** ($\theta = 1$) can be computed without inhibitory inputs.

</details>

---

### Question 3 (Numerical)
A Perceptron with $\mathbf{w} = [1.0, -2.0]^T$ and bias $b = 0.5$ predicts $\hat{y} = 1$ if $\mathbf{w}^T\mathbf{x} + b \ge 0$ else $0$. Using learning rate $\eta = 0.5$, it receives a training example $\mathbf{x} = [2.0, 1.5]^T$ with true label $y = 1$. What is the updated weight vector $\mathbf{w}_{\text{new}}$?

<details>
<summary>Show Solution</summary>

**Correct Answer:** **`[2.0, -1.25]`** (and $b_{\text{new}} = 1.0$)

**Step-by-Step Explanation:**
1. Compute pre-activation:

$$
z = \mathbf{w}^T\mathbf{x} + b = (1.0)(2.0) + (-2.0)(1.5) + 0.5 = 2.0 - 3.0 + 0.5 = -0.5 < 0
$$

2. Since $z < 0$, the prediction is $\hat{y} = 0$, whereas $y = 1$ (error $y - \hat{y} = 1 - 0 = 1$).
3. Apply Perceptron update:

$$
\mathbf{w}_{\text{new}} = \mathbf{w} + \eta(y - \hat{y})\mathbf{x} = \begin{bmatrix} 1.0 \\ -2.0 \end{bmatrix} + 0.5(1)\begin{bmatrix} 2.0 \\ 1.5 \end{bmatrix} = \begin{bmatrix} 2.0 \\ -1.25 \end{bmatrix}
$$

$$
b_{\text{new}} = 0.5 + 0.5(1) = 1.0
$$

</details>

---

### Question 4 (Numerical)
In the Perceptron Convergence Theorem, a linearly separable dataset has augmented input vectors bounded by $\|\mathbf{x}\|_2 \le 6$ and a unit-norm separating hyperplane with margin $\gamma = 0.3$. What is the Novikoff upper bound on the number of mistakes?

<details>
<summary>Show Solution</summary>

**Correct Answer:** **`400`**

**Step-by-Step Explanation:**
By Novikoff's theorem, starting from $\mathbf{w}_0 = \mathbf{0}$, the maximum number of mistakes $k$ satisfies:

$$
k \le \left(\frac{R}{\gamma}\right)^2 = \left(\frac{6}{0.3}\right)^2 = 20^2 = 400
$$

</details>

---

### Question 5
What is the **minimum** number of hidden-layer Perceptrons (using threshold activation) plus output Perceptron required to compute 2-input **XOR**?
- (A) 1 hidden + 1 output
- (B) 2 hidden + 1 output
- (C) 3 hidden + 1 output
- (D) 4 hidden + 1 output

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
$\text{XOR}(x_1, x_2) = (x_1 \lor x_2) \land \neg(x_1 \land x_2) = \text{AND}(\text{OR}(x_1, x_2), \text{NAND}(x_1, x_2))$.
In the hidden layer, 1 neuron computes $h_1 = \text{OR}(x_1, x_2)$ and 1 neuron computes $h_2 = \text{NAND}(x_1, x_2)$ (or $x_1 \land \neg x_2$ and $\neg x_1 \land x_2$ combined with OR). Then 1 output neuron computes $\text{AND}(h_1, h_2)$ (or $\text{OR}(h_1, h_2)$). Total: **2 hidden neurons + 1 output neuron**.

</details>

---

### Question 6
If we scale all input vectors $\mathbf{x}^{(i)}$ in a linearly separable dataset by a constant factor $c > 0$ (without changing the bias trick $x_0 = 1$, i.e., scaling the entire augmented vector $\tilde{\mathbf{x}}^{(i)} \mapsto c\tilde{\mathbf{x}}^{(i)}$), how does the Novikoff mistake bound $(R/\gamma)^2$ change?
- (A) Increases by $c^2$
- (B) Decreases by $c^2$
- (C) Remains unchanged
- (D) Doubles

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(C)**

**Step-by-Step Explanation:**
Scaling every augmented vector by $c > 0$ multiplies the maximum norm $R$ by $c$ ($R' = cR$) and simultaneously multiplies the margin $\gamma = \min_i y^{(i)}({\mathbf{w}^*}^T \tilde{\mathbf{x}}^{(i)})$ by $c$ ($\gamma' = c\gamma$). Therefore:

$$
\left(\frac{R'}{\gamma'}\right)^2 = \left(\frac{cR}{c\gamma}\right)^2 = \left(\frac{R}{\gamma}\right)^2
$$

The mistake bound is scale-invariant!

</details>
