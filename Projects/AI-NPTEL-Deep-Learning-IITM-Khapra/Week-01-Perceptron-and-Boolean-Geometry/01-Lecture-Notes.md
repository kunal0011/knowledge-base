# Week 01: McCulloch-Pitts Neuron, Perceptron, and Boolean Function Geometry

> **Course:** Deep Learning (IIT Madras — Prof. Mitesh Khapra NPTEL Style)  
> **Companion Lab:** [week01_perceptron_pytorch.py](week01_perceptron_pytorch.py)

---

## 1. Intuition & Motivation (101 Story)

Deep Learning begins with a deceptively simple question: **Can a single mathematical unit mimic a biological neuron to make binary decisions?**
Imagine deciding whether to watch a movie tonight based on three binary inputs: $x_1$ (*Is it a weekend?*), $x_2$ (*Are friends free?*), and $x_3$ (*Is the rating above 8/10?*).
- In **1943**, neurophysiologist **Warren McCulloch** and logician **Walter Pitts** proposed an idealized threshold neuron: sum the excitatory inputs, inhibit if any veto input fires, and fire $1$ if the sum crosses a threshold $\theta$.
- In **1958**, **Frank Rosenblatt** realized that different inputs matter differently (*weights* $w_i \in \mathbb{R}$) and invented the **Perceptron**, along with an automatic learning algorithm that adjusts weights from mistakes!

Yet in **1969**, **Marvin Minsky & Seymour Papert** published *Perceptrons*, proving that a single perceptron **cannot** compute the simple XOR function—triggering the first AI Winter, while simultaneously planting the seed for **Multi-Layer Perceptrons (MLPs)**.

---

## 2. Key Idea & Geometric Interpretation

### 2.1 The Decision Boundary is a Hyperplane
A Perceptron computes:

$$
\hat{y} = \begin{cases} 1 & \text{if } \mathbf{w}^T \mathbf{x} + b \ge 0 \\ 0 & \text{otherwise} \end{cases}
$$

Equivalently, folding the bias $b$ into the weight vector as $w_0 = b$ and appending $x_0 = 1$, we write $\mathbf{w}^T \mathbf{x} \ge 0$.

Geometrically, the equation $\mathbf{w}^T \mathbf{x} + b = 0$ defines a **hyperplane** in $\mathbb{R}^d$:
- In 2D, it is a line $w_1 x_1 + w_2 x_2 + b = 0$.
- The weight vector $\mathbf{w}$ is **orthogonal (normal)** to the hyperplane and points into the **positive half-space** ($\mathbf{w}^T \mathbf{x} + b > 0$).
- The signed Euclidean distance from any point $\mathbf{x}$ to the hyperplane is $\frac{\mathbf{w}^T \mathbf{x} + b}{\|\mathbf{w}\|_2}$.

### 2.2 Boolean Functions & Linear Separability
An $n$-input Boolean function $f : \{0, 1\}^n \to \{0, 1\}$ assigns labels to the $2^n$ vertices of the $n$-dimensional unit hypercube.
- **Linearly Separable:** There exists a hyperplane separating all $1$-vertices from all $0$-vertices (e.g., AND, OR, NAND, NOR).
- **Not Linearly Separable (XOR):** On the unit square $\{0, 1\}^2$, the positive points $(0, 1)$ and $(1, 0)$ lie on opposite diagonals, while $(0, 0)$ and $(1, 1)$ lie on the other diagonal. **No single straight line** can separate opposite diagonals of a square!

---

## 3. Mathematical Formulation & Complete Derivations

### 3.1 McCulloch-Pitts (MP) Neuron Limitations
An MP neuron takes binary inputs $x_i \in \{0, 1\}$ with unit weights ($+1$ excitatory, $-\infty$ inhibitory veto) and fires iff $\sum_{i} x_i \ge \theta$ (and no inhibitory input is active).
- **AND($x_1, x_2$):** $\theta = 2$ ($x_1 + x_2 \ge 2$).
- **OR($x_1, x_2$):** $\theta = 1$ ($x_1 + x_2 \ge 1$).
- **Limitation:** Inputs are unweighted and restricted to $\{0, 1\}$, and thresholds must be hand-crafted.

### 3.2 Perceptron Learning Algorithm (Rosenblatt, 1958)
Let training data be $\{(\mathbf{x}^{(i)}, y^{(i)})\}_{i=1}^N$ with labels $y^{(i)} \in \{+1, -1\}$ (or $\{0, 1\}$). Using $\{+1, -1\}$ labels, a point is correctly classified iff $y^{(i)}(\mathbf{w}^T \mathbf{x}^{(i)}) > 0$.
Whenever a sample $(\mathbf{x}, y)$ is **misclassified** ($y(\mathbf{w}^T \mathbf{x}) \le 0$):

$$
\mathbf{w}_{t+1} = \mathbf{w}_t + \eta \, y \, \mathbf{x}
$$

(With $\{0, 1\}$ labels: $\mathbf{w}_{t+1} = \mathbf{w}_t + \eta (y - \hat{y}) \mathbf{x}$.)

**Geometric Intuition of the Update:**
Suppose $y = +1$ was misclassified because $\mathbf{w}_t^T \mathbf{x} < 0$ (the angle between $\mathbf{w}_t$ and $\mathbf{x}$ is $> 90^\circ$). Adding $\mathbf{x}$ to $\mathbf{w}_t$ gives:

$$
\mathbf{w}_{t+1}^T \mathbf{x} = (\mathbf{w}_t + \eta \mathbf{x})^T \mathbf{x} = \mathbf{w}_t^T \mathbf{x} + \eta \|\mathbf{x}\|_2^2 > \mathbf{w}_t^T \mathbf{x}
$$

The update rotates $\mathbf{w}$ **toward** $\mathbf{x}$ (if $y=+1$) or **away from** $\mathbf{x}$ (if $y=-1$).

### 3.3 Proof of the Perceptron Convergence Theorem (Novikoff, 1962)
**Theorem:** Suppose the dataset is linearly separable with margin $\gamma > 0$, i.e., there exists a unit vector $\mathbf{w}^*$ ($\|\mathbf{w}^*\|_2 = 1$) such that for all $i$,

$$
y^{(i)} ({\mathbf{w}^*}^T \mathbf{x}^{(i)}) \ge \gamma
$$

and all inputs are bounded by $\|\mathbf{x}^{(i)}\|_2 \le R$. Starting from $\mathbf{w}_0 = \mathbf{0}$ with $\eta = 1$, the Perceptron Learning Algorithm makes **at most** $k \le \left(\frac{R}{\gamma}\right)^2$ mistakes!

**Complete Proof:**
1. **Lower bound on $\mathbf{w}_k^T \mathbf{w}^*$:** At the $k$-th mistake on $(\mathbf{x}, y)$, we update $\mathbf{w}_k = \mathbf{w}_{k-1} + y\mathbf{x}$. Taking the dot product with $\mathbf{w}^*$:

$$
\mathbf{w}_k^T \mathbf{w}^* = \mathbf{w}_{k-1}^T \mathbf{w}^* + y ({\mathbf{w}^*}^T \mathbf{x}) \ge \mathbf{w}_{k-1}^T \mathbf{w}^* + \gamma
$$

   By induction from $\mathbf{w}_0 = \mathbf{0}$:

$$
\mathbf{w}_k^T \mathbf{w}^* \ge k \gamma
$$

2. **Upper bound on $\|\mathbf{w}_k\|_2^2$:**

$$
\|\mathbf{w}_k\|_2^2 = \|\mathbf{w}_{k-1} + y\mathbf{x}\|_2^2 = \|\mathbf{w}_{k-1}\|_2^2 + \underbrace{2 y (\mathbf{w}_{k-1}^T \mathbf{x})}_{\le 0 \text{ (since mistake!)}} + \underbrace{y^2 \|\mathbf{x}\|_2^2}_{\le R^2} \le \|\mathbf{w}_{k-1}\|_2^2 + R^2
$$

   By induction from $\mathbf{w}_0 = \mathbf{0}$:

$$
\|\mathbf{w}_k\|_2^2 \le k R^2 \implies \|\mathbf{w}_k\|_2 \le \sqrt{k}\, R
$$

3. **Combine via Cauchy-Schwarz Inequality:** Since $\|\mathbf{w}^*\|_2 = 1$:

$$
k \gamma \le \mathbf{w}_k^T \mathbf{w}^* \le \|\mathbf{w}_k\|_2 \|\mathbf{w}^*\|_2 = \|\mathbf{w}_k\|_2 \le \sqrt{k}\, R
$$

   Dividing by $\sqrt{k}\gamma$ and squaring both sides yields:

$$
\sqrt{k} \le \frac{R}{\gamma} \implies k \le \left(\frac{R}{\gamma}\right)^2 \qquad \blacksquare
$$

### 3.4 Algebraic Proof that XOR is Not Linearly Separable
Suppose there exist $w_1, w_2, b$ such that $w_1 x_1 + w_2 x_2 + b \ge 0$ for $(0,1), (1,0)$ and $< 0$ for $(0,0), (1,1)$:
1. $(0, 0) \to 0 \implies b < 0$
2. $(0, 1) \to 1 \implies w_2 + b \ge 0$
3. $(1, 0) \to 1 \implies w_1 + b \ge 0$
4. $(1, 1) \to 0 \implies w_1 + w_2 + b < 0$
Adding inequalities (2) and (3) gives $w_1 + w_2 + 2b \ge 0$. Subtracting inequality (4) ($w_1 + w_2 + b < 0$) from this gives $b > 0$, contradicting (1) $b < 0$!

---

## 4. Research Context & Landmark Papers

| Paper / Book | Authors & Year | Key Contribution |
| :--- | :--- | :--- |
| **A Logical Calculus of Nervous Activity** | McCulloch & Pitts (1943) | First mathematical model of a threshold neuron computing Boolean logic. |
| **The Perceptron** | Rosenblatt (1958) | Introduced learnable weights and the mistake-driven Perceptron update rule. |
| **Perceptrons** | Minsky & Papert (1969) | Proved single-layer perceptrons cannot solve XOR (parity), motivating deep networks. |

---

## 5. Worked Numericals

### Numerical 1: Tracing Perceptron Updates
Train a Perceptron with $\mathbf{w}_0 = [0, 0]^T$, $b_0 = 0$, $\eta = 1$ on the AND gate using $\{+1, -1\}$ labels:
$((0,0), -1), ((0,1), -1), ((1,0), -1), ((1,1), +1)$. Predict $\hat{y} = +1$ if $\mathbf{w}^T \mathbf{x} + b \ge 0$ else $-1$. Trace Epoch 1.

**Solution:**
1. $((0,0), -1)$: $\mathbf{w}^T\mathbf{x}+b = 0 \ge 0 \implies \hat{y} = +1 \neq -1$ (Mistake!).
   Update: $\mathbf{w} = [0,0]^T + (-1)[0,0]^T = [0,0]^T$, $b = 0 + (-1) = -1$.
2. $((0,1), -1)$: $0(0) + 0(1) - 1 = -1 < 0 \implies \hat{y} = -1$ (Correct).
3. $((1,0), -1)$: $0(1) + 0(0) - 1 = -1 < 0 \implies \hat{y} = -1$ (Correct).
4. $((1,1), +1)$: $0(1) + 0(1) - 1 = -1 < 0 \implies \hat{y} = -1 \neq +1$ (Mistake!).
   Update: $\mathbf{w} = [0,0]^T + (+1)[1,1]^T = [1,1]^T$, $b = -1 + 1 = 0$.

### Numerical 2: Novikoff Mistake Bound
A linearly separable dataset in $\mathbb{R}^2$ has maximum norm $R = 5$ and geometric margin $\gamma = 0.5$. What is the maximum number of mistakes the Perceptron algorithm can make?

**Solution:**

$$
k \le \left(\frac{R}{\gamma}\right)^2 = \left(\frac{5}{0.5}\right)^2 = 10^2 = 100 \text{ mistakes.}
$$

---

### Numerical 3: McCulloch-Pitts Neuron Design for $\text{AND\_NOT}(x_1, x_2) = x_1 \land \neg x_2$

Design a McCulloch-Pitts neuron with $x_1$ excitatory (weight $+1$), $x_2$ inhibitory, and threshold $\theta$ to compute $x_1 \land \neg x_2$.

**Solution:**
- If $x_2 = 1$ (inhibitory active), the neuron outputs $0$ regardless of $x_1$, matching $(0, 1) \to 0$ and $(1, 1) \to 0$.
- If $x_2 = 0$, we need $x_1 \ge \theta$ to output $1$ iff $x_1 = 1$, so set $\theta = \mathbf{1}$.

### Numerical 4: Signed Distance from a Perceptron Hyperplane

A perceptron has $\mathbf{w} = [3, -4]^T$ and $b = 2$. Compute the signed distance from $\mathbf{x} = [2, 1]^T$ to the decision hyperplane $\mathbf{w}^T \mathbf{x} + b = 0$.

**Solution:**

$$
d = \frac{\mathbf{w}^T \mathbf{x} + b}{\|\mathbf{w}\|_2} = \frac{3(2) + (-4)(1) + 2}{\sqrt{3^2 + (-4)^2}} = \frac{6 - 4 + 2}{5} = \frac{4}{5} = \mathbf{0.80}
$$

---

## 6. Common Pitfalls & Summary Checklist

- **Pitfall 1 — Non-uniqueness of Perceptron Solution:** Unlike SVM (which finds the *maximum-margin* hyperplane), the Perceptron stops as soon as *any* separating hyperplane is found, depending on data ordering and initialization.
- **Pitfall 2 — Oscillations on Non-Separable Data:** If the dataset is not linearly separable (like XOR), the Perceptron Learning Algorithm **never converges** and cycles forever unless a max-epoch cap or Pocket Algorithm is used.

**Checklist:**
- [ ] Prove XOR is not linearly separable algebraically and geometrically.
- [ ] Derive the Novikoff mistake bound $(R/\gamma)^2$.
- [ ] Run [week01_perceptron_pytorch.py](week01_perceptron_pytorch.py) to verify Perceptron convergence and XOR failure.
