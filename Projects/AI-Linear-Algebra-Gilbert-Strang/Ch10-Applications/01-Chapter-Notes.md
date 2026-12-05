# Chapter 10: Applications

> **Reference:** Gilbert Strang, *Introduction to Linear Algebra*, Ch. 10 (Sections 10.1–10.7)  
> **Solved Numericals:** [02-Solved-Numericals.md](02-Solved-Numericals.md) | **Lab:** [ch10_applications.py](ch10_applications.py)

---

## 10.1 Graphs and Networks: Incidence Matrix & Graph Laplacian

### Beginner's Intuition: A Graph *Is* a Matrix!
Take any network of $n$ nodes (cities, circuit junctions) and $m$ directed edges (roads, wires). How do you turn that drawing into linear algebra?
Build the **incidence matrix** $A \in \mathbb{R}^{m \times n}$: for each edge $e = (u \to v)$, put $-1$ at node $u$ and $+1$ at node $v$.

Now look at what each of the **Four Fundamental Subspaces** means physically:
1. **$Ax = 0$ (Nullspace $N(A)$):** $x_v - x_u = 0$ on every edge! In a connected graph, all nodes must have the **same voltage/potential**: $x = c\mathbf{1}$ ($\dim = 1$).
2. **$A^\top y = 0$ (Left Nullspace $N(A^\top)$):** At every node, (flow in) $-$ (flow out) $= 0$ — **Kirchhoff's Current Law**! Every loop/cycle in the graph gives a solution $y$ ($\dim = m - n + 1$, Euler's formula!).
3. **Graph Laplacian ($L = A^\top A$):** Putting $e = -Ax$, Ohm's Law $y = Ce$, and KCL $A^\top y = f$ together gives $A^\top C A x = f$. When $C = I$, $L = A^\top A = D - W$ (Degree matrix minus Adjacency matrix) is symmetric positive semidefinite!

---

## 10.2 Matrices in Engineering: Strang's Universal Framework ($A^\top C A u = f$)

Whether you are analyzing **hanging springs**, **2D bridges/trusses**, **electrical circuits**, or **finite-element heat flow**, the exact same 3-step blueprint appears:
1. **Geometry / Differences:** $e = A u$ (displacements $u \to$ stretches $e$).
2. **Physics / Material Law:** $y = C e$ (stretches $e \to$ internal forces $y$, where $C \succ 0$ holds spring constants).
3. **Equilibrium:** $A^\top y = f$ (internal forces balance external loads $f$).

Combine them: **$K u = A^\top C A u = f$**. Because $C \succ 0$, $K = A^\top C A$ is automatically symmetric and positive definite (when enough nodes are anchored so $N(A) = \{0\}$)!

---

## 10.3 Markov Matrices, Population, and Economics

### Beginner's Intuition: Moving Probabilities Around
Suppose 80% of city residents stay in the city and 20% move to the suburbs each year, while 30% of suburbanites move to the city and 70% stay.
Put those probabilities in columns of $M$:
- Every entry $M_{ij} \ge 0$ (no negative probabilities).
- Every **column sums to $1$** (100% of people must end up *somewhere*!).

**Why does $\lambda_1 = 1$ always appear?** Because $\mathbf{1}^\top M = \mathbf{1}^\top \implies M^\top \mathbf{1} = \mathbf{1}$ (every row of $M^\top$ sums to 1, so $M^\top$ has eigenvalue $1$, and $M$ has the same eigenvalues as $M^\top$!).
And because all other $|\lambda_i| < 1$ (when $M^k > 0$), $u_k = M^k u_0 = c_1 (1)^k x_1 + c_2 \lambda_2^k x_2 + \dots$ converges to the unique **steady state** $x_\infty$!

---

## 10.4 Linear Programming (Simplex & Duality)

Optimize a linear objective $\max c^\top x$ inside linear walls $Ax \le b, x \ge 0$.
- **Why the optimum is always at a corner:** Because $c^\top x$ is a flat tilted plane, its highest point on a flat-sided polytope must touch a **vertex (corner)**!
- **Duality:** Every maximization problem has a twin minimization problem $\min b^\top y$ ($A^\top y \ge c, y \ge 0$) whose minimum equals the primal maximum.

---

## 10.5 Fourier Series: Linear Algebra for Functions

Think of a smooth function $f(x)$ on $[0, 2\pi]$ as an **infinite-dimensional vector**, and the integral $\langle f, g \rangle = \int_0^{2\pi} f(x)g(x)\,dx$ as its **dot product**!
Because $\int_0^{2\pi} \sin(mx)\cos(nx)\,dx = 0$ and $\int_0^{2\pi} \cos(mx)\cos(nx)\,dx = 0$ ($m \neq n$), the sines and cosines form an **orthogonal basis**! Finding a Fourier coefficient $a_k$ is literally just **1D orthogonal projection**: $\frac{\langle f, \cos kx \rangle}{\langle \cos kx, \cos kx \rangle}$!

---

## 10.6–10.7 Computer Graphics & Cryptography

- **Computer Graphics:** Translation $x \mapsto x + t$ is *not* linear in 3D, so we append a $1$: $(x, y, z, 1)^\top$ (**homogeneous coordinates**). Now rotations, scaling, *and* translations are all $4 \times 4$ matrix multiplications!
- **Cryptography (Hill Cipher):** Encode letters `A..Z` as `0..25`, multiply blocks by key matrix $K \pmod{26}$, and decrypt with $K^{-1} \pmod{26}$ (valid iff $\det K$ has no common factor with $26$).
