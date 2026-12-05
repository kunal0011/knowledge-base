# Chapter 10: Solved Numericals (All Problem Varieties)

> **Notes:** [01-Chapter-Notes.md](01-Chapter-Notes.md) | **Lab:** [ch10_applications.py](ch10_applications.py)

---

### Type 1: Graph Incidence Matrix & Graph Laplacian $L = A^\top A$
**Problem:** A triangle graph has 3 nodes ($1, 2, 3$) and 3 directed edges: $e_1 = (1 \to 2)$, $e_2 = (2 \to 3)$, $e_3 = (1 \to 3)$. Write $A$, find $N(A)$ and $N(A^\top)$, and compute $L = A^\top A$.

**Solution:**
1. $A = \begin{bmatrix} -1 & 1 & 0 \\ 0 & -1 & 1 \\ -1 & 0 & 1 \end{bmatrix}$.
2. $N(A) = \operatorname{span}([1, 1, 1]^\top)$ ($\dim = 1$, connected).
3. $N(A^\top)$: Row 1 + Row 2 $-$ Row 3 $= 0 \implies y = [1, 1, -1]^\top$ (the triangle loop!).
4. Graph Laplacian: $L = A^\top A = \begin{bmatrix} 2 & -1 & -1 \\ -1 & 2 & -1 \\ -1 & -1 & 2 \end{bmatrix} = D - W$ (Degree $2I$ minus Adjacency).

---

### Type 2: Markov Matrix Steady State ($M x_\infty = x_\infty$)
**Problem:** Find the steady-state vector $x_\infty$ for $M = \begin{bmatrix} 0.8 & 0.3 \\ 0.2 & 0.7 \end{bmatrix}$ and compute $M^2 u_0$ for $u_0 = [1, 0]^\top$.

**Solution:**
1. Eigenvalues: $\lambda_1 = 1$, $\lambda_2 = \operatorname{tr}(M) - 1 = 1.5 - 1 = 0.5$.
2. Steady state $(M - I)x_\infty = \begin{bmatrix} -0.2 & 0.3 \\ 0.2 & -0.3 \end{bmatrix} x_\infty = 0 \implies 0.2 x_1 = 0.3 x_2$.
   Normalizing $x_1 + x_2 = 1$: $x_\infty = \begin{bmatrix} 0.6 \\ 0.4 \end{bmatrix}$.
3. $M u_0 = [0.8, 0.2]^\top$; $M^2 u_0 = [0.8(0.8) + 0.3(0.2), \; 0.2(0.8) + 0.7(0.2)]^\top = [0.70, 0.30]^\top$ (approaching $[0.6, 0.4]^\top$ at rate $0.5^k$).

---

### Type 3: Fourier Coefficients of a Square Wave
**Problem:** Find the Fourier sine coefficient $b_k$ on $[-\pi, \pi]$ for the odd square wave $f(x) = +1$ ($0 < x < \pi$) and $f(x) = -1$ ($-\pi < x < 0$).

**Solution:**
Because $f(x)$ is odd, $a_0 = a_k = 0$.

$$
b_k = \frac{1}{\pi} \int_{-\pi}^{\pi} f(x) \sin(kx) \, dx = \frac{2}{\pi} \int_0^\pi \sin(kx) \, dx = \frac{2}{\pi} \left[ -\frac{\cos(kx)}{k} \right]_0^\pi = \frac{2(1 - (-1)^k)}{k \pi}
$$

Thus $b_k = \frac{4}{k\pi}$ for odd $k$ and $0$ for even $k$: $f(x) = \frac{4}{\pi}\left(\sin x + \frac{\sin 3x}{3} + \frac{\sin 5x}{5} + \dots\right)$.

---

### Type 4: Homogeneous 2D Graphics (Translate + Rotate)
**Problem:** Rotate point $(2, 0)$ by $90^\circ$ CCW around the origin, then translate by $(3, 1)$ using $3 \times 3$ homogeneous matrices.

**Solution:**

$$
T \cdot R_{90^\circ} \cdot \begin{bmatrix} 2 \\ 0 \\ 1 \end{bmatrix}
= \begin{bmatrix} 1 & 0 & 3 \\ 0 & 1 & 1 \\ 0 & 0 & 1 \end{bmatrix}
\begin{bmatrix} 0 & -1 & 0 \\ 1 & 0 & 0 \\ 0 & 0 & 1 \end{bmatrix}
\begin{bmatrix} 2 \\ 0 \\ 1 \end{bmatrix}
= \begin{bmatrix} 0 & -1 & 3 \\ 1 & 0 & 1 \\ 0 & 0 & 1 \end{bmatrix}
\begin{bmatrix} 2 \\ 0 \\ 1 \end{bmatrix}
= \begin{bmatrix} 3 \\ 3 \\ 1 \end{bmatrix}
$$
