# Chapter 9: Complex Vectors and Matrices

> **Reference:** Gilbert Strang, *Introduction to Linear Algebra*, Ch. 9 (Sections 9.1–9.3)  
> **Solved Numericals:** [02-Solved-Numericals.md](02-Solved-Numericals.md) | **Lab:** [ch09_complex_fft.py](ch09_complex_fft.py)

---

## 9.1 Complex Numbers, Inner Products & Conjugate Transpose

### Beginner's Intuition: Why Do Complex Numbers Suddenly Appear?
Even a simple **real** $2 \times 2$ rotation matrix like $R = \begin{bmatrix} 0 & -1 \\ 1 & 0 \end{bmatrix}$ ($90^\circ$ rotation) has $\det(R - \lambda I) = \lambda^2 + 1 = 0 \implies \lambda = \pm i$! Complex eigenvalues represent **rotations and oscillations**.

### Why Must We Conjugate the Dot Product?
Try taking the ordinary real dot product $z^\top z$ of the nonzero vector $z = \begin{bmatrix} 1 \\ i \end{bmatrix}$:

$$
1^2 + i^2 = 1 - 1 = 0 \quad (\text{Zero length for a nonzero vector!})
$$

To fix this, always take the **complex conjugate** ($\bar{z} = a - ib$ for $z = a + ib$) of the first vector:

$$
\langle u, v \rangle = u^H v = \bar{u}^\top v = \sum_{j=1}^n \bar{u}_j v_j, \qquad \|u\|^2 = u^H u = \sum_{j=1}^n |u_j|^2 > 0
$$

The symbol $A^H = \bar{A}^\top$ (conjugate transpose) replaces $A^\top$ everywhere in complex linear algebra!

---

## 9.2 Hermitian and Unitary Matrices

Every real matrix family has a complex twin — just replace $\top$ with $H$:

| Real World ($\mathbb{R}$) | Complex World ($\mathbb{C}$) | Meaning | Key Guarantee |
| :--- | :--- | :--- | :--- |
| Symmetric ($A^\top = A$) | **Hermitian** ($A^H = A$) | $a_{ij} = \overline{a_{ji}}$ (real diagonal!) | **Real** eigenvalues, orthogonal eigenvectors: $A = Q \Lambda Q^H$ |
| Orthogonal ($Q^\top Q = I$) | **Unitary** ($U^H U = I$) | $U^{-1} = U^H$ | Preserves complex lengths $\|Ux\| = \|x\|$; $|\lambda_i| = 1$ |
| Skew-symmetric ($K^\top = -K$) | **Skew-Hermitian** ($K^H = -K$) | $k_{ij} = -\overline{k_{ji}}$ | **Purely imaginary** eigenvalues $\lambda = i \omega$ |

---

## 9.3 The Fast Fourier Transform (FFT)

### Beginner's Intuition: What Is the Fourier Matrix $F_n$?
The Discrete Fourier Transform (DFT) decomposes a signal $x \in \mathbb{C}^n$ into $n$ pure complex frequencies $\omega^k$ ($\omega = e^{2\pi i / n}$, the $n$-th root of unity where $\omega^n = 1$):

$$
(F_n)_{jk} = \omega^{jk} \quad (0 \le j, k < n)
$$

Because the columns of $F_n$ are **orthogonal** with squared length $n$ ($F_n^H F_n = n I_n$), $\frac{1}{\sqrt{n}} F_n$ is **Unitary** and inverting the transform is instant: $F_n^{-1} = \frac{1}{n} F_n^H$!

### Why Is the FFT One of the Most Important Algorithms Ever?
Multiplying an $n \times n$ matrix $F_n$ by $x$ normally takes $n^2$ operations (for $n = 2^{20} \approx 10^6$, $n^2 = 10^{12}$!).
**Cooley-Tukey's insight:** Because $\omega^2$ is an $(n/2)$-th root of unity, $F_n$ splits into **two half-size** transforms $F_{n/2}$ on the even and odd indices, glued together by diagonal **twiddle factors** $D_{n/2} = \operatorname{diag}(1, \omega, \dots, \omega^{n/2 - 1})$:

$$
F_n = \begin{bmatrix} I_{n/2} & D_{n/2} \\ I_{n/2} & -D_{n/2} \end{bmatrix} \begin{bmatrix} F_{n/2} & 0 \\ 0 & F_{n/2} \end{bmatrix} P
$$

Repeating this $\log_2 n$ times drops the cost from $n^2$ down to **$\frac{1}{2} n \log_2 n$**!
