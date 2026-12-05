# Module 02: Quiz & Detailed Solutions

> **Topic:** Detailed Balance, Metropolis-Hastings, Gibbs Sampling & HMC  
> **Instructions:** Solve all 4 questions before expanding the solutions.

---

### Question 1
Why is the **Leapfrog integrator** used instead of Euler's method in Hamiltonian Monte Carlo (HMC)?
- (A) Because Euler's method is symplectic and volume-preserving.
- (B) Because Leapfrog is **time-reversible and exactly volume-preserving** ($\det J = 1$), so no Jacobian factor is needed in the MH acceptance ratio and energy drift stays bounded over long trajectories.
- (C) Because Leapfrog does not require gradients $\nabla U(\mathbf{x})$.
- (D) Because Leapfrog eliminates the MH accept/reject step completely.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
Symplectic integrators like Leapfrog preserve phase-space volume ($\det J = 1$) via shear transformations and are exactly reversible upon negating $\mathbf{p}$, ensuring exact detailed balance with $\alpha = \min(1, e^{-\Delta H})$.

</details>

---

### Question 2 (Numerical)
In **Gibbs Sampling**, you propose $x_j' \sim p(x_j' \mid \mathbf{x}_{-j})$. What is the Metropolis-Hastings acceptance probability $\alpha(\mathbf{x}, \mathbf{x}')$?

<details>
<summary>Show Solution</summary>

**Correct Answer:** **`1`** (100% acceptance)

**Step-by-Step Explanation:**
Since $q(\mathbf{x}' \mid \mathbf{x}) = p(x_j' \mid \mathbf{x}_{-j})$ and $\pi(\mathbf{x}) = p(x_j \mid \mathbf{x}_{-j}) p(\mathbf{x}_{-j})$, the ratio $\frac{\pi(\mathbf{x}') q(\mathbf{x} \mid \mathbf{x}')}{\pi(\mathbf{x}) q(\mathbf{x}' \mid \mathbf{x})}$ cancels identically to $1$.

</details>

---

### Question 3 (Numerical)
In symmetric Metropolis sampling ($q(x' \mid x) = q(x \mid x')$) targeting $\tilde{\pi}(x) = e^{-x^2}$, you are at $x = 1$ and propose $x' = 2$. What is the acceptance probability $\alpha(1, 2)$? *(Round to 4 decimal places.)*

<details>
<summary>Show Solution</summary>

**Correct Answer:** **`0.0498`** ($e^{-3} \approx 0.0498$)

**Step-by-Step Explanation:**
Because $q$ is symmetric, $\frac{q(x \mid x')}{q(x' \mid x)} = 1$. Thus:
$$\alpha(1, 2) = \min\left(1,\; \frac{e^{-2^2}}{e^{-1^2}}\right) = \min\big(1,\; e^{-3}\big) = e^{-3} \approx 0.0498$$

</details>

---

### Question 4
Why does random-walk Metropolis-Hastings struggle in $d = 1{,}000$ dimensions compared to HMC?
- (A) Because MH requires knowing the normalizing constant $Z$.
- (B) Because isotropic random walks either take tiny steps (diffusive exploration needing $O(d^2)$ steps) or jump outside the narrow **typical set** shell, causing acceptance $\to 0$, whereas HMC uses $\nabla \log p$ to glide along the typical set.
- (C) Because MH cannot sample from Gaussians.
- (D) Because HMC has $O(1)$ gradient cost per dimension.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
In high dimensions, probability mass concentrates in a thin shell (the typical set) where volume and density balance. Random-walk proposals almost always step outside this thin shell unless step size scales as $O(1/\sqrt{d})$, whereas HMC follows gradient-guided energy contours!

</details>
