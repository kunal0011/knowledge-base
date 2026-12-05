# Chapters 14–16: Sampling, GANs & Normalizing Flows

## 1. Beginner Intuition: Three Ways to Generate Data
Suppose we want to sample realistic images $\mathbf{x} \sim p_{\text{data}}(\mathbf{x})$ starting from simple noise $\mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$:
1. **Sampling & Score-based (Ch 14):** MCMC / Langevin dynamics walks uphill along the **score** $\nabla_{\mathbf{x}} \ln p(\mathbf{x})$ with added noise.
2. **GANs (Ch 15):** Implicit generator $\mathbf{x} = G(\mathbf{z})$ plays a two-player game against a discriminator $D(\mathbf{x})$ trying to tell real from fake — no explicit likelihood needed.
3. **Normalizing Flows (Ch 16):** Use an **invertible** bijection $\mathbf{x} = f(\mathbf{z})$ so we can compute the *exact* log-likelihood $\ln p(\mathbf{x})$ via the **change-of-variables formula**.

## 2. Core Mathematics

### 2.1 Generative Adversarial Networks (GANs)
Minimax objective:
$$\min_G \max_D V(D, G) = \mathbb{E}_{\mathbf{x}\sim p_{\text{data}}}[\ln D(\mathbf{x})] + \mathbb{E}_{\mathbf{z}\sim p_z}[\ln(1 - D(G(\mathbf{z})))].$$
For fixed $G$, the **optimal discriminator** is:
$$D^*(\mathbf{x}) = \frac{p_{\text{data}}(\mathbf{x})}{p_{\text{data}}(\mathbf{x}) + p_g(\mathbf{x})}.$$
Plugging $D^*$ back into $V(D^*, G)$ gives:
$$V(D^*, G) = 2\,\text{JSD}(p_{\text{data}} \,\|\, p_g) - \ln 4,$$
whose unique global minimum is $p_g = p_{\text{data}}$ with value $-\ln 4$.

### 2.2 Normalizing Flows & Change of Variables
If $\mathbf{z} \sim p_Z(\mathbf{z})$ and $\mathbf{x} = f(\mathbf{z})$ is invertible with $\mathbf{z} = f^{-1}(\mathbf{x})$:
$$p_X(\mathbf{x}) = p_Z(f^{-1}(\mathbf{x})) \left|\det \frac{\partial f^{-1}(\mathbf{x})}{\partial \mathbf{x}}\right| \implies \ln p_X(\mathbf{x}) = \ln p_Z(\mathbf{z}) - \ln \left|\det \frac{\partial f(\mathbf{z})}{\partial \mathbf{z}}\right|.$$
**Affine Coupling Layer (RealNVP):** Split $\mathbf{z} = [\mathbf{z}_{1:d}, \mathbf{z}_{d+1:D}]$:
$$\mathbf{x}_{1:d} = \mathbf{z}_{1:d}, \qquad \mathbf{x}_{d+1:D} = \mathbf{z}_{d+1:D} \odot \exp(s(\mathbf{z}_{1:d})) + t(\mathbf{z}_{1:d}).$$
Its Jacobian is lower-triangular, so $\ln |\det J| = \sum_{i} s(\mathbf{z}_{1:d})_i$ in $O(D)$ time!

---

## 3. Step-by-Step "Trivial" Details Explained
1. **Why does the Jacobian determinant appear in Normalizing Flows?**
   A probability density is probability *per unit volume*. If $f(z) = 2z$ stretches the $x$-axis by $2\times$, the same probability mass is spread over twice the length, so the density must be divided by $2$: $p_X(x) = p_Z(x/2) \cdot \frac{1}{2}$. In $D$ dimensions, local volume scales by $|\det J_f|$.
2. **Why is the Affine Coupling Jacobian trivial to compute?**
   Because $\frac{\partial \mathbf{x}_{1:d}}{\partial \mathbf{z}_{d+1:D}} = \mathbf{0}$ (top-right block is zero), the Jacobian matrix is block lower-triangular:
   $$J = \begin{bmatrix} \mathbf{I}_d & \mathbf{0} \\ \frac{\partial \mathbf{x}_{d+1:D}}{\partial \mathbf{z}_{1:d}} & \text{diag}(\exp(s(\mathbf{z}_{1:d}))) \end{bmatrix}.$$
   The determinant of a triangular matrix is simply the product of its diagonal entries — we never even need to compute the bottom-left derivative $\frac{\partial \mathbf{x}_{d+1:D}}{\partial \mathbf{z}_{1:d}}$!
3. **Why does GAN training suffer from vanishing gradients early on?**
   If $p_{\text{data}}$ and $p_g$ have disjoint support, $D^*(\mathbf{x}) \to 1$ on real and $0$ on fake, so $\ln(1 - D(G(\mathbf{z})))$ saturates flat. Using the **non-saturating loss** $-\ln D(G(\mathbf{z}))$ fixes the gradient magnitude.
