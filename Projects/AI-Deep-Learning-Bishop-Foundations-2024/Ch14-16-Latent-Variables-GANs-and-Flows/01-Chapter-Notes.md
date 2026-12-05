# Chapters 14–16: Sampling, GANs & Normalizing Flows

| Field | Details |
|---|---|
| **Module** | [Deep Learning — Bishop & Bishop (2024)](../README.md) |
| **Book Chapters** | Chapters 14–16 |
| **Prerequisites** | [Ch 05–08 MLPs, Backprop & Regularization](../Ch05-08-MLPs-Backprop-and-Regularization/01-Chapter-Notes.md) |
| **Companion Lab** | [ch14_16_gans_flows.py](ch14_16_gans_flows.py) |
| **Solved Numericals** | [02-Solved-Numericals.md](02-Solved-Numericals.md) |
| **Key Concepts** | Langevin Sampling, GAN Minimax, Jensen-Shannon Divergence, Change of Variables, Affine Coupling Flows |

---

## 1. Chapter Overview & Visual Architecture

Chapters 14–16 introduce **deep generative modeling** — learning to sample from complex data distributions $p_{\text{data}}(\mathbf{x})$ rather than only predicting labels. We compare three paradigms: score-guided MCMC sampling (Ch 14), implicit adversarial training via GANs (Ch 15), and exact-likelihood invertible transformations via Normalizing Flows (Ch 16).

```mermaid
flowchart LR
    Z["Prior Noise z ~ N(0, I)"] --> GAN["GAN Generator x = G(z)"]
    GAN --> Disc["Discriminator D(x) vs Real Data"]
    Z --> Flow["Invertible Flow x = f(z)"]
    Flow -- "Exact Log-Likelihood (det J)" --> MLE["Maximize ln p_X(x)"]
    Data["Data Space x"] --> Score["Score Field grad ln p(x)"]
    Score --> MCMC["Langevin Dynamics Sampling"]
```

---

## 2. Beginner Intuition: Three Ways to Generate Data

Suppose we want to sample realistic images $\mathbf{x} \sim p_{\text{data}}(\mathbf{x})$ starting from simple noise $\mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$:
1. **Sampling & Score-based (Ch 14):** MCMC / Langevin dynamics walks uphill along the **score** $\nabla_{\mathbf{x}} \ln p(\mathbf{x})$ with added Gaussian noise.
2. **GANs (Ch 15):** An implicit generator $\mathbf{x} = G(\mathbf{z})$ plays a two-player game against a discriminator $D(\mathbf{x})$ trying to tell real from fake — no explicit likelihood needed.
3. **Normalizing Flows (Ch 16):** Use an **invertible** bijection $\mathbf{x} = f(\mathbf{z})$ so we can compute the *exact* log-likelihood $\ln p(\mathbf{x})$ via the **change-of-variables formula**.

---

## 3. Core Mathematics & Derivations

### 3.1 Generative Adversarial Networks (GANs)
Minimax objective for generator $G: \mathbb{R}^d \to \mathbb{R}^D$ and discriminator $D: \mathbb{R}^D \to (0, 1)$:

$$
\min_G \max_D V(D, G) = \mathbb{E}_{\mathbf{x}\sim p_{\text{data}}}[\ln D(\mathbf{x})] + \mathbb{E}_{\mathbf{z}\sim p_z}[\ln(1 - D(G(\mathbf{z})))].
$$

For fixed $G$, the **optimal discriminator** is:

$$
D^*(\mathbf{x}) = \frac{p_{\text{data}}(\mathbf{x})}{p_{\text{data}}(\mathbf{x}) + p_g(\mathbf{x})}.
$$

Plugging $D^*$ back into $V(D^*, G)$ gives:

$$
V(D^*, G) = 2\,\text{JSD}(p_{\text{data}} \,\Vert\, p_g) - \ln 4,
$$

where $\text{JSD}(P \,\Vert\, Q) = \frac{1}{2} D_{\text{KL}}(P \,\Vert\, M) + \frac{1}{2} D_{\text{KL}}(Q \,\Vert\, M)$ with $M = \frac{1}{2}(P+Q)$ is the Jensen–Shannon divergence ($\text{JSD} \in [0, \ln 2]$), yielding a unique global minimum at $p_g = p_{\text{data}}$ with value $-\ln 4$.

### 3.2 Normalizing Flows & Change of Variables
If $\mathbf{z} \sim p_Z(\mathbf{z})$ ($\mathbf{z} \in \mathbb{R}^D$) and $\mathbf{x} = f(\mathbf{z}) \in \mathbb{R}^D$ is a diffeomorphism with $\mathbf{z} = f^{-1}(\mathbf{x})$ and Jacobian $\mathbf{J}_f(\mathbf{z}) = \frac{\partial f(\mathbf{z})}{\partial \mathbf{z}} \in \mathbb{R}^{D \times D}$:

$$
p_X(\mathbf{x}) = p_Z(f^{-1}(\mathbf{x})) \left|\det \frac{\partial f^{-1}(\mathbf{x})}{\partial \mathbf{x}}\right| \implies \ln p_X(\mathbf{x}) = \ln p_Z(\mathbf{z}) - \ln \left|\det \frac{\partial f(\mathbf{z})}{\partial \mathbf{z}}\right|.
$$

**Affine Coupling Layer (RealNVP):** Split $\mathbf{z} = [\mathbf{z}_{1:d}, \mathbf{z}_{d+1:D}]$:

$$
\mathbf{x}_{1:d} = \mathbf{z}_{1:d}, \qquad \mathbf{x}_{d+1:D} = \mathbf{z}_{d+1:D} \odot \exp(s(\mathbf{z}_{1:d})) + t(\mathbf{z}_{1:d}).
$$

Its Jacobian is lower-triangular, so $\ln |\det \mathbf{J}| = \sum_{i=1}^{D-d} s(\mathbf{z}_{1:d})_i$ in $O(D)$ time!

### 3.3 Step-by-Step "Trivial" Details Explained
1. **Why does the Jacobian determinant appear in Normalizing Flows?**
   A probability density is probability *per unit volume*. If $f(z) = 2z$ stretches the $x$-axis by $2\times$, the same probability mass is spread over twice the length, so the density must be divided by $2$: $p_X(x) = p_Z(x/2) \cdot \frac{1}{2}$. In $D$ dimensions, local volume scales by $|\det \mathbf{J}_f|$.
2. **Why is the Affine Coupling Jacobian trivial to compute?**
   Because $\frac{\partial \mathbf{x}_{1:d}}{\partial \mathbf{z}_{d+1:D}} = \mathbf{0}$ (top-right block is zero), the Jacobian matrix is block lower-triangular:

$$
\mathbf{J} = \begin{bmatrix}
\mathbf{I}_d & \mathbf{0} \\
\frac{\partial \mathbf{x}_{d+1:D}}{\partial \mathbf{z}_{1:d}} & \text{diag}(\exp(s(\mathbf{z}_{1:d})))
\end{bmatrix}.
$$

   The determinant of a triangular matrix is simply the product of its diagonal entries — we never even need to compute the bottom-left derivative $\frac{\partial \mathbf{x}_{d+1:D}}{\partial \mathbf{z}_{1:d}}$.
3. **Why does GAN training suffer from vanishing gradients early on?**
   If $p_{\text{data}}$ and $p_g$ have disjoint support, $D^*(\mathbf{x}) \to 1$ on real and $0$ on fake, so $\ln(1 - D(G(\mathbf{z})))$ saturates flat. Using the **non-saturating loss** $-\ln D(G(\mathbf{z}))$ fixes the gradient magnitude.

---

## 4. Algorithms, Failure Modes & Edge Cases

### Non-Saturating GAN Update & Spectral Normalization
In practice, $G$ minimizes $-\mathbb{E}_{\mathbf{z}}[\ln D(G(\mathbf{z}))]$ instead of $\mathbb{E}_{\mathbf{z}}[\ln(1 - D(G(\mathbf{z})))]$, and $D$ is often regularized via **Spectral Normalization** or gradient penalties (WGAN-GP) to keep its Lipschitz constant bounded.

### Common Failure Modes
- **GAN Mode Collapse:** $G$ discovers a few outputs that fool $D$ and ignores the rest of $p_{\text{data}}$ (e.g., generating only one digit class), achieving low diversity despite sharp samples.
- **Disjoint Support & JSD Saturation:** When $p_{\text{data}}$ and $p_g$ lie on non-overlapping low-dimensional manifolds, $\text{JSD}(p_{\text{data}} \Vert p_g) = \ln 2$ is constant with zero gradient; Wasserstein distance (WGAN) or adding instance noise mitigates this.
- **Flow Dimension & Expressiveness Constraint:** Flows require $\dim(\mathbf{z}) = \dim(\mathbf{x})$ and invertible layers; single affine coupling layers leave $\mathbf{z}_{1:d}$ unchanged, so you must alternate/permute partitions across layers. Also clamp $s(\mathbf{z}_{1:d})$ (e.g., via $\tanh$) to prevent $\exp(s)$ overflow.

---

## 5. Lab & Companion Walkthrough

- **Solved Numericals ([02-Solved-Numericals.md](02-Solved-Numericals.md)):** Computes (1) the optimal GAN discriminator $D^*(x)$ and JSD minimum $-\ln 4$, and (2) the inverse mapping $\mathbf{z}$ and exact $\ln p_X(\mathbf{x})$ in an affine coupling flow.
- **Python Verification Lab ([ch14_16_gans_flows.py](ch14_16_gans_flows.py)):** Verifies `D*(x)` and `V_min` against `-np.log(4)`, and evaluates the forward/inverse affine coupling flow `z = [z1, z2]` and `log p_X(x)`.

---

## 6. Summary & Key Takeaways

- **GANs trade likelihood for sample sharpness:** Optimizing the minimax game implicitly minimizes $\text{JSD}(p_{\text{data}} \Vert p_g)$, but suffers from mode collapse and unstable saddle-point dynamics.
- **Flows provide exact likelihoods:** Invertibility + triangular Jacobians make $\ln p_X(\mathbf{x})$ tractable in $O(D)$ time.
- **Volume distortion is accounted for by $|\det \mathbf{J}|$:** Stretching space dilutes probability density; compressing space concentrates it.
- **Score-based sampling bridges to Diffusion:** Walking along $\nabla_{\mathbf{x}} \ln p(\mathbf{x})$ avoids normalizing constants altogether.

---
← [Previous: Ch 12–13 GNNs & Continuous-Time Models](../Ch12-13-GNNs-and-Continuous-Time/01-Chapter-Notes.md) | [Module Index](../README.md) | [Next: Ch 17–18 VAEs & Diffusion Models →](../Ch17-18-VAEs-and-Diffusion-Models/01-Chapter-Notes.md)
