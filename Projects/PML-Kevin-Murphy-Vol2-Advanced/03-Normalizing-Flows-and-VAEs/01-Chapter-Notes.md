# Module 03: Normalizing Flows, Coupling Layers (RealNVP), and IWAE / VAEs

> **Book:** Kevin P. Murphy, *PML: Advanced Topics* (Vol. 2), Part III (Latent & Generative Models)  
> **Companion Lab:** [mod03_flows_vae_pytorch.py](mod03_flows_vae_pytorch.py)

---

## 1. Key Intuition (Exact Likelihood via Invertible Maps)

VAEs only optimize a *lower bound* (ELBO) on $\log p_\theta(\mathbf{x})$. **Normalizing Flows** compute the **exact** log-likelihood $\log p_\theta(\mathbf{x})$ by chaining invertible transformations $\mathbf{z}_0 \xrightarrow{f_1} \mathbf{z}_1 \dots \xrightarrow{f_K} \mathbf{x}$ starting from $\mathbf{z}_0 \sim \mathcal{N}(\mathbf{0}, I)$!
The catch? Every layer $f_k$ must be (1) **invertible** and (2) have a **cheap $O(D)$ Jacobian determinant** (not $O(D^3)$!). **Affine Coupling Layers (RealNVP)** solve this by splitting $\mathbf{x} = (\mathbf{x}_{1:d}, \mathbf{x}_{d+1:D})$ so the Jacobian is **lower triangular**, whose determinant is simply the product of its diagonal entries!

---

## 2. Rigorous Mathematical Formulations & Derivations

### 2.1 Normalizing Flow Log-Likelihood & Affine Coupling (Dinh et al., 2017)
For $\mathbf{x} = f_K \circ \dots \circ f_1(\mathbf{z}_0)$ with inverse $\mathbf{z}_0 = f_1^{-1} \circ \dots \circ f_K^{-1}(\mathbf{x})$:
$$\log p(\mathbf{x}) = \log p_0(\mathbf{z}_0) - \sum_{k=1}^K \log \left|\det \frac{\partial f_k(\mathbf{z}_{k-1})}{\partial \mathbf{z}_{k-1}}\right|$$
In a **RealNVP Affine Coupling Layer** ($\mathbf{x} \mapsto \mathbf{y}$):
$$\mathbf{y}_{1:d} = \mathbf{x}_{1:d}, \qquad \mathbf{y}_{d+1:D} = \mathbf{x}_{d+1:D} \odot \exp\big(s(\mathbf{x}_{1:d})\big) + t(\mathbf{x}_{1:d})$$
where $s, t$ are **arbitrary** neural networks (they don't even need to be invertible!).
- **Exact Inverse:** $\mathbf{x}_{1:d} = \mathbf{y}_{1:d}$, and $\mathbf{x}_{d+1:D} = (\mathbf{y}_{d+1:D} - t(\mathbf{y}_{1:d})) \odot \exp(-s(\mathbf{y}_{1:d}))$.
- **Exact Jacobian:**
  $$J = \begin{bmatrix} I_d & \mathbf{0} \\ \frac{\partial \mathbf{y}_{d+1:D}}{\partial \mathbf{x}_{1:d}} & \text{diag}\big(\exp(s(\mathbf{x}_{1:d}))\big) \end{bmatrix} \implies \log |\det J| = \sum_{j} s(\mathbf{x}_{1:d})_j$$
  Computed in **$O(D)$** time!

### 2.2 Importance Weighted Autoencoders (IWAE, Burda et al., 2016)
Instead of a 1-sample ELBO, draw $K$ samples $\mathbf{z}_1, \dots, \mathbf{z}_K \stackrel{\text{iid}}{\sim} q_\phi(\mathbf{z} \mid \mathbf{x})$:
$$\mathcal{L}_K(\mathbf{x}) = \mathbb{E}_{\mathbf{z}_{1:K} \sim q_\phi}\left[\log \left(\frac{1}{K}\sum_{k=1}^K \frac{p_\theta(\mathbf{x}, \mathbf{z}_k)}{q_\phi(\mathbf{z}_k \mid \mathbf{x})}\right)\right]$$
By Jensen's inequality on $\log$, $\mathcal{L}_1 \le \mathcal{L}_2 \le \dots \le \mathcal{L}_K \le \log p_\theta(\mathbf{x})$, and $\lim_{K \to \infty} \mathcal{L}_K = \log p_\theta(\mathbf{x})$!

---

## 3. Worked Numericals

### Numerical 1: RealNVP Coupling Layer Log-Determinant & Inverse
Suppose $D = 2$, $d = 1$, $s(x_1) = 2 x_1$, $t(x_1) = x_1^2$. Given $\mathbf{x} = [1.0, 3.0]^T$, compute $\mathbf{y}$ and $\log|\det J|$.

**Solution:**
1. $y_1 = x_1 = 1.0$.
2. $s(1.0) = 2.0$, $t(1.0) = 1.0 \implies y_2 = 3.0 \cdot e^{2.0} + 1.0 \approx 3(7.3891) + 1 = 23.1672$.
3. $\log|\det J| = s(1.0) = \mathbf{2.0}$.

---

## 4. Checklist
- [ ] Derive the triangular Jacobian of an Affine Coupling Layer and its $O(D)$ log-det.
- [ ] Explain why IWAE tightens the ELBO as $K$ increases.
- [ ] Run [mod03_flows_vae_pytorch.py](mod03_flows_vae_pytorch.py) to verify exact invertibility and $\log|\det J|$ against `torch.autograd.functional.jacobian`.
