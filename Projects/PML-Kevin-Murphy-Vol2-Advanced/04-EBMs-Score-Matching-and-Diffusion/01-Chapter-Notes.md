# Module 04: Energy-Based Models (EBMs), Score Matching, Langevin Dynamics, and Diffusion

> **Book:** Kevin P. Murphy, *PML: Advanced Topics* (Vol. 2), Part III (EBMs & Score-Based Generative Models)  
> **Companion Lab:** [mod04_ebm_score_pytorch.py](mod04_ebm_score_pytorch.py)

---

## 1. Key Intuition (Eliminating the Partition Function $Z_\theta$)

An **Energy-Based Model (EBM)** defines $p_\theta(\mathbf{x}) = \frac{1}{Z_\theta}\exp(-E_\theta(\mathbf{x}))$, where low energy = high probability. Why is MLE hard? Because $Z_\theta = \int e^{-E_\theta(\mathbf{x})} d\mathbf{x}$ is intractable!
**Score-Based Modeling** sidesteps $Z_\theta$ completely by taking $\nabla_{\mathbf{x}} \log p_\theta(\mathbf{x})$:
$$\mathbf{s}_\theta(\mathbf{x}) \triangleq \nabla_{\mathbf{x}} \log p_\theta(\mathbf{x}) = -\nabla_{\mathbf{x}} E_\theta(\mathbf{x}) - \underbrace{\nabla_{\mathbf{x}} \log Z_\theta}_{= \mathbf{0}!} = -\nabla_{\mathbf{x}} E_\theta(\mathbf{x})$$
Because $Z_\theta$ is constant with respect to $\mathbf{x}$, its gradient vanishes! We can then sample using **Langevin Dynamics** $\mathbf{x}_{t+1} = \mathbf{x}_t + \frac{\epsilon}{2} \mathbf{s}_\theta(\mathbf{x}_t) + \sqrt{\epsilon}\boldsymbol{\xi}_t$!

---

## 2. Rigorous Mathematical Formulations & Derivations

### 2.1 Explicit vs. Implicit Score Matching (Hyvärinen, 2005)
We want to minimize Fisher Divergence $\frac{1}{2}\mathbb{E}_{p_{\text{data}}}\big[\|\mathbf{s}_\theta(\mathbf{x}) - \nabla_{\mathbf{x}}\log p_{\text{data}}(\mathbf{x})\|_2^2\big]$, which seemingly requires knowing $\nabla_{\mathbf{x}} \log p_{\text{data}}(\mathbf{x})$!
Integrating by parts (under boundary decay $p_{\text{data}}(\mathbf{x}) \mathbf{s}_\theta(\mathbf{x}) \to \mathbf{0}$ as $\|\mathbf{x}\| \to \infty$), Hyvärinen proved the **exact equivalent objective**:
$$J_{\text{ISM}}(\theta) = \mathbb{E}_{p_{\text{data}}(\mathbf{x})}\left[\text{tr}\big(\nabla_{\mathbf{x}} \mathbf{s}_\theta(\mathbf{x})\big) + \frac{1}{2}\|\mathbf{s}_\theta(\mathbf{x})\|_2^2\right] + \text{const}$$
No $Z_\theta$ and no unknown $\nabla_{\mathbf{x}} \log p_{\text{data}}$!

### 2.2 Denoising Score Matching (Vincent, 2011) & Tweedie's Formula
Corrupt $\mathbf{x} \sim p_{\text{data}}$ with Gaussian noise $\tilde{\mathbf{x}} = \mathbf{x} + \sigma \boldsymbol{\epsilon}$ ($\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, I)$). Then $q_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x}) = \mathcal{N}(\tilde{\mathbf{x}}; \mathbf{x}, \sigma^2 I)$ has exact score:
$$\nabla_{\tilde{\mathbf{x}}} \log q_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x}) = -\frac{\tilde{\mathbf{x}} - \mathbf{x}}{\sigma^2} = -\frac{\boldsymbol{\epsilon}}{\sigma}$$
**Denoising Score Matching (DSM)** minimizes:
$$J_{\text{DSM}}(\theta) = \frac{1}{2}\mathbb{E}_{\mathbf{x}, \boldsymbol{\epsilon}}\left[\left\|\mathbf{s}_\theta(\mathbf{x} + \sigma\boldsymbol{\epsilon}) + \frac{\boldsymbol{\epsilon}}{\sigma}\right\|_2^2\right]$$
Setting $\mathbf{s}_\theta(\tilde{\mathbf{x}}, t) = -\frac{\boldsymbol{\epsilon}_\theta(\tilde{\mathbf{x}}, t)}{\sigma_t}$ recovers the **exact DDPM noise-prediction loss**! And by **Tweedie's Formula**, the MMSE denoiser satisfies $\mathbb{E}[\mathbf{x} \mid \tilde{\mathbf{x}}] = \tilde{\mathbf{x}} + \sigma^2 \nabla_{\tilde{\mathbf{x}}} \log q_\sigma(\tilde{\mathbf{x}})$.

---

## 3. Worked Numericals

### Numerical 1: Score Function & EBM Gradient of a 1D Gaussian
For $E(x) = \frac{(x - \mu)^2}{2\sigma^2}$, compute the score $s(x) = \frac{d}{dx}\log p(x)$.

**Solution:**
$$s(x) = -E'(x) = -\frac{x - \mu}{\sigma^2}$$
Notice at $x > \mu$, $s(x) < 0$ (pushes left toward $\mu$); at $x < \mu$, $s(x) > 0$ (pushes right toward $\mu$)!

---

## 4. Checklist
- [ ] Explain why $\nabla_{\mathbf{x}} \log p_\theta(\mathbf{x})$ eliminates $\log Z_\theta$.
- [ ] Connect Denoising Score Matching $-\boldsymbol{\epsilon}/\sigma$ to DDPM and Tweedie's formula.
- [ ] Run [mod04_ebm_score_pytorch.py](mod04_ebm_score_pytorch.py) to verify Langevin sampling from a Gaussian score field.
