# Chapters 14–16: Solved Numericals

## Numerical 1: Optimal GAN Discriminator & JSD Minimum
Suppose at a point $\mathbf{x}$, $p_{\text{data}}(\mathbf{x}) = 0.6$ and $p_g(\mathbf{x}) = 0.2$:
- Optimal discriminator: $D^*(\mathbf{x}) = \frac{0.6}{0.6 + 0.2} = 0.75$.
- If $p_g = p_{\text{data}}$ everywhere, $D^*(\mathbf{x}) = \frac{1}{2}$ everywhere, and:
  $$V(D^*, G) = \ln(0.5) + \ln(1 - 0.5) = -2\ln 2 = -\ln 4 \approx -1.38629.$$

## Numerical 2: Exact Log-Likelihood in an Affine Coupling Flow
Let $D = 2$, base distribution $\mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_2)$, and coupling layer:
$x_1 = z_1$, $x_2 = z_2 \cdot \exp(s(z_1)) + t(z_1)$, where $s(z_1) = 0.5 z_1$ and $t(z_1) = z_1^2$.
Given observed point $\mathbf{x} = [2.0, 5.0]$:
1. **Invert to find $\mathbf{z} = f^{-1}(\mathbf{x})$:**
   - $z_1 = x_1 = 2.0$.
   - $s(2.0) = 0.5(2.0) = 1.0$, $t(2.0) = 4.0$.
   - $z_2 = (x_2 - t(z_1)) \exp(-s(z_1)) = (5.0 - 4.0) e^{-1} = e^{-1} \approx 0.36788$.
2. **Base log-density:**
   $\ln p_Z(\mathbf{z}) = -\ln(2\pi) - \frac{1}{2}(z_1^2 + z_2^2) = -1.83788 - \frac{1}{2}(4.0 + 0.13534) = -3.90555$.
3. **Log-determinant adjustment:**
   $\ln |\det J_{f}| = s(z_1) = 1.0$.
   $$\ln p_X(\mathbf{x}) = \ln p_Z(\mathbf{z}) - \ln |\det J_f| = -3.90555 - 1.0 = -4.90555.$$
