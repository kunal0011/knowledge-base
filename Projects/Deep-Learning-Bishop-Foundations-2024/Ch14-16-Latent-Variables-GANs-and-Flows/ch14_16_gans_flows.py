"""Bishop & Bishop (2024) Ch 14-16 Lab: Optimal GAN D* and RealNVP Flow Exact Likelihood."""
import numpy as np


def main() -> None:
    # Numerical 1: GAN Optimal Discriminator & Global Minimum
    p_data, p_g = 0.6, 0.2
    d_star = p_data / (p_data + p_g)
    v_opt = np.log(0.5) + np.log(0.5)
    print(f"D*(x) = {d_star:.4f}, V_min = {v_opt:.5f} (-ln 4 = {-np.log(4):.5f})")
    assert np.isclose(d_star, 0.75) and np.isclose(v_opt, -np.log(4.0))

    # Numerical 2: Affine Coupling Flow Invertibility + Exact Log-Likelihood
    x = np.array([2.0, 5.0])
    z1 = x[0]
    s = 0.5 * z1
    t = z1**2
    z2 = (x[1] - t) * np.exp(-s)

    # Verify round-trip forward pass recovers x
    x_rec = np.array([z1, z2 * np.exp(s) + t])
    assert np.allclose(x, x_rec)

    log_pz = -np.log(2 * np.pi) - 0.5 * (z1**2 + z2**2)
    log_det_jac = s
    log_px = log_pz - log_det_jac
    print(f"z = [{z1:.4f}, {z2:.5f}], log p_X(x) = {log_px:.5f}")
    assert np.isclose(log_px, -4.90555, atol=1e-4)
    print("Ch14-16 verification passed!")


if __name__ == "__main__":
    main()
