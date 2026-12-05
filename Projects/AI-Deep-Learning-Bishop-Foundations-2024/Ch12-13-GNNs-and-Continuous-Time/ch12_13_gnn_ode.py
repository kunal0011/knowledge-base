"""Bishop & Bishop (2024) Ch 12-13 Lab: GCN Permutation Equivariance & Neural ODE."""
import numpy as np


def main() -> None:
    # Numerical 1: 3-node path GCN + Permutation Equivariance check
    A = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
    A_tilde = A + np.eye(3)
    d_inv_sqrt = np.diag(1.0 / np.sqrt(A_tilde.sum(axis=1)))
    A_hat = d_inv_sqrt @ A_tilde @ d_inv_sqrt
    h0 = np.array([1.0, 0.0, 2.0])
    h1 = A_hat @ h0
    print(f"GCN h1 = {h1.round(4)}")
    assert np.allclose(h1, [0.5, 3.0 / np.sqrt(6.0), 1.0])

    # Permutation equivariance: swap nodes 0 and 1
    P = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    A_perm = P @ A @ P.T
    A_tilde_p = A_perm + np.eye(3)
    d_inv_p = np.diag(1.0 / np.sqrt(A_tilde_p.sum(axis=1)))
    h1_perm = (d_inv_p @ A_tilde_p @ d_inv_p) @ (P @ h0)
    assert np.allclose(h1_perm, P @ h1)

    # Numerical 2: Neural ODE Euler vs RK4 vs Exact
    def f(z):
        return -2.0 * z

    z_euler = 1.0
    dt = 0.1
    for _ in range(10):
        z_euler = z_euler + dt * f(z_euler)

    z_rk4 = 1.0
    for _ in range(10):
        k1 = f(z_rk4)
        k2 = f(z_rk4 + 0.5 * dt * k1)
        k3 = f(z_rk4 + 0.5 * dt * k2)
        k4 = f(z_rk4 + dt * k3)
        z_rk4 = z_rk4 + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

    exact = np.exp(-2.0)
    print(f"Exact={exact:.6f}, Euler(10)={z_euler:.6f}, RK4(10)={z_rk4:.6f}")
    assert np.isclose(z_rk4, exact, atol=1e-5)
    print("Ch12-13 verification passed!")


if __name__ == "__main__":
    main()
