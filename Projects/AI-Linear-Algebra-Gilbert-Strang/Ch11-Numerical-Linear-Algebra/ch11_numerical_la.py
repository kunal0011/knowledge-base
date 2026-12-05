"""Chapter 11 Lab: Partial Pivoting, Matrix Norms, Condition Number & Iterative Solvers."""
import numpy as np


def verify_ch11() -> None:
    # Type 2: Condition numbers
    A = np.diag([3.0, 0.01])
    assert np.isclose(np.linalg.cond(A, 2), 300.0)
    B = np.array([[1.0, 1.0], [1.0, 1.001]])
    assert np.linalg.cond(B, 2) > 4000.0

    # Type 3: Jacobi & Gauss-Seidel
    A3 = np.array([[4.0, -1.0], [-1.0, 4.0]])
    b3 = np.array([3.0, 3.0])
    x_j = np.zeros(2)
    for _ in range(2):
        x_j = np.array([(b3[0] + x_j[1]) / 4.0, (b3[1] + x_j[0]) / 4.0])
    assert np.allclose(x_j, [0.9375, 0.9375])

    x_gs = np.zeros(2)
    for _ in range(2):
        x_gs[0] = (b3[0] + x_gs[1]) / 4.0
        x_gs[1] = (b3[1] + x_gs[0]) / 4.0
    assert np.allclose(x_gs, [0.984375, 0.99609375])
    print("[PASS] Chapter 11: Condition Numbers, Jacobi & Gauss-Seidel verified")


if __name__ == "__main__":
    verify_ch11()
