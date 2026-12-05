"""Boyd Ch 9 Lab: GD vs Newton Conditioning & Quadratic Convergence."""
import numpy as np


def verify_ch09() -> None:
    # Type 1: Ill-conditioned quadratic kappa=100
    H = np.diag([1.0, 100.0])
    x0 = np.array([10.0, 1.0])
    x_nt = x0 - np.linalg.solve(H, H @ x0)
    assert np.allclose(x_nt, [0.0, 0.0])

    # Type 2: Non-quadratic Newton convergence in 4 steps
    x = 0.0
    for k in range(5):
        g = np.exp(x) - 2.0 * np.exp(-2.0 * x)
        h = np.exp(x) + 4.0 * np.exp(-2.0 * x)
        x -= g / h
        if k == 0:
            assert np.isclose(x, 0.2)
    assert np.isclose(x, np.log(2.0) / 3.0, atol=1e-12)
    print(f"[PASS] Boyd Ch 9: Newton converged to {x:.8f} in 5 steps")


if __name__ == "__main__":
    verify_ch09()
