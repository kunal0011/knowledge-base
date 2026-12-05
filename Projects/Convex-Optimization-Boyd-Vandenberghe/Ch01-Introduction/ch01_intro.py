"""Boyd Ch 1 Lab: Least Squares vs Non-Convex Local Traps."""
import numpy as np


def verify_ch01() -> None:
    # Convex quadratic always converges to the unique global min from any start
    def grad(x: float) -> float:
        return 2.0 * (x - 3.0)

    for x0 in [-50.0, 0.0, 100.0]:
        x = x0
        for _ in range(100):
            x -= 0.1 * grad(x)
        assert np.isclose(x, 3.0)
    print("[PASS] Boyd Ch 1: Global convergence of convex quadratic verified")


if __name__ == "__main__":
    verify_ch01()
