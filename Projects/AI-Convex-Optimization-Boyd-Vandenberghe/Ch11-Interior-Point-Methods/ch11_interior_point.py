"""Boyd Ch 11 Lab: Log-Barrier Central Path & Duality Gap m/t."""
import numpy as np


def verify_ch11() -> None:
    # Type 1: Barrier Newton on min x s.t. x >= 2
    for t in [1.0, 10.0, 100.0, 1000.0]:
        x = 5.0
        for _ in range(25):
            g = t - 1.0 / (x - 2.0)
            h = 1.0 / ((x - 2.0) ** 2)
            step = -g / h
            # Backtrack to stay strictly feasible x > 2
            alpha = 1.0
            while x + alpha * step <= 2.0:
                alpha *= 0.5
            x += alpha * step
        assert np.isclose(x, 2.0 + 1.0 / t, atol=1e-8)
    print("[PASS] Boyd Ch 11: Log-Barrier Central Path x*(t) = 2 + 1/t verified")


if __name__ == "__main__":
    verify_ch11()
