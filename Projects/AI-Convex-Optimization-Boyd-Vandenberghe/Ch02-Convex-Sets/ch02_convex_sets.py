"""Boyd Ch 2 Lab: Separating Hyperplane & PSD Cone Convexity."""
import numpy as np


def verify_ch02() -> None:
    # Type 1: Separating hyperplane 0.6*x1 + 0.8*x2 = 3
    a = np.array([0.6, 0.8])
    d = np.array([3.0, 4.0])
    assert a @ d > 3.0
    rng = np.random.default_rng(20)
    pts = rng.normal(size=(1000, 2))
    pts = pts / np.linalg.norm(pts, axis=1, keepdims=True) * rng.uniform(0, 1, size=(1000, 1))
    assert np.all(pts @ a <= 1.0 + 1e-12)

    # PSD cone closed under nonnegative combinations
    A = np.array([[2.0, 1.0], [1.0, 2.0]])
    B = np.array([[4.0, -1.0], [-1.0, 1.0]])
    C = 0.3 * A + 1.7 * B
    assert np.all(np.linalg.eigvalsh(C) >= 0)
    print("[PASS] Boyd Ch 2: Separating Hyperplane & PSD Cone verified")


if __name__ == "__main__":
    verify_ch02()
