"""Boyd Ch 3 Lab: Hessian Convexity, Log-Sum-Exp & Fenchel Conjugate."""
import numpy as np


def verify_ch03() -> None:
    H_f = np.array([[2.0, 2.0], [2.0, 10.0]])
    H_g = np.array([[0.0, 1.0], [1.0, 0.0]])
    assert np.all(np.linalg.eigvalsh(H_f) > 0)
    assert np.linalg.eigvalsh(H_g).min() < 0

    # Fenchel conjugate of negative entropy on simplex == log-sum-exp
    y = np.array([1.2, -0.5, 2.3])
    p_star = np.exp(y) / np.sum(np.exp(y))
    f_star = float(y @ p_star - np.sum(p_star * np.log(p_star)))
    lse = float(np.log(np.sum(np.exp(y))))
    assert np.isclose(f_star, lse)
    print("[PASS] Boyd Ch 3: Hessian Convexity & Entropy-LSE Conjugate verified")


if __name__ == "__main__":
    verify_ch03()
