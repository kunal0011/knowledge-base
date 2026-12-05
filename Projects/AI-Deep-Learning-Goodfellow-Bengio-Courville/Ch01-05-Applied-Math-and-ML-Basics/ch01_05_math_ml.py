"""Goodfellow Ch 1-5 Lab: Conditioning, Optimal GD Step, Pseudoinverse, Log-Sum-Exp."""
import numpy as np


def logsumexp(z: np.ndarray) -> float:
    a = np.max(z)
    return float(a + np.log(np.sum(np.exp(z - a))))


def main() -> None:
    # Numerical 1: Hessian conditioning & optimal gradient step
    H = np.diag([10.0, 1.0])
    cond = np.linalg.cond(H)
    g = np.array([10.0, 1.0])
    eps_star = (g @ g) / (g @ H @ g)
    print(f"cond(H) = {cond:.1f}, eps_star = {eps_star:.5f}")
    assert np.isclose(cond, 10.0) and np.isclose(eps_star, 101.0 / 1001.0)

    # Numerical 2: Pseudoinverse minimum-norm solution
    A = np.array([[1.0, 2.0]])
    b = np.array([5.0])
    x_pinv = np.linalg.pinv(A) @ b
    print(f"x_pinv = {x_pinv.round(4)}")
    assert np.allclose(x_pinv, [1.0, 2.0])

    # Numerical 3: Log-Sum-Exp without overflow
    lse = logsumexp(np.array([1000.0, 1001.0, 999.0]))
    print(f"logsumexp([1000, 1001, 999]) = {lse:.5f}")
    assert np.isclose(lse, 1001.40761, atol=1e-4)
    print("Ch01-05 verification passed!")


if __name__ == "__main__":
    main()
