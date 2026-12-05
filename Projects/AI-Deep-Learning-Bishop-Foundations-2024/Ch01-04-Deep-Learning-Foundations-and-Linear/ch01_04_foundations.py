"""Bishop & Bishop (2024) Ch 1-4 Lab: Gaussian MLE, Softmax Cross-Entropy, MAP."""
import numpy as np


def stable_softmax(a: np.ndarray) -> np.ndarray:
    a_shift = a - np.max(a)
    exps = np.exp(a_shift)
    return exps / np.sum(exps)


def main() -> None:
    # Numerical 1: Gaussian MLE
    Phi = np.array([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]])
    t = np.array([1.1, 2.9, 5.0])
    w_mle = np.linalg.solve(Phi.T @ Phi, Phi.T @ t)
    resid = t - Phi @ w_mle
    sigma2_mle = np.mean(resid**2)
    print(f"w_mle = {w_mle.round(4)}, sigma2_mle = {sigma2_mle:.5f}")
    assert np.allclose(w_mle, [1.05, 1.95])
    assert np.isclose(sigma2_mle, 0.005)

    # Numerical 2: Softmax & Cross-Entropy
    a = np.array([2.0, 1.0, 0.1])
    t_oh = np.array([1.0, 0.0, 0.0])
    y = stable_softmax(a)
    ce = -np.sum(t_oh * np.log(y))
    grad_a = y - t_oh
    print(f"y = {y.round(5)}, ce = {ce:.5f}, grad_a = {grad_a.round(5)}")
    assert np.isclose(np.sum(grad_a), 0.0)

    # Numerical 3: MAP Weight Decay
    lam = 0.5
    w_map = np.linalg.solve(Phi.T @ Phi + lam * np.eye(2), Phi.T @ t)
    print(f"w_map (lambda=0.5) = {w_map.round(4)}")
    assert np.linalg.norm(w_map) < np.linalg.norm(w_mle)
    print("Ch01-04 verification passed!")


if __name__ == "__main__":
    main()
