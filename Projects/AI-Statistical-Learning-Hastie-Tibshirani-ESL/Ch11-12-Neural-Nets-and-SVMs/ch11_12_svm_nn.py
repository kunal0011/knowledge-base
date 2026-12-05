"""ESL Ch 11-12 Lab: Hinge Loss & RBF Kernel SVM Prediction."""
import numpy as np


def verify_ch11_12() -> None:
    xs = np.array([0.0, 0.8, 2.0])
    ys = np.array([-1.0, 1.0, 1.0])
    fx = 2.0 * xs - 1.0
    hinge = np.maximum(0.0, 1.0 - ys * fx).sum()
    total = hinge + 0.5 * 0.5 * (2.0**2)
    assert np.isclose(total, 1.4)

    f_rbf = -np.exp(-(0.2**2)) + np.exp(-(0.8**2))
    assert f_rbf < 0
    print(f"[PASS] ESL Ch 11-12: Hinge+L2={total:.2f}, RBF f(0.2)={f_rbf:.4f}")


if __name__ == "__main__":
    verify_ch11_12()
