"""Boyd Ch 6 Lab: L1/L2/Linf Outlier Sensitivity & Soft Thresholding."""
import numpy as np


def verify_ch06() -> None:
    b = np.array([1.0, 2.0, 3.0, 4.0, 100.0])
    assert np.isclose(np.mean(b), 22.0)
    assert np.isclose(np.median(b), 3.0)
    assert np.isclose(0.5 * (b.min() + b.max()), 50.5)

    def soft_thresh(a: float, lam: float) -> float:
        return float(np.sign(a) * max(abs(a) - lam, 0.0))

    assert np.isclose(soft_thresh(5.0, 2.0), 3.0)
    assert np.isclose(soft_thresh(5.0, 7.0), 0.0)
    print("[PASS] Boyd Ch 6: Norm Approximation & Soft Thresholding verified")


if __name__ == "__main__":
    verify_ch06()
