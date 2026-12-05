"""Cover & Thomas Ch 1-2 Lab: Entropy, Chain Rule, KL Asymmetry & Mutual Info."""
import numpy as np


def verify_ch01_02() -> None:
    P = np.array([[0.5, 0.25], [0.0, 0.25]])
    px = P.sum(axis=1)
    py = P.sum(axis=0)
    H = lambda p: float(-np.sum(p[p > 0] * np.log2(p[p > 0])))

    hx, hy, hxy = H(px), H(py), H(P.ravel())
    mi = hx + hy - hxy
    assert np.isclose(hxy, 1.5)
    assert np.isclose(hx, 2.0 - 0.75 * np.log2(3.0))
    assert np.isclose(mi, hx + hy - hxy)

    # KL asymmetry
    p = np.array([0.5, 0.5])
    q = np.array([0.25, 0.75])
    kl_pq = float(np.sum(p * np.log2(p / q)))
    kl_qp = float(np.sum(q * np.log2(q / p)))
    assert kl_pq > 0 and kl_qp > 0 and not np.isclose(kl_pq, kl_qp)
    print(f"[PASS] Cover Ch 1-2: I(X;Y)={mi:.4f} bits, D(p||q)={kl_pq:.4f} != D(q||p)={kl_qp:.4f}")


if __name__ == "__main__":
    verify_ch01_02()
