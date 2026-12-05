"""Cover & Thomas Ch 4 Lab: Markov Entropy Rate & KL Monotonic Decrease."""
import numpy as np


def verify_ch04() -> None:
    P = np.array([[0.8, 0.2], [0.6, 0.4]])
    pi = np.array([0.75, 0.25])
    assert np.allclose(pi @ P, pi)
    H2 = lambda p: -p * np.log2(p) - (1 - p) * np.log2(1 - p)
    h_rate = pi[0] * H2(0.2) + pi[1] * H2(0.6)
    assert np.isclose(h_rate, 0.78419, atol=1e-4)

    # 2nd Law: D(mu_n || pi) decreases monotonically
    mu = np.array([1.0, 0.0])
    kls = []
    for _ in range(8):
        kl = float(np.sum(mu[mu > 0] * np.log2(mu[mu > 0] / pi[mu > 0])))
        kls.append(kl)
        mu = mu @ P
    assert all(kls[i + 1] <= kls[i] + 1e-12 for i in range(len(kls) - 1))
    print(f"[PASS] Cover Ch 4: Markov Entropy Rate={h_rate:.4f} bits, KL decreases monotonically")


if __name__ == "__main__":
    verify_ch04()
