"""ESL Ch 9-10 Lab: CART Gini Reduction & AdaBoost Weight Update."""
import math
import numpy as np


def verify_ch09_10() -> None:
    gini_p = 1.0 - (0.6**2 + 0.4**2)
    gini_l = 1.0 - ((5/6)**2 + (1/6)**2)
    gini_r = 1.0 - (0.25**2 + 0.75**2)
    assert np.isclose(gini_p - (0.6 * gini_l + 0.4 * gini_r), 0.16333, atol=1e-4)

    err = 0.2
    alpha = 0.5 * math.log((1 - err) / err)
    w = np.array([0.2, 0.2, 0.2, 0.2, 0.2])
    correct = np.array([1, 1, 1, 1, -1])
    w_new = w * np.exp(-alpha * correct)
    w_new /= w_new.sum()
    assert np.allclose(w_new, [0.125, 0.125, 0.125, 0.125, 0.5])
    print("[PASS] ESL Ch 9-10: CART Gini & AdaBoost 50/50 reweighting verified")


if __name__ == "__main__":
    verify_ch09_10()
