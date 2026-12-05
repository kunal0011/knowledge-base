"""Cover & Thomas Ch 8 Lab: Max-Entropy Gaussian & Closed-Form Gaussian KL."""
import math
import numpy as np


def verify_ch08() -> None:
    h_gauss = 0.5 * math.log(2.0 * math.pi * math.e)
    h_unif = math.log(2.0 * math.sqrt(3.0))
    h_expo = 1.0
    assert h_gauss > h_unif > h_expo

    kl_num = math.log(1.0 / 2.0) + (4.0 + 1.0) / 2.0 - 0.5
    assert np.isclose(kl_num, 2.0 - math.log(2.0))
    print(f"[PASS] Cover Ch 8: h_gauss={h_gauss:.4f} > h_unif={h_unif:.4f} > h_expo={h_expo:.4f}")


if __name__ == "__main__":
    verify_ch08()
