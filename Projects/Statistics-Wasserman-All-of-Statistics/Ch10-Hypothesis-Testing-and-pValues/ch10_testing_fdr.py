"""Wasserman Ch 10 Lab: Wald Test, LRT (Wilks) & Benjamini-Hochberg FDR."""
import math
import numpy as np


def verify_ch10() -> None:
    # Type 1: Wald & LRT on X=62, n=100
    w = (0.62 - 0.50) / math.sqrt(0.62 * 0.38 / 100.0)
    lrt = 2.0 * (62.0 * math.log(0.62 / 0.5) + 38.0 * math.log(0.38 / 0.5))
    assert w > 1.96 and lrt > 3.841

    # Type 2: BH-FDR
    pvals = np.array([0.002, 0.015, 0.028, 0.045, 0.210])
    m = len(pvals)
    thresholds = (np.arange(1, m + 1) / m) * 0.05
    passed = np.where(pvals <= thresholds)[0]
    k_max = int(passed.max()) + 1
    assert k_max == 3
    print(f"[PASS] Wasserman Ch 10: Wald={w:.3f}, LRT={lrt:.3f}, BH-FDR rejections={k_max}")


if __name__ == "__main__":
    verify_ch10()
