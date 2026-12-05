"""Wasserman Ch 7-8 Lab: DKW Confidence Band & Bootstrap Standard Error."""
import math
import numpy as np


def verify_ch07_08() -> None:
    eps = math.sqrt(math.log(40.0) / 2000.0)
    assert np.isclose(eps, 0.042946, atol=1e-4)

    rng = np.random.default_rng(78)
    data = rng.exponential(2.0, size=200)
    boot_medians = np.median(rng.choice(data, size=(2000, len(data)), replace=True), axis=1)
    se_boot = np.std(boot_medians, ddof=1)
    ci_pct = np.percentile(boot_medians, [2.5, 97.5])
    assert ci_pct[0] < np.median(data) < ci_pct[1]
    print(f"[PASS] Wasserman Ch 7-8: DKW eps={eps:.4f}, Boot SE={se_boot:.4f}, 95% CI={np.round(ci_pct, 3)}")


if __name__ == "__main__":
    verify_ch07_08()
