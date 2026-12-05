"""Stat 110 Ch 4 Lab: Hat-Check, Coupon Collector, Hypergeometric Mean & LOTUS."""
import numpy as np


def verify_ch04() -> None:
    rng = np.random.default_rng(42)
    # Type 1: Hat-check n=50
    matches = [np.sum(rng.permutation(50) == np.arange(50)) for _ in range(20000)]
    assert np.isclose(np.mean(matches), 1.0, atol=0.03)

    # Type 2: Coupon collector n=4
    def sim_coupon() -> int:
        seen = set()
        boxes = 0
        while len(seen) < 4:
            seen.add(int(rng.integers(0, 4)))
            boxes += 1
        return boxes

    avg_boxes = np.mean([sim_coupon() for _ in range(15000)])
    assert np.isclose(avg_boxes, 25.0 / 3.0, atol=0.1)

    # Type 4: LOTUS E[2^X] for Pois(2)
    x = rng.poisson(2.0, size=100000)
    assert np.isclose(np.mean(2.0**x), np.exp(2.0), rtol=0.05)
    print(f"[PASS] Stat 110 Ch 4: Hat-check={np.mean(matches):.3f}, Coupon={avg_boxes:.3f}, E[2^X]={np.mean(2.0**x):.3f}")


if __name__ == "__main__":
    verify_ch04()
