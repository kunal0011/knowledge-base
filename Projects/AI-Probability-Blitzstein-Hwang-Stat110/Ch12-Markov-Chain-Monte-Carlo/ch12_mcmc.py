"""Stat 110 Ch 12 Lab: Metropolis-Hastings & 2D Gibbs Sampler."""
import numpy as np


def verify_ch12() -> None:
    rng = np.random.default_rng(12)
    # Type 1: Metropolis-Hastings for N(0, 1)
    x = 0.0
    samples = []
    for _ in range(40000):
        y = x + rng.normal(0.0, 1.0)
        if rng.uniform() < min(1.0, np.exp(-0.5 * (y**2 - x**2))):
            x = y
        samples.append(x)
    samples_arr = np.array(samples[5000:])
    assert np.isclose(np.mean(samples_arr), 0.0, atol=0.05)
    assert np.isclose(np.var(samples_arr), 1.0, atol=0.08)

    # Type 2: Gibbs sampler for bivariate normal rho=0.6
    rho = 0.6
    sd = np.sqrt(1.0 - rho**2)
    gx, gy = 0.0, 0.0
    xs, ys = [], []
    for _ in range(30000):
        gx = rng.normal(rho * gy, sd)
        gy = rng.normal(rho * gx, sd)
        xs.append(gx)
        ys.append(gy)
    assert np.isclose(np.corrcoef(xs[2000:], ys[2000:])[0, 1], 0.6, atol=0.03)
    print("[PASS] Stat 110 Ch 12: Metropolis-Hastings & Gibbs Sampling verified")


if __name__ == "__main__":
    verify_ch12()
