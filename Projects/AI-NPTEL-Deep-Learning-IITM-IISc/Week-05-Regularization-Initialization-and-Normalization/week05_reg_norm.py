"""NPTEL DL Week 05 Lab: He Init Variance Preservation & BatchNorm."""
import numpy as np


def main() -> None:
    # Q1: He init std for n_in = 200
    assert np.isclose(np.sqrt(2.0 / 200.0), 0.1)

    # Q2: BatchNorm
    x = np.array([2.0, 4.0, 6.0, 8.0])
    y = 2.0 * (x - x.mean()) / np.sqrt(x.var()) + 1.0
    assert np.isclose(y[-1], 3.68328, atol=1e-4)

    # Verify He init preserves variance across 10 ReLU layers
    rng = np.random.default_rng(0)
    h = rng.normal(size=(512, 200))
    for _ in range(10):
        W = rng.normal(scale=np.sqrt(2.0 / 200.0), size=(200, 200))
        h = np.maximum(0.0, h @ W)
    print(f"After 10 ReLU layers with He init, var = {np.var(h):.3f}")
    assert 0.2 < np.var(h) < 2.0
    print("Week 05 verification passed!")


if __name__ == "__main__":
    main()
