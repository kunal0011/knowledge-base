"""ESL Ch 5-6 Lab: Truncated Cubic Splines & Local Linear Boundary Bias."""
import numpy as np


def verify_ch05_06() -> None:
    xs = np.array([0.0, 1.0, 2.0])
    ys = np.array([0.0, 1.0, 2.0])
    w = np.array([1.0, 0.6, 0.1])
    nw_0 = float(np.sum(w * ys) / np.sum(w))
    X_loc = np.column_stack([np.ones_like(xs), xs])
    W = np.diag(w)
    beta_loc = np.linalg.solve(X_loc.T @ W @ X_loc, X_loc.T @ W @ ys)
    assert nw_0 > 0.4 and np.isclose(beta_loc[0], 0.0)
    print(f"[PASS] ESL Ch 5-6: NW(0)={nw_0:.4f} (biased) vs LocalLinear(0)={beta_loc[0]:.4f}")


if __name__ == "__main__":
    verify_ch05_06()
