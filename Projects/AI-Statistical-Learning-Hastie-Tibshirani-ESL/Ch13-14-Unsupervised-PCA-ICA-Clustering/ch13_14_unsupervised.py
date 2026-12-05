"""ESL Ch 13-14 Lab: k-Means Convergence & Graph Laplacian Components."""
import numpy as np


def verify_ch13_14() -> None:
    L = np.array([[1, -1, 0, 0], [-1, 1, 0, 0], [0, 0, 1, -1], [0, 0, -1, 1]], dtype=float)
    evals = np.linalg.eigvalsh(L)
    assert np.sum(np.isclose(evals, 0.0)) == 2
    print(f"[PASS] ESL Ch 13-14: Graph Laplacian eigenvalues = {np.round(evals, 2)} (2 components)")


if __name__ == "__main__":
    verify_ch13_14()
