"""Boyd Ch 10 Lab: KKT Newton System for Equality-Constrained Minimization."""
import numpy as np


def verify_ch10() -> None:
    H = np.diag([1.0, 2.0])
    A = np.array([[1.0, 1.0]])
    g0 = np.array([-1.0, -2.0])
    KKT = np.block([[H, A.T], [A, np.zeros((1, 1))]])
    rhs = np.concatenate([-g0, [0.0]])
    sol = np.linalg.solve(KKT, rhs)
    v, w = sol[:2], sol[2]
    x_star = np.array([3.0, 0.0]) + v
    assert np.allclose(x_star, [8.0 / 3.0, 1.0 / 3.0])
    assert np.isclose(w, 4.0 / 3.0)
    print(f"[PASS] Boyd Ch 10: KKT Newton System solved in 1 step x*={np.round(x_star, 4)}")


if __name__ == "__main__":
    verify_ch10()
