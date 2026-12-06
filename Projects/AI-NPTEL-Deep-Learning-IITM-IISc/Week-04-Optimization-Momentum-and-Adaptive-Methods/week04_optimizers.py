"""NPTEL DL Week 04 Lab: Momentum vs Nesterov NAG vs Adam on Ill-Conditioned Quadratic."""
import numpy as np


def main() -> None:
    # Q1 check
    v1 = 0.9 * 2.0 + 0.1 * 4.0
    w2 = 5.0 - v1
    assert np.isclose(w2, 2.8)

    # Compare GD vs Momentum on f(x, y) = 0.5 * (20 x^2 + y^2)
    def grad(p):
        return np.array([20.0 * p[0], p[1]])

    p_gd = np.array([1.0, 5.0])
    p_mom = np.array([1.0, 5.0])
    v = np.zeros(2)
    lr = 0.05
    for _ in range(40):
        p_gd = p_gd - lr * grad(p_gd)
        v = 0.8 * v + lr * grad(p_mom)
        p_mom = p_mom - v
    loss_gd = 0.5 * (20 * p_gd[0] ** 2 + p_gd[1] ** 2)
    loss_mom = 0.5 * (20 * p_mom[0] ** 2 + p_mom[1] ** 2)
    print(f"After 40 steps: GD loss={loss_gd:.4f}, Momentum loss={loss_mom:.6f}")
    assert loss_mom < loss_gd
    print("Week 04 Optimizers verification passed!")


if __name__ == "__main__":
    main()
