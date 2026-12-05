"""Bishop & Bishop (2024) Ch 5-8 Lab: Backprop, Finite-Diff Check, Adam, LayerNorm."""
import numpy as np


def main() -> None:
    # Numerical 1: 1-2-1 ReLU MLP Backprop + Finite Difference Verification
    x, t = 2.0, 5.0
    W1 = np.array([[1.0], [-0.5]])
    b1 = np.array([0.0, 1.5])
    W2 = np.array([[2.0, -1.0]])
    b2 = 0.5

    def forward_loss(w1, bb1, w2, bb2):
        a1 = (w1[:, 0] * x) + bb1
        z1 = np.maximum(0.0, a1)
        y = float((w2 @ z1)[0] + bb2)
        return 0.5 * (y - t) ** 2, a1, z1, y

    E, a1, z1, y = forward_loss(W1, b1, W2, b2)
    delta2 = y - t
    gW2 = delta2 * z1[None, :]
    delta1 = (W2.T[:, 0] * delta2) * (a1 > 0)
    gW1 = delta1[:, None] * x

    # Finite difference check on W1[0, 0]
    eps = 1e-6
    W1_p = W1.copy()
    W1_p[0, 0] += eps
    W1_m = W1.copy()
    W1_m[0, 0] -= eps
    fd = (forward_loss(W1_p, b1, W2, b2)[0] - forward_loss(W1_m, b1, W2, b2)[0]) / (2 * eps)
    print(f"Analytic gW1 = {gW1.ravel()}, FD gW1[0] = {fd:.6f}")
    assert np.allclose(gW1.ravel(), [-4.0, 2.0])
    assert np.isclose(gW1[0, 0], fd, atol=1e-5)

    # Numerical 2: Adam step 1
    g1, lr, b_1, b_2 = 2.0, 0.1, 0.9, 0.999
    m1 = (1 - b_1) * g1
    v1 = (1 - b_2) * (g1**2)
    dw = -lr * (m1 / (1 - b_1)) / (np.sqrt(v1 / (1 - b_2)) + 1e-8)
    print(f"Adam step 1 dw = {dw:.6f}")
    assert np.isclose(dw, -0.1, atol=1e-6)

    # Numerical 3: LayerNorm
    vec = np.array([2.0, 4.0, 6.0])
    ln = (vec - vec.mean()) / np.sqrt(vec.var())
    print(f"LayerNorm = {ln.round(4)}")
    assert np.isclose(ln.mean(), 0.0) and np.isclose(ln.var(), 1.0)
    print("Ch05-08 verification passed!")


if __name__ == "__main__":
    main()
