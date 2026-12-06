"""NPTEL DL Week 10 Lab: Scaled Dot-Product Attention & Sinusoidal PE."""
import numpy as np


def main() -> None:
    dk = 16
    q = np.zeros(dk)
    q[0] = 4.0
    K = np.zeros((2, dk))
    K[0, 0] = 1.0
    K[1, 1] = 1.0
    V = np.array([[10.0, 0.0], [0.0, 20.0]])
    scores = (q @ K.T) / np.sqrt(dk)
    w = np.exp(scores - np.max(scores))
    w /= w.sum()
    out = w @ V
    print(f"Attention weights={w.round(5)}, output={out.round(4)}")
    assert np.allclose(out, [7.3106, 5.3788], atol=1e-4)
    print("Week 10 Transformers verification passed!")


if __name__ == "__main__":
    main()
