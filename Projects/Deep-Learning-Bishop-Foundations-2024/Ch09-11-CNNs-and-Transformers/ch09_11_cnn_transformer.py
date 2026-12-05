"""Bishop & Bishop (2024) Ch 9-11 Lab: Conv2D dimensions, Scaled Dot-Product Attention."""
import numpy as np


def softmax_rows(X: np.ndarray) -> np.ndarray:
    X_s = X - np.max(X, axis=-1, keepdims=True)
    e = np.exp(X_s)
    return e / np.sum(e, axis=-1, keepdims=True)


def main() -> None:
    # Numerical 1: Conv2D geometry
    H_in, K, P, S, C_in, C_out = 32, 5, 2, 1, 3, 16
    H_out = (H_in + 2 * P - K) // S + 1
    params = (K * K * C_in + 1) * C_out
    print(f"Conv2D H_out = {H_out}, params = {params}")
    assert H_out == 32 and params == 1216

    # Numerical 2: Scaled Dot-Product Attention
    Q = np.array([[2.0, 0, 0, 0], [0, 2.0, 0, 0]])
    K_mat = np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0]])
    V = np.array([[10.0, 0.0], [0.0, 20.0]])
    dk = Q.shape[-1]
    scores = (Q @ K_mat.T) / np.sqrt(dk)
    attn = softmax_rows(scores)
    out = attn @ V
    print(f"Attention weights:\n{attn.round(5)}\nOutput:\n{out.round(4)}")
    assert np.allclose(out[0], [7.3106, 5.3788], atol=1e-4)

    # Numerical 3: Causal Mask
    mask = np.triu(np.full((2, 2), -1e9), k=1)
    causal_attn = softmax_rows(scores + mask)
    causal_out = causal_attn @ V
    assert np.allclose(causal_out[0], [10.0, 0.0])
    print("Ch09-11 verification passed!")


if __name__ == "__main__":
    main()
