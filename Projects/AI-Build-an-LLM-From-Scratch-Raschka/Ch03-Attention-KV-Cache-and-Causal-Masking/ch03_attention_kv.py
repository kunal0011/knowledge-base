"""Raschka Ch 3 Lab: MHA/GQA/MQA/MLA KV-Cache, MLA Absorption, & Linear Attention."""
import numpy as np


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    xs = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(xs)
    return e / np.sum(e, axis=axis, keepdims=True)


def main() -> None:
    # Numerical 1: KV-Cache sizes (MiB) across MHA, GQA-8, MQA, MLA
    L, Hq, dh, T, b = 32, 32, 128, 4096, 2
    mha_mib = (2 * L * Hq * dh * T * b) / (1024**2)
    gqa_mib = (2 * L * 8 * dh * T * b) / (1024**2)
    mqa_mib = (2 * L * 1 * dh * T * b) / (1024**2)
    mla_mib = (L * (512 + 64) * T * b) / (1024**2)
    print(f"KV-Cache MiB -> MHA:{mha_mib:.0f}, GQA-8:{gqa_mib:.0f}, MQA:{mqa_mib:.0f}, MLA:{mla_mib:.0f}")
    assert np.isclose(mha_mib, 2048.0) and np.isclose(gqa_mib, 512.0) and np.isclose(mla_mib, 144.0)

    # Numerical 2: MLA Matrix Absorption equivalence
    rng = np.random.default_rng(12)
    q = rng.normal(size=(1, 8))
    c_kv = rng.normal(size=(5, 4))  # 5 tokens, compressed dim d_c=4
    W_uk = rng.normal(size=(4, 8))
    scores_unabsorbed = q @ (c_kv @ W_uk).T
    scores_absorbed = (q @ W_uk.T) @ c_kv.T
    assert np.allclose(scores_unabsorbed, scores_absorbed)

    # Numerical 3: Linear attention associativity (phi(Q) @ phi(K).T) @ V == phi(Q) @ (phi(K).T @ V)
    Q_phi = np.abs(rng.normal(size=(6, 4)))
    K_phi = np.abs(rng.normal(size=(6, 4)))
    V = rng.normal(size=(6, 4))
    quad_out = (Q_phi @ K_phi.T) @ V
    lin_out = Q_phi @ (K_phi.T @ V)
    assert np.allclose(quad_out, lin_out)
    print("Ch03 all attention variants verified!")


if __name__ == "__main__":
    main()
