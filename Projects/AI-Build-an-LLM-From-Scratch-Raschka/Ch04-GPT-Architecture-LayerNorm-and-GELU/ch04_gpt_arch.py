"""Raschka Ch 4 Lab: GPT-2 124M Params, RMSNorm, Top-2 MoE Routing & Aux Loss."""
import numpy as np


def main() -> None:
    # Numerical 1: GPT-2 Small (124M) exact parameter count
    V, C, L, d, d_ff = 50257, 1024, 12, 768, 3072
    total_tied = V * d + C * d + L * (4 * (d * d + d) + (d * d_ff + d_ff) + (d_ff * d + d) + 4 * d) + 2 * d
    assert total_tied == 124439808

    # Numerical 2: MoE Top-2 Routing & Auxiliary Load-Balancing Loss
    P_batch = np.array([[0.60, 0.25, 0.10, 0.05], [0.50, 0.30, 0.15, 0.05]])
    E, k, alpha = 4, 2, 0.01
    top_idx = np.argsort(-P_batch, axis=-1)[:, :k]
    gates = np.take_along_axis(P_batch, top_idx, axis=-1)
    gates = gates / np.sum(gates, axis=-1, keepdims=True)
    assert np.allclose(gates[0], [0.60 / 0.85, 0.25 / 0.85])

    # Top-1 assignment fraction f_i vs uniform minimum
    f = np.bincount(top_idx[:, 0], minlength=E) / len(P_batch)
    P_mean = P_batch.mean(axis=0)
    aux_loss = alpha * E * float(np.sum(f * P_mean))
    aux_uniform = alpha * E * float(np.sum((np.full(E, 1 / E)) ** 2))
    print(f"MoE aux_loss={aux_loss:.4f} > uniform_min={aux_uniform:.4f}")
    assert np.isclose(aux_loss, 0.0220) and np.isclose(aux_uniform, 0.01)

    # Numerical 3: Active vs Total FFN params in 32-layer 8x-MoE
    ffn_per_expert = 3 * 4096 * 14336
    total_ffn_B = (32 * 8 * ffn_per_expert) / 1e9
    active_ffn_B = (32 * 2 * ffn_per_expert) / 1e9
    print(f"MoE FFN: total={total_ffn_B:.2f}B, active={active_ffn_B:.2f}B")
    assert np.isclose(total_ffn_B / active_ffn_B, 4.0)
    print("Ch04 MoE & GPT architecture verification passed!")


if __name__ == "__main__":
    main()
