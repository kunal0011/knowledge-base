"""Raschka Ch 9 Lab: Gemma 3 5:1 SWA KV-Cache Savings, Fine-Grained MoE Combos, QK-Norm."""
import math
import numpy as np


def main() -> None:
    # Numerical 1: Gemma 3 5:1 SWA vs All-Global KV-cache at 64k context
    L_global, L_local = 5, 25
    T, W = 65536, 1024
    all_global = (L_global + L_local) * T
    gemma3_slots = L_global * T + L_local * W
    savings = all_global / gemma3_slots
    print(f"Gemma 3 (5:1 SWA) KV-cache reduction at 64k = {savings:.3f}x")
    assert np.isclose(savings, 5.5652, atol=1e-3)

    # Numerical 2: Coarse vs Fine-Grained MoE combinations
    c_mixtral = math.comb(8, 2)
    c_deepseek = math.comb(256, 8)
    print(f"MoE combinations: Mixtral={c_mixtral}, DeepSeek-V3={c_deepseek:.3e}")
    assert c_mixtral == 28 and c_deepseek > 1e14

    # Numerical 3: QK-Norm bounds dot-product std when Q/K magnitudes drift
    rng = np.random.default_rng(7)
    q = 3.0 * rng.normal(size=(500, 64))
    k = 3.0 * rng.normal(size=(500, 64))
    raw_std = np.std(np.sum(q * k, axis=-1) / np.sqrt(64))
    q_norm = q / np.sqrt(np.mean(q**2, axis=-1, keepdims=True))
    k_norm = k / np.sqrt(np.mean(k**2, axis=-1, keepdims=True))
    qknorm_std = np.std(np.sum(q_norm * k_norm, axis=-1) / np.sqrt(64))
    print(f"Attention logit std: raw={raw_std:.2f} -> QK-Norm={qknorm_std:.2f}")
    assert raw_std > 7.0 and 0.8 < qknorm_std < 1.2
    print("Ch09 Open-Weight Architectures verification passed!")


if __name__ == "__main__":
    main()
