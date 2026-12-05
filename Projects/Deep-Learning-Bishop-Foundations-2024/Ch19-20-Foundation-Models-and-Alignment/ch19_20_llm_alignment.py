"""Bishop & Bishop (2024) Ch 19-20 Lab: LoRA Parameter Ratio, DPO Loss, GRPO Advantages."""
import numpy as np


def sigmoid(z: float) -> float:
    return float(1.0 / (1.0 + np.exp(-z)))


def main() -> None:
    # Numerical 1: LoRA parameter savings
    d, r = 4096, 16
    full_params = d * d
    lora_params = 2 * r * d
    ratio = lora_params / full_params
    print(f"LoRA params = {lora_params} / {full_params} ({ratio*100:.5f}%)")
    assert lora_params == 131072 and np.isclose(ratio, 1.0 / 128.0)

    # Numerical 2: DPO Loss
    beta = 0.1
    logp_w_pol, logp_w_ref = -1.2, -2.0
    logp_l_pol, logp_l_ref = -2.5, -1.5
    margin = beta * ((logp_w_pol - logp_w_ref) - (logp_l_pol - logp_l_ref))
    dpo_loss = -np.log(sigmoid(margin))
    print(f"DPO margin = {margin:.4f}, loss = {dpo_loss:.5f}")
    assert np.isclose(margin, 0.18) and np.isclose(dpo_loss, 0.60719, atol=1e-4)

    # Numerical 3: GRPO group relative advantage
    rewards = np.array([1.0, 0.0, 1.0, 0.0])
    adv = (rewards - rewards.mean()) / rewards.std()
    print(f"GRPO advantages = {adv}")
    assert np.allclose(adv, [1.0, -1.0, 1.0, -1.0])
    print("Ch19-20 verification passed!")


if __name__ == "__main__":
    main()
