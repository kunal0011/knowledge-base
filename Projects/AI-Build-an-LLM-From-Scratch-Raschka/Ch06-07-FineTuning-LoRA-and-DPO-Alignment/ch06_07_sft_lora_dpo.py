"""Raschka Ch 6-7 Lab: Prompt-Masked SFT Loss, LoRA Merging, and DPO Loss/Gradient."""
import numpy as np


def sigmoid(z: float) -> float:
    return float(1.0 / (1.0 + np.exp(-z)))


def main() -> None:
    # Numerical 1: Prompt-Masked SFT Loss
    probs = np.array([0.20, 0.10, 0.50, 0.80])
    is_response = np.array([False, False, True, True])
    sft_loss = float(-np.mean(np.log(probs[is_response])))
    print(f"Prompt-masked SFT loss = {sft_loss:.5f}")
    assert np.isclose(sft_loss, 0.458145, atol=1e-4)

    # Numerical 2: LoRA Adapter Merging Equivalence
    W0 = np.eye(2)
    B = np.array([[0.5], [-0.5]])
    A = np.array([[0.2, 0.4]])
    alpha, r = 2.0, 1.0
    x = np.array([1.0, 2.0])

    h_unmerged = W0 @ x + (alpha / r) * (B @ (A @ x))
    W_merged = W0 + (alpha / r) * (B @ A)
    h_merged = W_merged @ x
    print(f"h_unmerged={h_unmerged}, h_merged={h_merged}")
    assert np.allclose(h_unmerged, h_merged) and np.allclose(h_merged, [2.0, 1.0])

    # Numerical 3: DPO Implicit Reward Margin & Weighting Factor sigma(r_l - r_w)
    beta = 0.1
    r_w = beta * (-1.2 - (-2.0))
    r_l = beta * (-2.5 - (-1.5))
    dpo_loss = -np.log(sigmoid(r_w - r_l))
    grad_weight = sigmoid(r_l - r_w)  # sigma(-u)
    print(f"DPO loss={dpo_loss:.5f}, misranking weight sigma(r_l-r_w)={grad_weight:.5f}")
    assert np.isclose(grad_weight, 1.0 - sigmoid(r_w - r_l))
    print("Ch06-07 verification passed!")


if __name__ == "__main__":
    main()
