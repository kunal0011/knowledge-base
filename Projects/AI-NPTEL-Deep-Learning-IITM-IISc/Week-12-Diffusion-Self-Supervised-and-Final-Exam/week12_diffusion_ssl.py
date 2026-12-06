"""NPTEL DL Week 12 Lab: DDPM Noise Schedule & InfoNCE Contrastive Loss."""
import numpy as np


def main() -> None:
    alpha_bar_2 = (1.0 - 0.2) * (1.0 - 0.25)
    assert np.isclose(alpha_bar_2, 0.60)

    logits = np.array([0.8, 0.2]) / 0.5
    loss = -logits[0] + np.log(np.sum(np.exp(logits)))
    print(f"alpha_bar_2={alpha_bar_2:.2f}, InfoNCE loss={loss:.5f}")
    assert np.isclose(loss, 0.26328, atol=1e-4)
    print("Week 12 Diffusion & SSL verification passed!")


if __name__ == "__main__":
    main()
