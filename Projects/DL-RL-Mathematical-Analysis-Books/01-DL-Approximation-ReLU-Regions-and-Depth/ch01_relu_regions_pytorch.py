"""Chapter 01 PyTorch Lab: Counting ReLU Linear Regions & Telgarsky Sawtooth Composition."""
import torch
import torch.nn as nn

def sawtooth(x):
    return torch.relu(2.0 * x) - torch.relu(4.0 * x - 2.0)

def verify_sawtooth_and_regions():
    xs = torch.linspace(0.0, 1.0, 2001)
    y = xs
    for k in range(1, 5):
        y = sawtooth(y)
        # Count sign changes of discrete derivative -> number of linear pieces = 2^k
        diffs = torch.diff(y)
        peaks = ((diffs[:-1] > 0) & (diffs[1:] < 0)).sum().item()
        assert peaks == 2 ** (k - 1), f"Expected {2**(k-1)} peaks, got {peaks}"
    print("[PASS] Telgarsky sawtooth composition: 4 compositions produced 8 peaks (16 linear pieces)")

if __name__ == "__main__":
    verify_sawtooth_and_regions()
