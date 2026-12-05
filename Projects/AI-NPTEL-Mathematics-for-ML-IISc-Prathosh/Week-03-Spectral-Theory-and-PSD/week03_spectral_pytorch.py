#!/usr/bin/env python3
"""Week 03 PyTorch Lab: Spectral Theorem & PSD Verification."""
import torch


def run_tests() -> None:
    A = torch.tensor([[2.0, 1.0], [1.0, 2.0]], dtype=torch.float64)
    evals, evecs = torch.linalg.eigh(A)
    assert torch.allclose(evals, torch.tensor([1.0, 3.0], dtype=torch.float64), atol=1e-9)
    assert torch.allclose(evecs @ torch.diag(evals) @ evecs.T, A, atol=1e-9)
    print("Math Week 03 Spectral Theory PyTorch Lab: ALL PASSED!")


if __name__ == "__main__":
    run_tests()
