#!/usr/bin/env python3
"""Week 01 PyTorch Lab: Rank-Nullity & 4 Fundamental Subspaces."""
import torch


def run_tests() -> None:
    A = torch.tensor([[1.0, 2.0, 3.0], [2.0, 4.0, 6.0]], dtype=torch.float64)
    rank = int(torch.linalg.matrix_rank(A).item())
    assert rank == 1
    U, S, Vh = torch.linalg.svd(A, full_matrices=True)
    null_basis = Vh[rank:]  # 2 vectors in R^3
    assert null_basis.shape == (2, 3)
    assert torch.allclose(A @ null_basis.T, torch.zeros(2, 2, dtype=torch.float64), atol=1e-9)
    print("Math Week 01 Subspaces PyTorch Lab: ALL PASSED!")


if __name__ == "__main__":
    run_tests()
