#!/usr/bin/env python3
"""Week 04 PyTorch Lab: SVD, Eckart-Young Low-Rank Error & Pseudoinverse."""
import math
import torch


def run_tests() -> None:
    torch.manual_seed(0)
    U, _ = torch.linalg.qr(torch.randn(4, 4, dtype=torch.float64))
    V, _ = torch.linalg.qr(torch.randn(4, 4, dtype=torch.float64))
    S = torch.tensor([10.0, 4.0, 3.0, 0.0], dtype=torch.float64)
    A = U @ torch.diag(S) @ V.T
    A_rank1 = S[0] * torch.outer(U[:, 0], V[:, 0])
    frob_err = torch.linalg.norm(A - A_rank1, ord="fro").item()
    spec_err = torch.linalg.norm(A - A_rank1, ord=2).item()
    assert math.isclose(frob_err, 5.0, abs_tol=1e-9)
    assert math.isclose(spec_err, 4.0, abs_tol=1e-9)
    print("Math Week 04 SVD & Eckart-Young PyTorch Lab: ALL PASSED!")


if __name__ == "__main__":
    run_tests()
