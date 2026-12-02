#!/usr/bin/env python3
"""Week 06 PyTorch Lab: Linear Autoencoder vs. PCA Subspace Equivalence."""
import torch
import torch.nn as nn


def run_tests() -> None:
    torch.manual_seed(0)
    X = torch.randn(100, 4, dtype=torch.float64) @ torch.diag(torch.tensor([3.0, 2.0, 1.0, 0.1], dtype=torch.float64))
    X = X - X.mean(dim=0, keepdim=True)
    # PCA via SVD
    _, _, Vt = torch.linalg.svd(X, full_matrices=False)
    Z_pca = X @ Vt[:2].T
    X_pca = Z_pca @ Vt[:2]
    pca_mse = ((X - X_pca) ** 2).mean().item()

    ae = nn.Sequential(nn.Linear(4, 2, bias=False, dtype=torch.float64), nn.Linear(2, 4, bias=False, dtype=torch.float64))
    opt = torch.optim.Adam(ae.parameters(), lr=0.05)
    for _ in range(300):
        opt.zero_grad()
        loss = ((X - ae(X)) ** 2).mean()
        loss.backward()
        opt.step()
    ae_mse = ((X - ae(X)) ** 2).mean().item()
    assert abs(ae_mse - pca_mse) < 1e-3
    print(f"DL Week 06 Autoencoder vs PCA PyTorch Lab: ALL PASSED! (PCA MSE={pca_mse:.5f}, AE MSE={ae_mse:.5f})")


if __name__ == "__main__":
    run_tests()
