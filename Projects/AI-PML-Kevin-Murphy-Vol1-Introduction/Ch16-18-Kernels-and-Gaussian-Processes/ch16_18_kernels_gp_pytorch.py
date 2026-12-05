"""Chapters 16-18 PyTorch Lab: Mercer RBF Kernel and Exact Gaussian Process Posterior."""
import torch

def rbf_kernel(x1, x2, lengthscale=1.0, var=1.0):
    sq_dist = torch.cdist(x1, x2) ** 2
    return var * torch.exp(-0.5 * sq_dist / (lengthscale ** 2))

def verify_gp_posterior():
    X = torch.tensor([[1.0]])
    y = torch.tensor([5.0])
    # Match Quiz Q2: k(x, x') = 2 * exp(-|x-x'|), noise_var = 0.5
    k_11 = 2.0
    noise_var = 0.5
    K_y = torch.tensor([[k_11 + noise_var]])
    k_star = torch.tensor([[2.0]])
    mu_star = (k_star @ torch.linalg.solve(K_y, y)).item()
    var_star = (k_11 - k_star @ torch.linalg.solve(K_y, k_star.T)).item()
    assert abs(mu_star - 4.0) < 1e-6 and abs(var_star - 0.4) < 1e-6
    print(f"[PASS] Exact GP posterior: mu={mu_star:.3f}, var={var_star:.3f}")

def verify_rbf_psd():
    X = torch.randn(25, 3)
    K = rbf_kernel(X, X, lengthscale=0.8, var=1.5)
    eigs = torch.linalg.eigvalsh(K)
    assert (eigs >= -1e-5).all()
    print(f"[PASS] RBF Gram matrix PSD verified (min eig = {eigs.min().item():.6e})")

if __name__ == "__main__":
    verify_gp_posterior()
    verify_rbf_psd()
