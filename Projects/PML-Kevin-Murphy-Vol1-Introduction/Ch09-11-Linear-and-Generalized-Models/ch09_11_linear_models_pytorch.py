"""Chapters 9-11 PyTorch Lab: Logistic Regression Hessian (IRLS) and Bayesian Linear Regression."""
import torch

def verify_bayesian_linear_regression():
    X = torch.tensor([[2.0]])
    y = torch.tensor([3.0])
    tau2, sigma2 = 1.0, 0.5
    V_N_inv = (1.0 / tau2) + (X.T @ X) / sigma2
    V_N = torch.linalg.inv(V_N_inv)
    w_N = V_N @ ((X.T @ y) / sigma2)
    x_star = torch.tensor([4.0])
    pred_var = sigma2 + (x_star @ V_N @ x_star).item()
    assert abs(w_N.item() - 4.0 / 3.0) < 1e-5
    assert abs(pred_var - (0.5 + 16.0 / 9.0)) < 1e-5
    print(f"[PASS] Bayesian LR: w_N={w_N.item():.4f}, pred_var={pred_var:.4f}")

def verify_logistic_hessian_psd():
    X = torch.randn(20, 4)
    w = torch.randn(4)
    mu = torch.sigmoid(X @ w)
    S = torch.diag(mu * (1.0 - mu))
    H = X.T @ S @ X
    eigs = torch.linalg.eigvalsh(H)
    assert (eigs >= -1e-6).all()
    print(f"[PASS] Logistic Regression Hessian min eig = {eigs.min().item():.6f} >= 0")

if __name__ == "__main__":
    verify_bayesian_linear_regression()
    verify_logistic_hessian_psd()
