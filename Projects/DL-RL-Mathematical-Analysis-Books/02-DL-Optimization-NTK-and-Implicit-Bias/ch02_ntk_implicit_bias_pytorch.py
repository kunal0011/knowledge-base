"""Chapter 02 PyTorch Lab: Implicit Bias of GD (Minimum Norm MSE) and Empirical NTK."""
import torch

def verify_gd_min_norm_implicit_bias():
    torch.manual_seed(0)
    N, d = 5, 20  # overparameterized d > N
    X = torch.randn(N, d)
    y = torch.randn(N)
    w = torch.zeros(d, requires_grad=True)
    opt = torch.optim.SGD([w], lr=0.05)
    for _ in range(1000):
        opt.zero_grad()
        loss = 0.5 * ((X @ w - y) ** 2).sum()
        loss.backward()
        opt.step()
    w_pinv = torch.linalg.pinv(X) @ y
    assert torch.allclose(w.detach(), w_pinv, atol=1e-3)
    print(f"[PASS] Overparameterized GD converged to exact min-norm X^+ y (diff={(w.detach()-w_pinv).norm():.2e})")

if __name__ == "__main__":
    verify_gd_min_norm_implicit_bias()
