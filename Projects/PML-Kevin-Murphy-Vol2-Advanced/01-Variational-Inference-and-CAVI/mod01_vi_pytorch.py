"""Module 01 PyTorch Lab: Mean-Field VI Variance Underestimation & Laplace Approximation."""
import torch

def verify_mean_field_gaussian():
    Sigma = torch.tensor([[1.0, 0.8], [0.8, 1.0]])
    Lambda = torch.linalg.inv(Sigma)
    mf_var = (1.0 / Lambda[0, 0]).item()
    assert abs(mf_var - 0.36) < 1e-5
    print(f"[PASS] Mean-Field VI var={mf_var:.4f} < true marginal var={Sigma[0,0].item():.4f}")

def verify_laplace_1d():
    theta = torch.tensor(0.0, requires_grad=True)
    # Optimize MAP of log_p = -2(theta-3)^2 - 0.5*theta^2
    opt = torch.optim.SGD([theta], lr=0.1)
    for _ in range(100):
        opt.zero_grad()
        neg_log_p = 2.0 * (theta - 3.0) ** 2 + 0.5 * (theta ** 2)
        neg_log_p.backward()
        opt.step()
    assert abs(theta.item() - 2.4) < 1e-4
    print(f"[PASS] Laplace MAP mode={theta.item():.4f}")

if __name__ == "__main__":
    verify_mean_field_gaussian()
    verify_laplace_1d()
