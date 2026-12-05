"""Chapters 1-3 PyTorch Lab: Linear-Gaussian Posterior, Change of Variables, and Exponential Families."""
import math
import torch

def verify_linear_gaussian_posterior():
    mu0, var0 = 0.0, 4.0
    var_y, y = 1.0, 5.0
    tau0, tau_y = 1.0 / var0, 1.0 / var_y
    tau_post = tau0 + tau_y
    var_post = 1.0 / tau_post
    mu_post = (tau0 * mu0 + tau_y * y) / tau_post
    assert abs(mu_post - 4.0) < 1e-6 and abs(var_post - 0.8) < 1e-6
    print(f"[PASS] Linear-Gaussian posterior: mu={mu_post:.3f}, var={var_post:.3f}")

def verify_exponential_family_bernoulli():
    eta = torch.tensor(0.8, requires_grad=True)
    A = torch.log1p(torch.exp(eta))
    grad1 = torch.autograd.grad(A, eta, create_graph=True)[0]
    grad2 = torch.autograd.grad(grad1, eta)[0]
    p = torch.sigmoid(eta)
    assert torch.allclose(grad1, p, atol=1e-6)
    assert torch.allclose(grad2, p * (1 - p), atol=1e-6)
    print(f"[PASS] Bernoulli A'(eta)={grad1.item():.4f} == E[X], A''(eta)={grad2.item():.4f} == Var(X)")

def verify_change_of_variables():
    # X ~ N(0, 1), Y = exp(X), check density at y = 1.0 via Jacobian
    y = torch.tensor(1.0)
    x = torch.log(y)
    p_x = torch.exp(-0.5 * x**2) / math.sqrt(2 * math.pi)
    jac_inv = 1.0 / y
    p_y = p_x * jac_inv
    assert abs(p_y.item() - 1.0 / math.sqrt(2 * math.pi)) < 1e-6
    print(f"[PASS] Log-normal density at y=1: {p_y.item():.4f}")

if __name__ == "__main__":
    verify_linear_gaussian_posterior()
    verify_exponential_family_bernoulli()
    verify_change_of_variables()
