"""Chapters 12-15 PyTorch Lab: Poisson GLM Canonical Gradient and Self-Attention."""
import torch
import torch.nn.functional as F

def verify_poisson_glm():
    x = torch.tensor([2.0, -1.0])
    y = torch.tensor(5.0)
    w = torch.tensor([0.5, torch.log(torch.tensor(3.0)) - 1.0], requires_grad=False)
    # Set eta = ln(3) directly via w
    w = torch.tensor([0.0, -torch.log(torch.tensor(3.0))], requires_grad=True)
    eta = w @ x  # 0 + (-ln 3)(-1) = ln 3
    nll = -y * eta + torch.exp(eta)
    nll.backward()
    expected = (torch.exp(eta).detach() - y) * x
    assert torch.allclose(w.grad, expected, atol=1e-5)
    print(f"[PASS] Poisson GLM grad: {w.grad.tolist()}")

def verify_attention():
    B, T, d_k = 2, 6, 8
    Q, K, V = torch.randn(B, T, d_k), torch.randn(B, T, d_k), torch.randn(B, T, d_k)
    mask = torch.triu(torch.full((T, T), float("-inf")), diagonal=1)
    scores = (Q @ K.transpose(-2, -1)) / (d_k ** 0.5) + mask
    out = F.softmax(scores, dim=-1) @ V
    assert out.shape == (B, T, d_k)
    print(f"[PASS] Causal attention output shape: {tuple(out.shape)}")

if __name__ == "__main__":
    verify_poisson_glm()
    verify_attention()
