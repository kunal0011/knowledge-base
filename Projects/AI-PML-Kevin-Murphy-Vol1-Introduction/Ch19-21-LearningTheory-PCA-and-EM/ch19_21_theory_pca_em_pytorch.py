"""Chapters 19-21 PyTorch Lab: GMM-EM Monotonic Log-Likelihood Verification."""
import math
import torch

def verify_gmm_em_monotonic():
    torch.manual_seed(0)
    x = torch.cat([torch.randn(50) - 2.0, torch.randn(50) + 2.0])
    N = x.numel()
    pi = torch.tensor([0.5, 0.5])
    mu = torch.tensor([-0.5, 0.5])
    var = torch.tensor([1.0, 1.0])

    prev_ll = -float("inf")
    for _ in range(10):
        # E-step
        diff = x[:, None] - mu[None, :]
        log_prob = torch.log(pi[None, :]) - 0.5 * (math.log(2 * math.pi) + torch.log(var[None, :]) + (diff ** 2) / var[None, :])
        log_norm = torch.logsumexp(log_prob, dim=1, keepdim=True)
        ll = log_norm.sum().item()
        assert ll >= prev_ll - 1e-5, f"EM decreased LL: {ll} < {prev_ll}"
        prev_ll = ll
        r = torch.exp(log_prob - log_norm)
        # M-step
        Nk = r.sum(dim=0)
        pi = Nk / N
        mu = (r * x[:, None]).sum(dim=0) / Nk
        var = (r * (x[:, None] - mu[None, :]) ** 2).sum(dim=0) / Nk

    assert mu[0] < -1.5 and mu[1] > 1.5
    print(f"[PASS] GMM-EM monotonic LL -> {prev_ll:.2f}, means={mu.tolist()}")

if __name__ == "__main__":
    verify_gmm_em_monotonic()
