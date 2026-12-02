"""Module 06 PyTorch Lab: Expected Improvement (EI) and Beta-Bernoulli Thompson Sampling."""
import math
import torch

def expected_improvement(mu, sigma, f_best):
    z = (mu - f_best) / sigma
    normal = torch.distributions.Normal(0.0, 1.0)
    cdf = normal.cdf(z)
    pdf = torch.exp(normal.log_prob(z))
    return (mu - f_best) * cdf + sigma * pdf

def verify_ei_and_thompson():
    ei = expected_improvement(torch.tensor(2.0), torch.tensor(1.0), torch.tensor(1.0)).item()
    assert abs(ei - 1.0833) < 1e-3
    print(f"[PASS] Expected Improvement EI = {ei:.4f}")

    # Thompson sampling on 2-arm Bernoulli bandit (true means 0.3 vs 0.8)
    torch.manual_seed(0)
    true_p = [0.3, 0.8]
    alpha, beta = [1.0, 1.0], [1.0, 1.0]
    counts = [0, 0]
    for _ in range(200):
        samples = [torch.distributions.Beta(alpha[i], beta[i]).sample().item() for i in range(2)]
        arm = 0 if samples[0] > samples[1] else 1
        counts[arm] += 1
        r = 1.0 if torch.rand(1).item() < true_p[arm] else 0.0
        alpha[arm] += r
        beta[arm] += (1.0 - r)
    assert counts[1] > 140
    print(f"[PASS] Thompson Sampling selected optimal arm {counts[1]}/200 times")

if __name__ == "__main__":
    verify_ei_and_thompson()
