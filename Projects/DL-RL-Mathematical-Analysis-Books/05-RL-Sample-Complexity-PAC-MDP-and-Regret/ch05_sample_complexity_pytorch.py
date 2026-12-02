"""Chapter 05 PyTorch Lab: UCB Exploration vs. Greedy on a Sparse Exploration Chain."""
import math
import torch

def verify_ucb_exploration():
    torch.manual_seed(0)
    # 2-arm bandit / 1-step MDP: arm 0 gives 0.4 deterministically, arm 1 gives 0.9 with sparse init
    true_means = [0.4, 0.8]
    counts = [1, 1]
    sums = [0.4, 0.0]  # unlucky initial sample on arm 1!
    for t in range(3, 203):
        ucb = [sums[a] / counts[a] + math.sqrt(2.0 * math.log(t) / counts[a]) for a in range(2)]
        arm = 0 if ucb[0] > ucb[1] else 1
        r = 1.0 if torch.rand(1).item() < true_means[arm] else 0.0
        counts[arm] += 1
        sums[arm] += r
    assert counts[1] > 140, f"UCB failed to recover arm 1: counts={counts}"
    print(f"[PASS] UCB recovered optimal arm 1 despite unlucky init: counts={counts}")

if __name__ == "__main__":
    verify_ucb_exploration()
