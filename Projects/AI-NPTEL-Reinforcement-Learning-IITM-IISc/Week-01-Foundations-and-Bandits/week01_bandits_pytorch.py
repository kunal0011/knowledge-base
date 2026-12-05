#!/usr/bin/env python3
"""
Week 01 PyTorch Lab: Multi-Armed Bandits & Exploration Strategies
=================================================================
Implements and verifies:
1. Exact numerical verification of Week 01 Lecture & Quiz hand calculations
2. Vectorized PyTorch Bandit Agents:
   - EpsilonGreedyAgent (sample-average & constant step-size)
   - UCB1Agent
   - ThompsonSamplingAgent (Beta-Bernoulli conjugate posterior)
   - GradientBanditAgent (Softmax preferences + running baseline)
3. 10-Armed Bandit Benchmark comparing cumulative regret across strategies.
"""

import math
import torch
import torch.nn.functional as F


class EpsilonGreedyAgent:
    def __init__(self, k: int, epsilon: float = 0.1, alpha: float | None = None, init_q: float = 0.0):
        self.k = k
        self.epsilon = epsilon
        self.alpha = alpha
        self.q = torch.full((k,), init_q, dtype=torch.float64)
        self.n = torch.zeros(k, dtype=torch.long)

    def select_action(self) -> int:
        if torch.rand(1).item() < self.epsilon:
            return int(torch.randint(0, self.k, (1,)).item())
        max_val = self.q.max()
        ties = torch.nonzero(self.q == max_val, as_tuple=False).squeeze(-1)
        idx = int(torch.randint(0, len(ties), (1,)).item())
        return int(ties[idx].item())

    def update(self, action: int, reward: float) -> None:
        self.n[action] += 1
        step = self.alpha if self.alpha is not None else (1.0 / self.n[action].item())
        self.q[action] += step * (reward - self.q[action])


class UCB1Agent:
    def __init__(self, k: int, c: float = math.sqrt(2.0)):
        self.k = k
        self.c = c
        self.q = torch.zeros(k, dtype=torch.float64)
        self.n = torch.zeros(k, dtype=torch.long)
        self.t = 0

    def scores(self) -> torch.Tensor:
        bonus = torch.where(
            self.n > 0,
            self.c * torch.sqrt(math.log(max(1, self.t)) / self.n.clamp(min=1).double()),
            torch.tensor(float("inf"), dtype=torch.float64),
        )
        return self.q + bonus

    def select_action(self) -> int:
        self.t += 1
        unvisited = torch.nonzero(self.n == 0, as_tuple=False).squeeze(-1)
        if len(unvisited) > 0:
            return int(unvisited[0].item())
        return int(torch.argmax(self.scores()).item())

    def update(self, action: int, reward: float) -> None:
        self.n[action] += 1
        self.q[action] += (reward - self.q[action]) / self.n[action].item()


class ThompsonSamplingAgent:
    def __init__(self, k: int, alpha_prior: float = 1.0, beta_prior: float = 1.0):
        self.k = k
        self.alpha = torch.full((k,), alpha_prior, dtype=torch.float64)
        self.beta = torch.full((k,), beta_prior, dtype=torch.float64)

    def select_action(self) -> int:
        samples = torch.distributions.Beta(self.alpha, self.beta).sample()
        return int(torch.argmax(samples).item())

    def update(self, action: int, reward: float) -> None:
        self.alpha[action] += reward
        self.beta[action] += 1.0 - reward


class GradientBanditAgent:
    def __init__(self, k: int, alpha: float = 0.1, use_baseline: bool = True):
        self.k = k
        self.alpha = alpha
        self.use_baseline = use_baseline
        self.h = torch.zeros(k, dtype=torch.float64)
        self.avg_reward = 0.0
        self.t = 0

    def probs(self) -> torch.Tensor:
        return F.softmax(self.h, dim=0)

    def select_action(self) -> int:
        return int(torch.distributions.Categorical(self.probs()).sample().item())

    def update(self, action: int, reward: float) -> None:
        self.t += 1
        baseline = self.avg_reward if self.use_baseline else 0.0
        p = self.probs()
        one_hot = F.one_hot(torch.tensor(action), num_classes=self.k).double()
        self.h += self.alpha * (reward - baseline) * (one_hot - p)
        if self.use_baseline:
            self.avg_reward += (reward - self.avg_reward) / self.t


def verify_lecture_and_quiz_numericals() -> None:
    # 1. Lecture Numerical 1: sample-average vs constant alpha=0.5
    ag_avg = EpsilonGreedyAgent(k=1, epsilon=0.0, alpha=None, init_q=0.0)
    ag_const = EpsilonGreedyAgent(k=1, epsilon=0.0, alpha=0.5, init_q=0.0)
    for r in [2.0, 6.0, 4.0, 12.0]:
        ag_avg.update(0, r)
        ag_const.update(0, r)
    assert math.isclose(ag_avg.q[0].item(), 6.0, abs_tol=1e-9)
    assert math.isclose(ag_const.q[0].item(), 7.875, abs_tol=1e-9)

    # 2. Quiz Q2: Q1=4.0, alpha=0.25, rewards=[8, 2, 10] -> 5.6875
    q2 = EpsilonGreedyAgent(k=1, epsilon=0.0, alpha=0.25, init_q=4.0)
    for r in [8.0, 2.0, 10.0]:
        q2.update(0, r)
    assert math.isclose(q2.q[0].item(), 5.6875, abs_tol=1e-9)

    # 3. Lecture Numerical 2: UCB1 at t=10
    ucb = UCB1Agent(k=3, c=math.sqrt(2.0))
    ucb.t = 10
    ucb.q = torch.tensor([0.70, 0.60, 0.40], dtype=torch.float64)
    ucb.n = torch.tensor([5, 1, 3], dtype=torch.long)
    scores = ucb.scores()
    assert int(torch.argmax(scores).item()) == 1  # Arm 2 (0-indexed 1)
    assert math.isclose(scores[1].item(), 2.7460, abs_tol=1e-3)

    # 4. Quiz Q6: Thompson Sampling Beta(1,1) + 7 ones, 3 zeros -> Beta(8,4)
    ts = ThompsonSamplingAgent(k=1)
    for r in [1.0] * 7 + [0.0] * 3:
        ts.update(0, r)
    assert ts.alpha[0].item() == 8.0 and ts.beta[0].item() == 4.0

    # 5. Quiz Q7: Gradient Bandit H=[0,0,0], alpha=0.2, baseline=1.0, A=0, R=4.0
    gb = GradientBanditAgent(k=3, alpha=0.2, use_baseline=True)
    gb.avg_reward = 1.0
    gb.update(0, 4.0)
    assert math.isclose(gb.h[0].item(), 0.40, abs_tol=1e-9)
    assert math.isclose(gb.h[1].item(), -0.20, abs_tol=1e-9)
    print("Week 01 Numerical Verifications: ALL PASSED!")


def run_benchmark(steps: int = 1000) -> None:
    torch.manual_seed(42)
    probs = torch.tensor([0.1, 0.25, 0.4, 0.55, 0.7, 0.85, 0.3, 0.2, 0.5, 0.6], dtype=torch.float64)
    q_star = float(probs.max().item())

    agents = {
        "Eps-Greedy (0.1)": EpsilonGreedyAgent(10, epsilon=0.1),
        "UCB1 (c=sqrt(2))": UCB1Agent(10, c=math.sqrt(2.0)),
        "Thompson Sampling": ThompsonSamplingAgent(10),
        "Gradient Bandit": GradientBanditAgent(10, alpha=0.1),
    }

    print(f"\n--- 10-Armed Bernoulli Bandit Benchmark ({steps} steps, optimal p*={q_star:.2f}) ---")
    for name, agent in agents.items():
        regret = 0.0
        for _ in range(steps):
            a = agent.select_action()
            r = float(torch.bernoulli(probs[a]).item())
            agent.update(a, r)
            regret += q_star - float(probs[a].item())
        print(f"  {name:20s} | Cumulative Regret = {regret:6.2f}")


if __name__ == "__main__":
    verify_lecture_and_quiz_numericals()
    run_benchmark()
