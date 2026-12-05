"""Module 02 PyTorch Lab: Hamiltonian Monte Carlo (HMC) with Leapfrog on 2D Correlated Gaussian."""
import torch

def hmc_sample(n_samples=600, step_size=0.15, n_steps=10):
    torch.manual_seed(0)
    Sigma = torch.tensor([[1.0, 0.8], [0.8, 1.0]])
    Lambda = torch.linalg.inv(Sigma)

    def U(x):
        return 0.5 * (x @ Lambda @ x)

    def grad_U(x):
        return Lambda @ x

    x = torch.zeros(2)
    samples = []
    accepts = 0
    for _ in range(n_samples):
        p0 = torch.randn(2)
        x_cur, p_cur = x.clone(), p0.clone()
        p_cur = p_cur - 0.5 * step_size * grad_U(x_cur)
        for i in range(n_steps):
            x_cur = x_cur + step_size * p_cur
            if i != n_steps - 1:
                p_cur = p_cur - step_size * grad_U(x_cur)
        p_cur = p_cur - 0.5 * step_size * grad_U(x_cur)
        H0 = U(x) + 0.5 * (p0 @ p0)
        H1 = U(x_cur) + 0.5 * (p_cur @ p_cur)
        if torch.rand(1).item() < torch.exp(H0 - H1).clamp(max=1.0).item():
            x = x_cur
            accepts += 1
        samples.append(x.clone())

    samples = torch.stack(samples[100:])
    acc_rate = accepts / n_samples
    emp_cov = torch.cov(samples.T)
    assert acc_rate > 0.85, f"Low HMC acceptance: {acc_rate}"
    assert torch.allclose(emp_cov, Sigma, atol=0.25)
    print(f"[PASS] HMC accept={acc_rate:.2%}, emp_cov={emp_cov.tolist()}")

if __name__ == "__main__":
    hmc_sample()
