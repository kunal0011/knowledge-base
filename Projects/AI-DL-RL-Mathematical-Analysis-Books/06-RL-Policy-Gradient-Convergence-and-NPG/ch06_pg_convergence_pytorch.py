"""Chapter 06 PyTorch Lab: Tabular Natural Policy Gradient (Mirror Descent) Global Convergence."""
import torch

def verify_npg_convergence():
    torch.manual_seed(0)
    S, A, gamma = 3, 3, 0.85
    P = torch.softmax(torch.randn(S, A, S), dim=-1)
    r = torch.rand(S, A)
    mu = torch.ones(S) / S

    # Compute V* via Value Iteration
    V_star = torch.zeros(S)
    for _ in range(200):
        Q_star = r + gamma * torch.einsum("sak,k->sa", P, V_star)
        V_star = Q_star.max(dim=-1).values

    # Run Tabular NPG (Mirror Descent)
    pi = torch.ones(S, A) / A
    eta = 2.0
    gaps = []
    for _ in range(150):
        P_pi = torch.einsum("sa,sak->sk", pi, P)
        r_pi = torch.einsum("sa,sa->s", pi, r)
        V_pi = torch.linalg.solve(torch.eye(S) - gamma * P_pi, r_pi)
        Q_pi = r + gamma * torch.einsum("sak,k->sa", P, V_pi)
        gaps.append((mu @ (V_star - V_pi)).item())
        pi = pi * torch.exp(eta * Q_pi)
        pi = pi / pi.sum(dim=-1, keepdim=True)

    assert gaps[-1] < 1e-3, f"NPG did not converge: final gap={gaps[-1]}"
    print(f"[PASS] Tabular NPG (Mirror Descent): gap {gaps[0]:.4f} -> {gaps[-1]:.6f}")

if __name__ == "__main__":
    verify_npg_convergence()
