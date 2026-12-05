"""Chapter 04 PyTorch Lab: Exact Verification of the Performance Difference Lemma."""
import torch

def verify_performance_difference_lemma():
    torch.manual_seed(0)
    S, A, gamma = 3, 2, 0.9
    P = torch.softmax(torch.randn(S, A, S), dim=-1)
    r = torch.rand(S, A)
    mu = torch.tensor([0.5, 0.3, 0.2])

    def eval_policy(pi):
        P_pi = torch.einsum("sa,sak->sk", pi, P)
        r_pi = torch.einsum("sa,sa->s", pi, r)
        V = torch.linalg.solve(torch.eye(S) - gamma * P_pi, r_pi)
        Q = r + gamma * torch.einsum("sak,k->sa", P, V)
        A_adv = Q - V[:, None]
        d_pi = (1.0 - gamma) * torch.linalg.solve(torch.eye(S) - gamma * P_pi.T, mu)
        return V, A_adv, d_pi

    pi1 = torch.softmax(torch.randn(S, A), dim=-1)
    pi2 = torch.softmax(torch.randn(S, A), dim=-1)
    V1, A1, _ = eval_policy(pi1)
    V2, _, d2 = eval_policy(pi2)

    lhs = (mu @ (V2 - V1)).item()
    rhs = (1.0 / (1.0 - gamma)) * torch.einsum("s,sa,sa->", d2, pi2, A1).item()
    assert abs(lhs - rhs) < 1e-5, (lhs, rhs)
    print(f"[PASS] Performance Difference Lemma exact: LHS={lhs:.6f} == RHS={rhs:.6f}")

if __name__ == "__main__":
    verify_performance_difference_lemma()
