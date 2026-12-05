"""Chapters 22-23 PyTorch Lab: Matrix Factorization (ALS/SGD) and Collider Explaining Away."""
import torch

def verify_explaining_away():
    # Fair coins X, Y in {0, 1}, Z = X OR Y
    pairs = torch.tensor([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=torch.float32)
    X, Y = pairs[:, 0], pairs[:, 1]
    Z = torch.clamp(X + Y, max=1.0)
    p_x1_given_z1 = X[Z == 1].mean().item()
    p_x1_given_z1_y1 = X[(Z == 1) & (Y == 1)].mean().item()
    assert abs(p_x1_given_z1 - 2.0 / 3.0) < 1e-6
    assert abs(p_x1_given_z1_y1 - 0.5) < 1e-6
    print(f"[PASS] Explaining away: P(X=1|Z=1)={p_x1_given_z1:.4f} -> P(X=1|Z=1,Y=1)={p_x1_given_z1_y1:.4f}")

def verify_matrix_factorization():
    torch.manual_seed(42)
    U_true = torch.randn(10, 3)
    V_true = torch.randn(8, 3)
    R = U_true @ V_true.T
    U = torch.randn(10, 3, requires_grad=True)
    V = torch.randn(8, 3, requires_grad=True)
    opt = torch.optim.Adam([U, V], lr=0.05)
    for _ in range(300):
        opt.zero_grad()
        loss = ((U @ V.T - R) ** 2).mean()
        loss.backward()
        opt.step()
    assert loss.item() < 1e-3
    print(f"[PASS] Matrix factorization converged: MSE={loss.item():.6f}")

if __name__ == "__main__":
    verify_explaining_away()
    verify_matrix_factorization()
