"""Module 03 PyTorch Lab: RealNVP Coupling Layer Invertibility & Exact Jacobian Log-Det."""
import torch
import torch.nn as nn

def verify_realnvp_coupling():
    torch.manual_seed(0)
    D, d = 4, 2
    s_net = nn.Sequential(nn.Linear(d, 16), nn.Tanh(), nn.Linear(16, D - d))
    t_net = nn.Sequential(nn.Linear(d, 16), nn.Tanh(), nn.Linear(16, D - d))

    def forward(x):
        x1, x2 = x[:d], x[d:]
        s, t = s_net(x1), t_net(x1)
        y2 = x2 * torch.exp(s) + t
        return torch.cat([x1, y2]), s.sum()

    def inverse(y):
        y1, y2 = y[:d], y[d:]
        s, t = s_net(y1), t_net(y1)
        x2 = (y2 - t) * torch.exp(-s)
        return torch.cat([y1, x2])

    x = torch.randn(D)
    y, log_det = forward(x)
    x_rec = inverse(y)
    J = torch.autograd.functional.jacobian(lambda inp: forward(inp)[0], x)
    log_det_exact = torch.slogdet(J)[1]
    assert torch.allclose(x, x_rec, atol=1e-5)
    assert torch.allclose(log_det, log_det_exact, atol=1e-5)
    print(f"[PASS] RealNVP exact inverse & log|det J|={log_det.item():.4f} == exact={log_det_exact.item():.4f}")

if __name__ == "__main__":
    verify_realnvp_coupling()
