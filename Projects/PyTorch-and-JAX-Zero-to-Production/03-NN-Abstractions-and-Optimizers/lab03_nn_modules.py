"""Lab 03: PyTorch nn.Module Buffers, Parameter Groups (No Decay on Norm/Bias), and Zero-Grad."""
import torch
import torch.nn as nn

class TinyBlock(nn.Module):
    def __init__(self, dim=16):
        super().__init__()
        self.proj = nn.Linear(dim, dim, bias=False)
        self.norm = nn.LayerNorm(dim)
        self.register_buffer("causal_mask", torch.tril(torch.ones(8, 8)))

    def forward(self, x):
        return self.norm(self.proj(x))

def verify_param_groups_and_buffers():
    model = TinyBlock(16)
    assert "causal_mask" in dict(model.named_buffers())
    assert "causal_mask" not in dict(model.named_parameters())

    decay_params = [p for n, p in model.named_parameters() if p.ndim >= 2]
    no_decay_params = [p for n, p in model.named_parameters() if p.ndim < 2]
    assert len(decay_params) == 1 and len(no_decay_params) == 2  # LayerNorm weight & bias
    opt = torch.optim.AdamW([
        {"params": decay_params, "weight_decay": 0.1},
        {"params": no_decay_params, "weight_decay": 0.0},
    ], lr=1e-3)
    x = torch.randn(4, 16)
    loss = model(x).pow(2).mean()
    loss.backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
    assert all(p.grad is None for p in model.parameters())
    print("[PASS] nn.Module buffers, weight-decay param groups, and zero_grad(set_to_none=True) verified")

if __name__ == "__main__":
    verify_param_groups_and_buffers()
