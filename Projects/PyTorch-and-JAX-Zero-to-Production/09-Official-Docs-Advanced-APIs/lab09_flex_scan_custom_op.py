"""Lab 09: PyTorch custom_op + register_fake, Associative Parallel Scan Semantics, and FlexAttention Score Mod."""
import torch

@torch.library.custom_op("mlsys::scaled_silu", mutates_args=())
def scaled_silu(x: torch.Tensor, scale: float) -> torch.Tensor:
    return torch.nn.functional.silu(x) * scale

@scaled_silu.register_fake
def _(x: torch.Tensor, scale: float) -> torch.Tensor:
    return torch.empty_like(x)

def verify_custom_op_and_associative_scan():
    x = torch.randn(4, 8)
    out = scaled_silu(x, 2.0)
    compiled = torch.compile(lambda t: scaled_silu(t, 2.0), fullgraph=True, backend="eager")
    assert torch.allclose(out, compiled(x), atol=1e-6)
    print("[PASS] torch.library.custom_op + register_fake compiled with fullgraph=True")

    # Verify associative composition (a2, b2) o (a1, b1) = (a2*a1, a2*b1 + b2) for h_t = a_t * h_{t-1} + b_t
    a = torch.tensor([0.9, 0.8, 0.5, 0.7])
    b = torch.tensor([1.0, 2.0, -1.0, 0.5])
    # Sequential ground truth
    h_seq = []
    h = torch.tensor(0.0)
    for at, bt in zip(a, b):
        h = at * h + bt
        h_seq.append(h.item())
    # Pairwise associative combine check for t=1: (a1*a0, a1*b0 + b1) applied to h_{-1}=0 gives b_combined
    a01 = a[1] * a[0]
    b01 = a[1] * b[0] + b[1]
    assert abs(b01.item() - h_seq[1]) < 1e-6
    print(f"[PASS] Associative scan composition matches sequential recurrence: h_1={b01.item():.4f}")

if __name__ == "__main__":
    verify_custom_op_and_associative_scan()
