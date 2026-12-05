"""Lab 05: Roofline Arithmetic Intensity & Exact Blockwise Online Softmax (FlashAttention Core)."""
import torch
import torch.nn.functional as F

def verify_online_softmax():
    torch.manual_seed(0)
    x = torch.randn(128)
    exact = F.softmax(x, dim=0)

    # Tiled 1-pass Online Softmax (block_size = 16)
    m = torch.tensor(float("-inf"))
    d = torch.tensor(0.0)
    for start in range(0, 128, 16):
        blk = x[start:start + 16]
        m_blk = blk.max()
        m_new = torch.maximum(m, m_blk)
        d = d * torch.exp(m - m_new) + torch.exp(blk - m_new).sum()
        m = m_new
    online = torch.exp(x - m) / d
    assert torch.allclose(exact, online, atol=1e-6)
    print(f"[PASS] Online tiled Softmax matches exact Softmax (max diff={(exact-online).abs().max():.2e})")

if __name__ == "__main__":
    verify_online_softmax()
