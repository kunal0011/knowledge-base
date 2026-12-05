"""Lab 10: MFU (Model FLOPs Utilization), T_math vs T_comms Overlap, and Ring Attention Check."""
import torch
import torch.nn.functional as F

def verify_mfu_and_ring_attention():
    # 1. MFU numerical check
    N_params = 70e9
    tokens_per_step = 2e6
    step_time_s = 2.0
    n_gpus = 1024
    peak_tflops = 989e12
    mfu = (6.0 * N_params * tokens_per_step / step_time_s) / (n_gpus * peak_tflops)
    assert 0.40 < mfu < 0.43
    print(f"[PASS] 70B @ 1024 H100s MFU = {mfu:.2%}")

    # 2. Exact equivalence of 2-rank Ring Attention (Online Softmax) vs Full Attention
    torch.manual_seed(0)
    T, d = 16, 8
    Q, K, V = torch.randn(T, d), torch.randn(T, d), torch.randn(T, d)
    full_out = F.softmax((Q @ K.T) / (d ** 0.5), dim=-1) @ V

    # Split Q, K, V across 2 ranks along T
    Q_chunks = Q.chunk(2, dim=0)
    K_chunks = K.chunk(2, dim=0)
    V_chunks = V.chunk(2, dim=0)
    ring_outs = []
    for qi in Q_chunks:
        m = torch.full((qi.shape[0], 1), float("-inf"))
        l = torch.zeros(qi.shape[0], 1)
        acc = torch.zeros(qi.shape[0], d)
        for kj, vj in zip(K_chunks, V_chunks):
            S = (qi @ kj.T) / (d ** 0.5)
            m_blk = S.max(dim=-1, keepdim=True).values
            m_new = torch.maximum(m, m_blk)
            alpha = torch.exp(m - m_new)
            P = torch.exp(S - m_new)
            l = alpha * l + P.sum(dim=-1, keepdim=True)
            acc = alpha * acc + P @ vj
            m = m_new
        ring_outs.append(acc / l)
    ring_out = torch.cat(ring_outs, dim=0)
    assert torch.allclose(full_out, ring_out, atol=1e-5)
    print("[PASS] Ring Attention (2-rank online softmax) matches full attention exactly")

if __name__ == "__main__":
    verify_mfu_and_ring_attention()
