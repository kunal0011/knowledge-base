"""Lab 07: Exact ZeRO-1/2/3 Memory Calculator & Tensor-Parallel Column+Row Split Equivalence."""
import torch
import torch.nn.functional as F

def verify_zero_memory_math():
    psi_B = 70.0  # 70B params
    N_d = 64
    zero1_gb = (4.0 + 12.0 / N_d) * psi_B
    zero2_gb = (2.0 + 14.0 / N_d) * psi_B
    zero3_gb = (16.0 / N_d) * psi_B
    assert abs(zero3_gb - 17.5) < 1e-6
    print(f"[PASS] 70B on 64 GPUs: ZeRO-1={zero1_gb:.1f}GB, ZeRO-2={zero2_gb:.1f}GB, ZeRO-3(FSDP)={zero3_gb:.1f}GB")

def verify_megatron_tp_mlp():
    torch.manual_seed(0)
    X = torch.randn(4, 16)
    A = torch.randn(16, 32)
    B = torch.randn(32, 16)
    Y_ref = F.gelu(X @ A) @ B

    # 2-GPU Tensor Parallelism: Column-split A, Row-split B, 1 AllReduce (sum)
    A1, A2 = A.chunk(2, dim=1)
    B1, B2 = B.chunk(2, dim=0)
    Y1 = F.gelu(X @ A1) @ B1
    Y2 = F.gelu(X @ A2) @ B2
    Y_tp = Y1 + Y2  # AllReduce sum
    assert torch.allclose(Y_ref, Y_tp, atol=1e-5)
    print("[PASS] Megatron Column+Row Tensor Parallel MLP matches single-GPU output")

if __name__ == "__main__":
    verify_zero_memory_math()
    verify_megatron_tp_mlp()
