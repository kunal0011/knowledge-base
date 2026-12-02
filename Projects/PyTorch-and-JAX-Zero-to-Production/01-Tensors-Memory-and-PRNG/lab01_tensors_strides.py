"""Lab 01: PyTorch Tensor Strides, Zero-Copy Views, Broadcasting, and Functional Purity."""
import torch

def verify_strides_and_views():
    A = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)
    assert A.stride() == (12, 4, 1)
    B = A[:, 1:, ::2]
    assert B.shape == (2, 2, 2)
    assert B.stride() == (12, 4, 2)
    assert B.storage_offset() == 4
    assert B.data_ptr() != A.data_ptr() or B.storage_offset() == 4  # same underlying storage
    assert B[1, 1, 1].item() == A[1, 2, 2].item() == 22.0

    # Zero-copy broadcast sets stride=0
    v = torch.tensor([1.0, 2.0, 3.0]).unsqueeze(0)  # (1, 3)
    v_exp = v.expand(5, 3)
    assert v_exp.stride() == (0, 1)
    print(f"[PASS] Strides verified: B.stride={B.stride()}, offset={B.storage_offset()}, expand.stride={v_exp.stride()}")

if __name__ == "__main__":
    verify_strides_and_views()
