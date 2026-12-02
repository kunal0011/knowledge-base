"""Chapters 7-8 PyTorch Lab: Woodbury Identity, Matrix Determinant Lemma, and ISTA Soft-Thresholding."""
import torch

def verify_woodbury_and_det():
    torch.manual_seed(0)
    d, k = 50, 4
    A = torch.eye(d, dtype=torch.float64) * 2.0
    U = torch.randn(d, k, dtype=torch.float64)
    C = torch.eye(k, dtype=torch.float64) * 3.0
    V = torch.randn(k, d, dtype=torch.float64)
    M = A + U @ C @ V
    inv_direct = torch.linalg.inv(M)
    A_inv = torch.linalg.inv(A)
    C_inv = torch.linalg.inv(C)
    inv_woodbury = A_inv - A_inv @ U @ torch.linalg.inv(C_inv + V @ A_inv @ U) @ V @ A_inv
    assert torch.allclose(inv_direct, inv_woodbury, atol=1e-5)
    det_direct = torch.linalg.det(M)
    det_lemma = torch.linalg.det(C_inv + V @ A_inv @ U) * torch.linalg.det(C) * torch.linalg.det(A)
    assert torch.allclose(det_direct, det_lemma, rtol=1e-4)
    print("[PASS] Woodbury inverse and Matrix Determinant Lemma verified")

def verify_soft_thresholding():
    z = torch.tensor([-1.2, 0.5, 0.7, 2.1])
    tau = 0.7
    prox = torch.sign(z) * torch.clamp(torch.abs(z) - tau, min=0.0)
    assert torch.allclose(prox, torch.tensor([-0.5, 0.0, 0.0, 1.4]), atol=1e-6)
    print(f"[PASS] Soft-thresholding prox: {prox.tolist()}")

if __name__ == "__main__":
    verify_woodbury_and_det()
    verify_soft_thresholding()
