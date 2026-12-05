"""Lab 08: Symmetric Group-Wise INT4 Quantization & KV Cache Memory Verification."""
import torch

def quantize_int4_group(w, group_size=16):
    orig_shape = w.shape
    w_grp = w.reshape(-1, group_size)
    max_abs = w_grp.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
    scale = max_abs / 7.0  # signed 4-bit range [-7, 7]
    q = torch.round(w_grp / scale).clamp(-7, 7).to(torch.int8)
    w_deq = (q.float() * scale).reshape(orig_shape)
    return q, scale, w_deq

def verify_quant_and_kv_cache():
    torch.manual_seed(0)
    w = torch.randn(64, 64) * 0.02
    q, scale, w_deq = quantize_int4_group(w, group_size=16)
    rel_err = ((w - w_deq).norm() / w.norm()).item()
    assert q.dtype == torch.int8 and rel_err < 0.12
    print(f"[PASS] Group-16 INT4 symmetric quantization relative L2 error = {rel_err:.4f}")

    # KV Cache memory check: 32 layers, 8 kv_heads, 128 head_dim, T=4096, B=1, bf16 (2B)
    kv_bytes = 2 * 32 * 8 * 128 * 4096 * 1 * 2
    kv_gb = kv_bytes / (1024 ** 3)
    assert abs(kv_gb - 0.5) < 1e-6
    print(f"[PASS] Llama-style 8B GQA KV Cache at T=4096, B=1 = {kv_gb:.2f} GiB")

if __name__ == "__main__":
    verify_quant_and_kv_cache()
