"""Lab 02: PyTorch Autograd, Custom Function, and Functional Transforms (vmap, grad, jvp)."""
import torch
from torch.func import grad, vmap, jvp

def verify_per_example_grads():
    torch.manual_seed(0)
    params = {"w": torch.randn(4), "b": torch.randn(1)}
    X = torch.randn(8, 4)
    Y = torch.randn(8, 1)

    def single_loss(p, x, y):
        return ((x @ p["w"] + p["b"] - y) ** 2).sum()

    per_ex = vmap(grad(single_loss), in_dims=(None, 0, 0))(params, X, Y)
    assert per_ex["w"].shape == (8, 4)
    assert per_ex["b"].shape == (8, 1)
    # Sum of per-example grads must equal grad of summed loss
    total_grad = grad(lambda p: vmap(single_loss, in_dims=(None, 0, 0))(p, X, Y).sum())(params)
    assert torch.allclose(per_ex["w"].sum(dim=0), total_grad["w"], atol=1e-5)
    print(f"[PASS] torch.func vmap(grad) per-example shape={tuple(per_ex['w'].shape)} matches total grad")

def verify_hvp_via_jvp_grad():
    x = torch.tensor([1.0, 2.0, -1.0])
    v = torch.tensor([0.5, -1.0, 2.0])
    f = lambda z: (z ** 3).sum()
    _, hvp = jvp(grad(f), (x,), (v,))
    # Exact Hessian of sum(z^3) is diag(6z), so H*v = 6*x*v
    expected = 6.0 * x * v
    assert torch.allclose(hvp, expected, atol=1e-5)
    print(f"[PASS] Exact HVP via jvp(grad): {hvp.tolist()}")

if __name__ == "__main__":
    verify_per_example_grads()
    verify_hvp_via_jvp_grad()
