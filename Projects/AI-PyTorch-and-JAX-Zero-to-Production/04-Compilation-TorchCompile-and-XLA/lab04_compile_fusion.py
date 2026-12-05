"""Lab 04: PyTorch torch.compile (TorchDynamo / Inductor) Graph Capture & Fullgraph Check."""
import torch

def verify_compile_and_graph_capture():
    def silu_mul(x, w1, w2):
        return torch.nn.functional.silu(x @ w1) * (x @ w2)

    x = torch.randn(16, 32)
    w1 = torch.randn(32, 64)
    w2 = torch.randn(32, 64)
    eager_out = silu_mul(x, w1, w2)

    # Verify Dynamo FX graph capture works cleanly with fullgraph=True
    compiled_fn = torch.compile(silu_mul, fullgraph=True, backend="eager")
    comp_out = compiled_fn(x, w1, w2)
    assert torch.allclose(eager_out, comp_out, atol=1e-5)

    # Verify explain() reports 0 graph breaks on pure tensor code
    explanation = torch._dynamo.explain(silu_mul)(x, w1, w2)
    assert explanation.graph_break_count == 0
    print(f"[PASS] torch.compile fullgraph=True verified: 0 graph breaks, graphs={explanation.graph_count}")

if __name__ == "__main__":
    verify_compile_and_graph_capture()
