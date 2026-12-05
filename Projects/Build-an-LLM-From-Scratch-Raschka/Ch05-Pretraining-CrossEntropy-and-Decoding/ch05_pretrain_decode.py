"""Raschka Ch 5 Lab: Perplexity, Temperature Scaling, Top-k & Top-p Nucleus Sampling."""
import numpy as np


def softmax(x: np.ndarray) -> np.ndarray:
    xs = x - np.max(x)
    e = np.exp(xs)
    return e / np.sum(e)


def main() -> None:
    # Numerical 1: Perplexity
    V = 50257
    init_loss = np.log(V)
    ppl_trained = np.exp(2.90)
    print(f"Init loss={init_loss:.4f}, trained PPL(2.90)={ppl_trained:.3f}")
    assert np.isclose(init_loss, 10.8249, atol=1e-3)

    # Numerical 2: Temperature + Top-p (0.90)
    logits = np.array([4.0, 2.0, 1.0, 0.0])
    p_t1 = softmax(logits / 1.0)
    p_t05 = softmax(logits / 0.5)
    assert p_t05[0] > p_t1[0]

    # Top-p = 0.90 (logits already sorted descending)
    cum = np.cumsum(p_t1)
    cutoff_idx = int(np.searchsorted(cum, 0.90))
    kept = p_t1[: cutoff_idx + 1]
    p_nucleus = kept / np.sum(kept)
    print(f"p(T=1)={p_t1.round(5)}, Top-p=0.90 kept={len(kept)} -> {p_nucleus.round(5)}")
    assert len(kept) == 2 and np.isclose(p_nucleus[0], 0.88080, atol=1e-4)
    print("Ch05 verification passed!")


if __name__ == "__main__":
    main()
