"""Goodfellow Ch 11-12 Lab: Precision/Recall/F1, Log-Uniform Search, Softmax Speedup."""
import numpy as np


def main() -> None:
    # Numerical 1: Precision, Recall, F1
    tp, fp, fn, tn = 15, 5, 5, 975
    acc = (tp + tn) / (tp + fp + fn + tn)
    prec = tp / (tp + fp)
    rec = tp / (tp + fn)
    f1 = 2 * prec * rec / (prec + rec)
    print(f"Acc={acc:.3f}, P={prec:.3f}, R={rec:.3f}, F1={f1:.3f}")
    assert np.isclose(f1, 0.75)

    # Numerical 2: Hierarchical Softmax speedup
    V = 2**17
    hs_ops = int(np.log2(V))
    speedup = V / hs_ops
    print(f"V={V}, HS ops={hs_ops}, speedup={speedup:.1f}x")
    assert hs_ops == 17 and np.isclose(speedup, 131072 / 17)

    # Log-uniform sampling check
    rng = np.random.default_rng(42)
    lrs = 10.0 ** rng.uniform(-5, -1, size=1000)
    assert np.sum((lrs >= 1e-5) & (lrs < 1e-4)) > 200
    print("Ch11-12 verification passed!")


if __name__ == "__main__":
    main()
