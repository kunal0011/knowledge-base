"""Raschka Ch 1-2 Lab: BPE Merges, RoPE, NTK Scaling, and ALiBi Slopes."""
from collections import Counter
import numpy as np


def rope_2d(vec: np.ndarray, pos: int, theta: float) -> np.ndarray:
    c, s = np.cos(pos * theta), np.sin(pos * theta)
    return np.array([c * vec[0] - s * vec[1], s * vec[0] + c * vec[1]])


def main() -> None:
    # Numerical 1: BPE 2 merges
    vocab = {
        ("l", "o", "w"): 5,
        ("l", "o", "w", "e", "r"): 2,
        ("n", "e", "w", "e", "s", "t"): 6,
        ("w", "i", "d", "e", "s", "t"): 3,
    }
    merges = []
    for _ in range(2):
        pairs = Counter()
        for word, freq in vocab.items():
            for i in range(len(word) - 1):
                pairs[(word[i], word[i + 1])] += freq
        best = max(pairs, key=lambda p: (pairs[p], -ord(p[0][0])))
        merges.append(best)
        new_tok = "".join(best)
        new_vocab = {}
        for word, freq in vocab.items():
            w, i = [], 0
            while i < len(word):
                if i < len(word) - 1 and (word[i], word[i + 1]) == best:
                    w.append(new_tok)
                    i += 2
                else:
                    w.append(word[i])
                    i += 1
            new_vocab[tuple(w)] = freq
        vocab = new_vocab
    assert merges == [("e", "s"), ("es", "t")]

    # Numerical 2: RoPE & NTK Scaling
    q = np.array([1.0, 0.0])
    k = np.array([1.0, 0.0])
    assert np.isclose(rope_2d(q, 3, 0.5) @ rope_2d(k, 1, 0.5), np.cos(1.0))

    d_h, base, scale = 4, 10000.0, 4.0
    ntk_base = base * (scale ** (d_h / (d_h - 2)))
    theta1_new = ntk_base ** (-2.0 / d_h)
    print(f"NTK base={ntk_base:.0f}, theta1_new={theta1_new:.4f} (orig/4 = 0.0025)")
    assert np.isclose(ntk_base, 160000.0) and np.isclose(theta1_new, 0.0025)

    # Numerical 3: ALiBi slopes (H=8)
    slopes = 2.0 ** (-np.arange(1, 9))
    logit_h1 = 3.0 - slopes[0] * 4
    logit_h8 = 3.0 - slopes[7] * 4
    print(f"ALiBi H=8: head1={logit_h1:.4f}, head8={logit_h8:.5f}")
    assert np.isclose(logit_h1, 1.0) and np.isclose(logit_h8, 2.984375)
    print("Ch01-02 verification passed!")


if __name__ == "__main__":
    main()
