"""Cover & Thomas Ch 5 Lab: Kraft Inequality, Huffman Coding & Cross-Entropy."""
import heapq
import numpy as np


def verify_ch05() -> None:
    probs = [0.35, 0.25, 0.20, 0.12, 0.08]
    H = float(-np.sum([p * np.log2(p) for p in probs]))
    heap = [(p, i, {i: 0}) for i, p in enumerate(probs)]
    heapq.heapify(heap)
    uid = len(probs)
    while len(heap) > 1:
        p1, _, d1 = heapq.heappop(heap)
        p2, _, d2 = heapq.heappop(heap)
        merged = {k: v + 1 for k, v in {**d1, **d2}.items()}
        heapq.heappush(heap, (p1 + p2, uid, merged))
        uid += 1
    lengths = heap[0][2]
    kraft = sum(2.0 ** (-l) for l in lengths.values())
    avg_len = sum(probs[i] * lengths[i] for i in range(len(probs)))
    assert np.isclose(kraft, 1.0)
    assert H <= avg_len < H + 1.0
    assert np.isclose(avg_len, 2.20)
    print(f"[PASS] Cover Ch 5: Huffman L={avg_len:.2f} vs H={H:.4f} bits, Kraft={kraft:.2f}")


if __name__ == "__main__":
    verify_ch05()
