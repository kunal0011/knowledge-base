"""CLRS & Roughgarden Ch 3 Lab: 0/1 Knapsack DP, LCS, and Huffman Coding."""
import heapq


def knapsack_01(weights: list[int], values: list[int], W: int) -> int:
    dp = [0] * (W + 1)
    for w, v in zip(weights, values):
        for c in range(W, w - 1, -1):
            dp[c] = max(dp[c], v + dp[c - w])
    return dp[W]


def huffman_avg_len(probs: list[float]) -> float:
    heap = [[p, [0]] for p in probs]
    for i, item in enumerate(heap):
        item[1] = [(i, 0)]
    heapq.heapify(heap)
    while len(heap) > 1:
        p1, leaves1 = heapq.heappop(heap)
        p2, leaves2 = heapq.heappop(heap)
        combined = [(idx, d + 1) for idx, d in leaves1 + leaves2]
        heapq.heappush(heap, [p1 + p2, combined])
    _, final_leaves = heap[0]
    return sum(probs[idx] * d for idx, d in final_leaves)


def main() -> None:
    ans = knapsack_01([2, 3, 4], [3, 4, 5], 5)
    avg_len = huffman_avg_len([0.45, 0.25, 0.15, 0.15])
    print(f"Knapsack(W=5)={ans}, Huffman avg len={avg_len:.2f} bits")
    assert ans == 7 and abs(avg_len - 1.85) < 1e-9
    print("Ch03 verification passed!")


if __name__ == "__main__":
    main()
