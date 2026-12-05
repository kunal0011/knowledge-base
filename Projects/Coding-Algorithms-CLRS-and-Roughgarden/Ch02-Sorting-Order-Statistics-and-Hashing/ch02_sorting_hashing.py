"""CLRS & Roughgarden Ch 2 Lab: Randomized Quickselect O(n) & Bloom Filter FP Rate."""
import math
import random


def quickselect(arr: list[int], k: int, rng: random.Random) -> int:
    if len(arr) == 1:
        return arr[0]
    pivot = rng.choice(arr)
    lows = [x for x in arr if x < pivot]
    pivots = [x for x in arr if x == pivot]
    highs = [x for x in arr if x > pivot]
    if k < len(lows):
        return quickselect(lows, k, rng)
    if k < len(lows) + len(pivots):
        return pivot
    return quickselect(highs, k - len(lows) - len(pivots), rng)


def main() -> None:
    rng = random.Random(42)
    arr = [7, 2, 9, 4, 1, 6]
    val = quickselect(arr, 2, rng)
    print(f"3rd smallest (k=2) = {val}")
    assert val == 4

    # Numerical 2: Bloom filter false positive rate
    n, m = 1000, 10000
    k = round((m / n) * math.log(2))
    fp_rate = (1.0 - math.exp(-k * n / m)) ** k
    print(f"Bloom k={k}, FP rate = {fp_rate:.5f}")
    assert k == 7 and abs(fp_rate - 0.00819) < 1e-4
    print("Ch02 verification passed!")


if __name__ == "__main__":
    main()
