"""CLRS & Roughgarden Ch 1 Lab: Karatsuba Multiplication & MergeSort Inversion Count."""


def karatsuba(x: int, y: int) -> int:
    if x < 10 or y < 10:
        return x * y
    n = max(len(str(x)), len(str(y)))
    m = n // 2
    base = 10**m
    a, b = divmod(x, base)
    c, d = divmod(y, base)
    ac = karatsuba(a, c)
    bd = karatsuba(b, d)
    ad_bc = karatsuba(a + b, c + d) - ac - bd
    return ac * (10 ** (2 * m)) + ad_bc * base + bd


def sort_count_inversions(arr: list[int]) -> tuple[list[int], int]:
    if len(arr) <= 1:
        return arr, 0
    mid = len(arr) // 2
    left, inv_l = sort_count_inversions(arr[:mid])
    right, inv_r = sort_count_inversions(arr[mid:])
    merged, inv_split = [], 0
    i = j = 0
    while i < len(left) and j < len(right):
        if left[i] <= right[j]:
            merged.append(left[i])
            i += 1
        else:
            merged.append(right[j])
            inv_split += len(left) - i
            j += 1
    merged.extend(left[i:])
    merged.extend(right[j:])
    return merged, inv_l + inv_r + inv_split


def main() -> None:
    prod = karatsuba(12345678, 87654321)
    assert prod == 12345678 * 87654321
    sorted_a, inv = sort_count_inversions([2, 4, 1, 3, 5])
    print(f"Karatsuba OK, sorted={sorted_a}, inversions={inv}")
    assert sorted_a == [1, 2, 3, 4, 5] and inv == 3
    print("Ch01 verification passed!")


if __name__ == "__main__":
    main()
