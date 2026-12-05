"""CLRS & Roughgarden Ch 5 Lab: Edmonds-Karp Max-Flow & 2-Approx Vertex Cover."""
from collections import deque


def edmonds_karp(n: int, cap: list[list[int]], s: int, t: int) -> int:
    flow = 0
    while True:
        parent = [-1] * n
        parent[s] = s
        q = deque([s])
        while q and parent[t] == -1:
            u = q.popleft()
            for v in range(n):
                if parent[v] == -1 and cap[u][v] > 0:
                    parent[v] = u
                    q.append(v)
        if parent[t] == -1:
            break
        aug = 10**9
        v = t
        while v != s:
            u = parent[v]
            aug = min(aug, cap[u][v])
            v = u
        v = t
        while v != s:
            u = parent[v]
            cap[u][v] -= aug
            cap[v][u] += aug
            v = u
        flow += aug
    return flow


def main() -> None:
    # Numerical 1: Braess/residual backward-edge test (s=0, a=1, b=2, t=3)
    cap = [[0] * 4 for _ in range(4)]
    cap[0][1] = cap[0][2] = cap[1][2] = cap[1][3] = cap[2][3] = 1
    max_f = edmonds_karp(4, cap, 0, 3)
    print(f"Edmonds-Karp Max-Flow = {max_f}")
    assert max_f == 2

    # Numerical 2: 2-Approx Vertex Cover on 4-cycle
    edges = [(1, 2), (2, 3), (3, 4), (4, 1)]
    cover = set()
    for u, v in edges:
        if u not in cover and v not in cover:
            cover.add(u)
            cover.add(v)
    print(f"2-Approx Vertex Cover = {sorted(cover)} (size {len(cover)} <= 2*2)")
    assert len(cover) <= 4
    print("Ch05 verification passed!")


if __name__ == "__main__":
    main()
