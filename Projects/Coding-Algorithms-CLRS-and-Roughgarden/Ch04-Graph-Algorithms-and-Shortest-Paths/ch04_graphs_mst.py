"""CLRS & Roughgarden Ch 4 Lab: Dijkstra, Bellman-Ford Negative Cycle & Kruskal MST."""
import heapq


def dijkstra(n: int, adj: dict[int, list[tuple[int, int]]], src: int) -> list[int]:
    dist = [10**9] * n
    dist[src] = 0
    pq = [(0, src)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist[u]:
            continue
        for v, w in adj.get(u, []):
            if d + w < dist[v]:
                dist[v] = d + w
                heapq.heappush(pq, (dist[v], v))
    return dist


def bellman_ford(n: int, edges: list[tuple[int, int, int]], src: int) -> tuple[list[int], bool]:
    dist = [10**9] * n
    dist[src] = 0
    for _ in range(n - 1):
        for u, v, w in edges:
            if dist[u] < 10**9 and dist[u] + w < dist[v]:
                dist[v] = dist[u] + w
    has_neg_cycle = any(dist[u] < 10**9 and dist[u] + w < dist[v] for u, v, w in edges)
    return dist, has_neg_cycle


def kruskal_mst(n: int, edges: list[tuple[int, int, int]]) -> int:
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    total = 0
    for w, u, v in sorted(edges):
        ru, rv = find(u), find(v)
        if ru != rv:
            parent[ru] = rv
            total += w
    return total


def main() -> None:
    adj = {0: [(1, 1), (2, 4)], 1: [(2, 2), (3, 6)], 2: [(3, 3)]}
    dist = dijkstra(4, adj, 0)
    bf_edges = [(0, 1, 1), (0, 2, 4), (1, 2, 2), (1, 3, 6), (2, 3, 3)]
    bf_dist, neg_cyc = bellman_ford(4, bf_edges, 0)
    edges = [(1, 0, 1), (4, 0, 2), (2, 1, 2), (6, 1, 3), (3, 2, 3)]
    mst_w = kruskal_mst(4, edges)
    print(f"Dijkstra={dist}, Bellman-Ford={bf_dist} (neg_cyc={neg_cyc}), MST={mst_w}")
    assert dist == [0, 1, 3, 6] and bf_dist == dist and not neg_cyc and mst_w == 6

    # Negative cycle check
    _, has_neg = bellman_ford(3, [(0, 1, 1), (1, 2, -3), (2, 0, 1)], 0)
    assert has_neg
    print("Ch04 verification passed!")


if __name__ == "__main__":
    main()
