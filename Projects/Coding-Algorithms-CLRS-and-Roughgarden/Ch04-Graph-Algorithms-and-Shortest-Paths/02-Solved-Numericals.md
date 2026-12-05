# Chapter 4: Solved Numericals

## Numerical 1: Dijkstra Trace on a 4-Node Weighted Graph
Edges: $0 \xrightarrow{1} 1$, $0 \xrightarrow{4} 2$, $1 \xrightarrow{2} 2$, $1 \xrightarrow{6} 3$, $2 \xrightarrow{3} 3$.
Start at $s = 0$: `d = [0, inf, inf, inf]`:
1. Pop `0` ($d=0$): relax `1` ($d[1]=1$), `2` ($d[2]=4$).
2. Pop `1` ($d=1$): relax `2` ($\min(4, 1+2)=3$), `3` ($d[3]=7$).
3. Pop `2` ($d=3$): relax `3` ($\min(7, 3+3)=6$).
4. Pop `3` ($d=6$).
Final shortest distances from `0`: `[0, 1, 3, 6]`.

## Numerical 2: Kruskal's MST on the Same Undirected Graph
Sorted edges: `(0,1,1)`, `(1,2,2)`, `(2,3,3)`, `(0,2,4)`, `(1,3,6)`:
1. Add `(0,1)` weight $1$.
2. Add `(1,2)` weight $2$.
3. Add `(2,3)` weight $3$ (now $3 = V-1$ edges, all $4$ vertices connected!).
Total MST weight $= 1 + 2 + 3 = 6$.
