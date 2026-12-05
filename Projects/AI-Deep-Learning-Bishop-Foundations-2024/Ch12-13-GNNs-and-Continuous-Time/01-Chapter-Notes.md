# Chapters 12–13: Graph Neural Networks & Continuous-Time Models (Neural ODEs)

| Field | Details |
|---|---|
| **Module** | [Deep Learning — Bishop & Bishop (2024)](../README.md) |
| **Book Chapters** | Chapters 12–13 |
| **Prerequisites** | [Ch 09–11 CNNs & Transformers](../Ch09-11-CNNs-and-Transformers/01-Chapter-Notes.md) |
| **Companion Lab** | [ch12_13_gnn_ode.py](ch12_13_gnn_ode.py) |
| **Solved Numericals** | [02-Solved-Numericals.md](02-Solved-Numericals.md) |
| **Key Concepts** | Permutation Equivariance, Message Passing, GCN, GAT, Neural ODEs, Adjoint Sensitivity |

---

## 1. Chapter Overview & Visual Architecture

Chapters 12–13 generalize neural architectures along two orthogonal axes: **irregular discrete topology** (Graph Neural Networks) and **continuous depth** (Neural Ordinary Differential Equations). GNNs replace fixed spatial grids with permutation-equivariant neighborhood message passing, while Neural ODEs take the ResNet residual limit $\Delta t \to 0$ to parameterize a continuous vector field with $O(1)$-memory adjoint backpropagation.

```mermaid
flowchart LR
    subgraph GNN["GNN Message Passing (Ch 12)"]
        H["Node Features H^(l) (N x d)"] --> Msg["Neighborhood Messages + Self-Loops A~"]
        Msg --> Agg["Symmetric Norm D~^(-1/2) A~ D~^(-1/2)"]
        Agg --> Hnext["Updated Features H^(l+1) (N x d')"]
    end
    subgraph NODE["Neural ODE Continuous Depth (Ch 13)"]
        Z0["Initial State z(0)"] --> Solver["ODE Solver: z(T) = z(0) + int f(z,t,theta) dt"]
        Solver --> ZT["Output z(T)"]
        ZT -- "Adjoint a(T) = dL/dz(T)" --> Adj["Backward Adjoint ODE (O(1) Memory)"]
    end
```

---

## 2. Beginner Intuition

- **GNNs (Ch 12):** Graphs have no canonical node ordering. If you renumber nodes $1, 2, 3 \to 3, 1, 2$, a GNN must produce the **exact same permuted outputs** (**permutation equivariance** for node predictions, **permutation invariance** for graph predictions).
- **Neural ODEs (Ch 13):** A ResNet step $\mathbf{z}_{t+1} = \mathbf{z}_t + \mathbf{f}(\mathbf{z}_t, \theta)$ looks like Euler's method with step size $\Delta t = 1$. Taking $\Delta t \to 0$ turns discrete layers into a continuous differential equation $\frac{d\mathbf{z}(t)}{dt} = \mathbf{f}(\mathbf{z}(t), t, \theta)$.

---

## 3. Core Mathematics & Derivations

### 3.1 Message Passing & Graph Convolutional Networks (GCN)
For a graph with $N$ nodes, adjacency matrix $\mathbf{A} \in \{0,1\}^{N \times N}$, and node feature matrix $\mathbf{H}^{(l)} \in \mathbb{R}^{N \times d_l}$, a general message-passing layer updates node $i$ using its neighbors $\mathcal{N}(i)$:

$$
\mathbf{h}_i^{(l+1)} = \phi\!\left(\mathbf{h}_i^{(l)},\; \bigoplus_{j \in \mathcal{N}(i)} \psi(\mathbf{h}_i^{(l)}, \mathbf{h}_j^{(l)})\right),
$$

where $\bigoplus$ is a permutation-invariant aggregator ($\sum$, $\text{mean}$, $\max$).
In **Kipf & Welling GCN**, let $\tilde{\mathbf{A}} = \mathbf{A} + \mathbf{I}_N$ (add self-loops) and $\tilde{\mathbf{D}}_{ii} = \sum_j \tilde{\mathbf{A}}_{ij}$:

$$
\mathbf{H}^{(l+1)} = \sigma\!\left(\tilde{\mathbf{D}}^{-1/2} \tilde{\mathbf{A}} \tilde{\mathbf{D}}^{-1/2} \mathbf{H}^{(l)} \mathbf{W}^{(l)}\right), \qquad \mathbf{W}^{(l)} \in \mathbb{R}^{d_l \times d_{l+1}}.
$$

### 3.2 Graph Attention Networks (GAT)
Compute attention coefficients $e_{ij} = \text{LeakyReLU}\big(\mathbf{a}^\top [\mathbf{W}\mathbf{h}_i \,\Vert\, \mathbf{W}\mathbf{h}_j]\big)$ only for $j \in \mathcal{N}(i) \cup \{i\}$ (where $\mathbf{W} \in \mathbb{R}^{d' \times d}$ and $\mathbf{a} \in \mathbb{R}^{2d'}$), normalize with softmax over $j$, and aggregate.

### 3.3 Neural ODEs & Adjoint Sensitivity
For state $\mathbf{z}(t) \in \mathbb{R}^D$:

$$
\mathbf{z}(T) = \mathbf{z}(0) + \int_0^T \mathbf{f}(\mathbf{z}(t), t, \theta)\,dt.
$$

Instead of storing every intermediate ODE solver step for backprop ($O(L)$ memory), the **adjoint state** $\mathbf{a}(t) = \frac{\partial \mathcal{L}}{\partial \mathbf{z}(t)} \in \mathbb{R}^D$ satisfies a backward ODE:

$$
\frac{d\mathbf{a}(t)}{dt} = -\left(\frac{\partial \mathbf{f}}{\partial \mathbf{z}}\right)^\top \mathbf{a}(t), \qquad \frac{d\mathcal{L}}{d\theta} = -\int_T^0 \left(\frac{\partial \mathbf{f}}{\partial \theta}\right)^\top \mathbf{a}(t)\,dt,
$$

giving $O(1)$ memory cost in depth!

### 3.4 Step-by-Step "Trivial" Details Explained
1. **Why symmetric normalization $\tilde{\mathbf{D}}^{-1/2}\tilde{\mathbf{A}}\tilde{\mathbf{D}}^{-1/2}$ instead of $\tilde{\mathbf{D}}^{-1}\tilde{\mathbf{A}}$?**
   $\tilde{\mathbf{D}}^{-1}\tilde{\mathbf{A}}$ is a random-walk row-stochastic matrix, which is asymmetric and downweights high-degree senders only by receiver degree. Symmetric normalization $\frac{1}{\sqrt{\tilde{d}_i \tilde{d}_j}}$ keeps the propagation matrix symmetric (real eigenvalues!) and scales edges by the geometric mean of *both* endpoints' degrees.
2. **Why is a GCN layer just a 1-hop neighborhood average?**
   Row $i$ of $\tilde{\mathbf{D}}^{-1/2}\tilde{\mathbf{A}}\tilde{\mathbf{D}}^{-1/2}\mathbf{H}$ is literally $\sum_{j \in \mathcal{N}(i)\cup\{i\}} \frac{1}{\sqrt{\tilde{d}_i \tilde{d}_j}} \mathbf{h}_j$ — a weighted sum of node $i$'s own features and its direct neighbors. Stacking $L$ layers reaches $L$-hop neighbors.
3. **Why does over-smoothing happen in deep GNNs?**
   Repeatedly multiplying by the normalized adjacency matrix acts like repeated local averaging (diffusion), causing all node embeddings in a connected component to converge toward the same stationary vector!

---

## 4. Algorithms, Failure Modes & Edge Cases

### Adjoint ODE Backpropagation vs. Discretize-Then-Optimize
In practice, reversing an adaptive ODE solver numerically can accumulate **trajectory drift** if $\mathbf{f}$ is stiff or non-Lipschitz, causing inaccurate gradients. When memory permits, checkpointing or **discretize-then-optimize** (backpropagating through RK4 steps) yields exact gradients for the discrete solver.

### Common Failure Modes
- **GNN Over-Smoothing & Over-Squashing:** Deep GCNs ($L \ge 6$) collapse node features to a low-rank subspace (over-smoothing), while tree-like bottlenecks compress exponentially many $L$-hop messages into a fixed-size vector (over-squashing). Mitigate with residual connections, PairNorm, or graph rewiring.
- **1-WL Expressiveness Ceiling:** Standard message-passing GNNs are at most as expressive as the 1-Weisfeiler-Lehman graph isomorphism test and cannot distinguish certain non-isomorphic regular graphs (e.g., two triangles vs. a hexagon).
- **Stiff Neural ODEs:** If the learned vector field $\mathbf{f}$ has large negative eigenvalues, adaptive solvers (Dormand-Prince) shrink step sizes $\Delta t \to 0$, causing training to stall. Regularize Jacobian norms or use kinetic-energy penalties.

---

## 5. Lab & Companion Walkthrough

- **Solved Numericals ([02-Solved-Numericals.md](02-Solved-Numericals.md)):** Works through (1) one GCN propagation step on a 3-node path graph with symmetric normalization, and (2) Euler integration of a linear Neural ODE compared against its exact exponential solution.
- **Python Verification Lab ([ch12_13_gnn_ode.py](ch12_13_gnn_ode.py)):** Verifies the GCN hidden state `h1` on the 3-node path graph and compares `Euler(10)` and `RK4(10)` against the `Exact` analytical ODE solution.

---

## 6. Summary & Key Takeaways

- **Symmetry dictates architecture:** Graphs require permutation-equivariant message passing; symmetric normalization $\tilde{\mathbf{D}}^{-1/2}\tilde{\mathbf{A}}\tilde{\mathbf{D}}^{-1/2}$ keeps spectral properties clean.
- **Depth has a diffusion cost in GNNs:** Too many message-passing hops cause over-smoothing.
- **ResNets are Euler-discretized ODEs:** Continuous-time Neural ODEs trade discrete layers for adaptive ODE solvers.
- **Adjoint sensitivity trades compute for memory:** Solving the backward adjoint ODE achieves $O(1)$ memory in depth, provided trajectories remain numerically stable.

---
← [Previous: Ch 09–11 CNNs & Transformers](../Ch09-11-CNNs-and-Transformers/01-Chapter-Notes.md) | [Module Index](../README.md) | [Next: Ch 14–16 Latent Variables, GANs & Flows →](../Ch14-16-Latent-Variables-GANs-and-Flows/01-Chapter-Notes.md)
