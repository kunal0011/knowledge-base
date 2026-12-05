# Chapters 12–13: Graph Neural Networks & Continuous-Time Models (Neural ODEs)

## 1. Beginner Intuition
- **GNNs (Ch 12):** Graphs have no canonical node ordering! If you renumber nodes $1, 2, 3 \to 3, 1, 2$, a GNN must produce the **exact same permuted outputs** (**permutation equivariance** for node predictions, **permutation invariance** for graph predictions).
- **Neural ODEs (Ch 13):** A ResNet step $\mathbf{z}_{t+1} = \mathbf{z}_t + \mathbf{f}(\mathbf{z}_t, \theta)$ looks like Euler's method with step size $\Delta t = 1$! Taking $\Delta t \to 0$ turns discrete layers into a continuous differential equation $\frac{d\mathbf{z}(t)}{dt} = \mathbf{f}(\mathbf{z}(t), t, \theta)$.

## 2. Core Mathematics

### 2.1 Message Passing & Graph Convolutional Networks (GCN)
A general message-passing layer updates node $i$ using its neighbors $\mathcal{N}(i)$:
$$\mathbf{h}_i^{(l+1)} = \phi\!\left(\mathbf{h}_i^{(l)},\; \bigoplus_{j \in \mathcal{N}(i)} \psi(\mathbf{h}_i^{(l)}, \mathbf{h}_j^{(l)})\right),$$
where $\bigoplus$ is a permutation-invariant aggregator ($\sum$, $\text{mean}$, $\max$).
In **Kipf & Welling GCN**, let $\tilde{\mathbf{A}} = \mathbf{A} + \mathbf{I}$ (add self-loops) and $\tilde{\mathbf{D}}_{ii} = \sum_j \tilde{\mathbf{A}}_{ij}$:
$$\mathbf{H}^{(l+1)} = \sigma\!\left(\tilde{\mathbf{D}}^{-1/2} \tilde{\mathbf{A}} \tilde{\mathbf{D}}^{-1/2} \mathbf{H}^{(l)} \mathbf{W}^{(l)}\right).$$

### 2.2 Graph Attention Networks (GAT)
Compute attention coefficients $e_{ij} = \text{LeakyReLU}(\mathbf{a}^\top [\mathbf{W}\mathbf{h}_i \,\|\, \mathbf{W}\mathbf{h}_j])$ only for $j \in \mathcal{N}(i) \cup \{i\}$, normalize with softmax over $j$, and aggregate.

### 2.3 Neural ODEs & Adjoint Sensitivity
$$\mathbf{z}(T) = \mathbf{z}(0) + \int_0^T \mathbf{f}(\mathbf{z}(t), t, \theta)\,dt.$$
Instead of storing every intermediate ODE solver step for backprop ($O(L)$ memory), the **adjoint state** $\mathbf{a}(t) = \frac{\partial \mathcal{L}}{\partial \mathbf{z}(t)}$ satisfies a backward ODE:
$$\frac{d\mathbf{a}(t)}{dt} = -\mathbf{a}(t)^\top \frac{\partial \mathbf{f}}{\partial \mathbf{z}}, \qquad \frac{d\mathcal{L}}{d\theta} = -\int_T^0 \mathbf{a}(t)^\top \frac{\partial \mathbf{f}}{\partial \theta}\,dt,$$
giving $O(1)$ memory cost in depth!

---

## 3. Step-by-Step "Trivial" Details Explained
1. **Why symmetric normalization $\tilde{\mathbf{D}}^{-1/2}\tilde{\mathbf{A}}\tilde{\mathbf{D}}^{-1/2}$ instead of $\tilde{\mathbf{D}}^{-1}\tilde{\mathbf{A}}$?**
   $\tilde{\mathbf{D}}^{-1}\tilde{\mathbf{A}}$ is a random-walk row-stochastic matrix, which is asymmetric and downweights high-degree senders only by receiver degree. Symmetric normalization $\frac{1}{\sqrt{\tilde{d}_i \tilde{d}_j}}$ keeps the propagation matrix symmetric (real eigenvalues!) and scales edges by the geometric mean of *both* endpoints' degrees.
2. **Why is a GCN layer just a 1-hop neighborhood average?**
   Row $i$ of $\tilde{\mathbf{D}}^{-1/2}\tilde{\mathbf{A}}\tilde{\mathbf{D}}^{-1/2}\mathbf{H}$ is literally $\sum_{j \in \mathcal{N}(i)\cup\{i\}} \frac{1}{\sqrt{\tilde{d}_i \tilde{d}_j}} \mathbf{h}_j$ — a weighted sum of node $i$'s own features and its direct neighbors. Stacking $L$ layers reaches $L$-hop neighbors.
3. **Why does over-smoothing happen in deep GNNs?**
   Repeatedly multiplying by the normalized adjacency matrix acts like repeated local averaging (diffusion), causing all node embeddings in a connected component to converge toward the same stationary vector!
