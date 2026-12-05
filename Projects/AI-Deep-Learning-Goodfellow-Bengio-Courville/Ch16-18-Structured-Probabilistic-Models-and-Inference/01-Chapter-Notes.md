# Chapters 16–18: Structured Probabilistic Models, MCMC & Partition Functions

## 1. Beginner Intuition
- **Graphical Models (Ch 16):** Represent joint distributions over many variables compactly by encoding conditional independencies in a graph. **Directed models (Bayesian networks)** factorize via conditionals $\prod_i p(x_i \mid \text{Pa}(x_i))$; **undirected models (Markov networks / RBMs)** factorize via unnormalized clique potentials $\frac{1}{Z}\prod_c \phi_c(\mathbf{x}_c)$.
- **Monte Carlo & MCMC (Ch 17):** When exact sums/integrals over $p(\mathbf{x})$ are intractable, draw correlated samples using a Markov chain (Gibbs sampling, Metropolis-Hastings).
- **Confronting $Z$ (Ch 18):** In energy-based models $p(\mathbf{x}) = \frac{1}{Z}e^{-E(\mathbf{x})}$, computing $Z$ is #P-hard. We bypass $Z$ using **Contrastive Divergence (CD-$k$)**, **Score Matching**, or **Noise-Contrastive Estimation (NCE)**.

## 2. Core Mathematics

### 2.1 Energy-Based Models & Log-Likelihood Gradient
Let $p(\mathbf{x}; \boldsymbol{\theta}) = \frac{1}{Z(\boldsymbol{\theta})} \exp(-E(\mathbf{x}; \boldsymbol{\theta}))$, where $Z(\boldsymbol{\theta}) = \sum_{\mathbf{x}} \exp(-E(\mathbf{x}; \boldsymbol{\theta}))$:
$$\nabla_{\boldsymbol{\theta}} \ln p(\mathbf{x}; \boldsymbol{\theta}) = \underbrace{-\nabla_{\boldsymbol{\theta}} E(\mathbf{x}; \boldsymbol{\theta})}_{\text{positive phase (push data down)}} + \underbrace{\mathbb{E}_{\tilde{\mathbf{x}} \sim p(\cdot; \boldsymbol{\theta})}\!\big[\nabla_{\boldsymbol{\theta}} E(\tilde{\mathbf{x}}; \boldsymbol{\theta})\big]}_{\text{negative phase (push model samples up)}}.$$

### 2.2 Restricted Boltzmann Machine (RBM)
Bipartite undirected graph between visible $\mathbf{v}$ and hidden $\mathbf{h}$ (no intra-layer edges!):
$$E(\mathbf{v}, \mathbf{h}) = -\mathbf{b}^\top \mathbf{v} - \mathbf{c}^\top \mathbf{h} - \mathbf{v}^\top \mathbf{W} \mathbf{h}.$$
Because there are no $\mathbf{h}-\mathbf{h}$ or $\mathbf{v}-\mathbf{v}$ edges, conditionals factorize completely:
$$P(h_j = 1 \mid \mathbf{v}) = \sigma(c_j + \mathbf{v}^\top \mathbf{W}_{:,j}), \qquad P(v_i = 1 \mid \mathbf{h}) = \sigma(b_i + \mathbf{W}_{i,:}\mathbf{h}).$$
**Contrastive Divergence (CD-$k$)** approximates the negative-phase expectation by running just $k$ steps of block Gibbs sampling starting from the training data $\mathbf{v}^{(0)} = \mathbf{x}$.

### 2.3 Noise-Contrastive Estimation (NCE)
Turn density estimation into binary logistic regression distinguishing real data $\mathbf{x} \sim p_{\text{data}}$ from noise $\mathbf{y} \sim p_{\text{noise}}$ (absorbing $\ln Z$ as a learnable scalar parameter $c$!).

---

## 3. Step-by-Step "Trivial" Details Explained
1. **Why does $\nabla_{\boldsymbol{\theta}} \ln Z(\boldsymbol{\theta}) = -\mathbb{E}_{p}[\nabla_{\boldsymbol{\theta}} E(\mathbf{x})]$?**
   Write $Z = \sum_{\mathbf{x}} e^{-E(\mathbf{x})}$. Then:
   $$\nabla_{\boldsymbol{\theta}} \ln Z = \frac{1}{Z} \sum_{\mathbf{x}} e^{-E(\mathbf{x})} (-\nabla_{\boldsymbol{\theta}} E(\mathbf{x})) = -\sum_{\mathbf{x}} \underbrace{\frac{e^{-E(\mathbf{x})}}{Z}}_{p(\mathbf{x})} \nabla_{\boldsymbol{\theta}} E(\mathbf{x}) = -\mathbb{E}_{p}[\nabla_{\boldsymbol{\theta}} E(\mathbf{x})].$$
   Since $\ln p(\mathbf{x}) = -E(\mathbf{x}) - \ln Z$, subtracting $\nabla \ln Z$ gives $-\nabla E(\mathbf{x}) + \mathbb{E}_p[\nabla E(\tilde{\mathbf{x}})]$.
2. **Why is an RBM called "Restricted"?**
   A general Boltzmann Machine allows connections between hidden units and between visible units, making inference slow. Restricting to a **bipartite** graph makes all hidden units conditionally independent given $\mathbf{v}$ (and vice versa), enabling **parallel block Gibbs sampling**!
3. **What is the "Explaining Away" effect in Directed Graphical Models?**
   In a V-structure $A \to C \leftarrow B$ (e.g. `Rain` $\to$ `WetGrass` $\leftarrow$ `Sprinkler`), $A$ and $B$ are independent marginally, but once we observe $C = \text{True}$, $A$ and $B$ become *dependent* (learning it rained lowers the probability the sprinkler was on).
