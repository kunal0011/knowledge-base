# Chapters 16–18: Structured Probabilistic Models, MCMC & Partition Functions

| Field | Details |
|---|---|
| **Module** | [Deep Learning — Goodfellow, Bengio & Courville](../README.md) |
| **Book Chapters** | Part III, Chapters 16–18 (Structured Probabilistic Models, Monte Carlo Methods, Confronting the Partition Function) |
| **Prerequisites** | [Ch 13–15: Linear Factors & Autoencoders](../Ch13-15-Linear-Factors-Autoencoders-and-Representation/01-Chapter-Notes.md), [Probability](../../AI-Probability-Blitzstein-Hwang-Stat110/README.md) |
| **Companion Lab** | [ch16_18_pgm_partition.py](ch16_18_pgm_partition.py) |
| **Solved Numericals** | [02-Solved-Numericals.md](02-Solved-Numericals.md) |
| **Key Concepts** | Directed vs. undirected graphical models, d-separation, energy-based models, partition function $Z$, Restricted Boltzmann Machines (RBMs), Gibbs sampling, Contrastive Divergence (CD-$k$), NCE |

---

## 1. Chapter Overview & Visual Architecture

Chapters 16–18 formalize structured probabilistic models over high-dimensional variables where exact normalization is intractable. Chapter 16 encodes conditional independencies in directed and undirected graphs; Chapter 17 introduces Markov Chain Monte Carlo (Gibbs sampling, Metropolis-Hastings) to approximate intractable expectations; Chapter 18 confronts the partition function $Z(\mathbf{\theta})$ directly using Contrastive Divergence, Score Matching, and Noise-Contrastive Estimation.

```mermaid
flowchart LR
    EBM["Energy Model: p(x) = exp(-E(x)) / Z"] --> POS["Positive Phase: -grad E(x_data)"]
    EBM --> NEG["Negative Phase: +E_p[grad E(x_model)]"]
    NEG -->|"Intractable Z"| MCMC["Block Gibbs / CD-k Sampling (RBM)"]
    EBM -->|"Bypass Z"| NCE["NCE / Score Matching"]
    POS --> UPD["Parameter Update: theta += eta (Pos + Neg)"]
    MCMC --> UPD
```

---

## 2. Beginner Intuition ("Why This Exists")

- **Graphical Models (Ch 16):** Represent joint distributions over many variables compactly by encoding conditional independencies in a graph. **Directed models (Bayesian networks)** factorize via conditionals $\prod_i p(x_i \mid \text{Pa}(x_i))$; **undirected models (Markov networks / RBMs)** factorize via unnormalized clique potentials $\frac{1}{Z}\prod_c \phi_c(\mathbf{x}_c)$.
- **Monte Carlo & MCMC (Ch 17):** When exact sums or integrals over $p(\mathbf{x})$ are intractable, draw correlated samples using a Markov chain (Gibbs sampling, Metropolis-Hastings).
- **Confronting $Z$ (Ch 18):** In energy-based models $p(\mathbf{x}) = \frac{1}{Z}e^{-E(\mathbf{x})}$, computing $Z$ is #P-hard. We bypass $Z$ using **Contrastive Divergence (CD-$k$)**, **Score Matching**, or **Noise-Contrastive Estimation (NCE)**.

---

## 3. Core Mathematics & Derivations

### 3.1 Energy-Based Models & Log-Likelihood Gradient

Let $p(\mathbf{x}; \mathbf{\theta}) = \frac{1}{Z(\mathbf{\theta})} \exp(-E(\mathbf{x}; \mathbf{\theta}))$ for $\mathbf{x} \in \mathcal{X}^d$ and $\mathbf{\theta} \in \mathbb{R}^p$, where $Z(\mathbf{\theta}) = \sum_{\mathbf{x}} \exp(-E(\mathbf{x}; \mathbf{\theta}))$:

$$
\nabla_{\mathbf{\theta}} \ln p(\mathbf{x}; \mathbf{\theta}) = \underbrace{-\nabla_{\mathbf{\theta}} E(\mathbf{x}; \mathbf{\theta})}_{\text{positive phase (push data down)}} + \underbrace{\mathbb{E}_{\tilde{\mathbf{x}} \sim p(\cdot; \mathbf{\theta})}\!\big[\nabla_{\mathbf{\theta}} E(\tilde{\mathbf{x}}; \mathbf{\theta})\big]}_{\text{negative phase (push model samples up)}}.
$$

### 3.2 Restricted Boltzmann Machine (RBM)

Bipartite undirected graph between visible $\mathbf{v} \in \{0, 1\}^{n_v}$ and hidden $\mathbf{h} \in \{0, 1\}^{n_h}$ with weights $\mathbf{W} \in \mathbb{R}^{n_v \times n_h}$, biases $\mathbf{b} \in \mathbb{R}^{n_v}$, $\mathbf{c} \in \mathbb{R}^{n_h}$ (no intra-layer edges):

$$
E(\mathbf{v}, \mathbf{h}) = -\mathbf{b}^\top \mathbf{v} - \mathbf{c}^\top \mathbf{h} - \mathbf{v}^\top \mathbf{W} \mathbf{h}.
$$

Because there are no $\mathbf{h}-\mathbf{h}$ or $\mathbf{v}-\mathbf{v}$ edges, conditionals factorize completely:

$$
P(h_j = 1 \mid \mathbf{v}) = \sigma(c_j + \mathbf{v}^\top \mathbf{W}_{:,j}), \qquad P(v_i = 1 \mid \mathbf{h}) = \sigma(b_i + \mathbf{W}_{i,:}\mathbf{h}).
$$

**Contrastive Divergence (CD-$k$)** approximates the negative-phase expectation by running just $k$ steps of block Gibbs sampling starting from the training data $\mathbf{v}^{(0)} = \mathbf{x}$.

### 3.3 Noise-Contrastive Estimation (NCE)

Turn density estimation into binary logistic regression distinguishing real data $\mathbf{x} \sim p_{\text{data}}$ from noise $\mathbf{y} \sim p_{\text{noise}}$ (absorbing $-\ln Z$ as a learnable scalar parameter $c \in \mathbb{R}$).

### 3.4 Step-by-Step "Trivial" Details Explained

1. **Why does $\nabla_{\mathbf{\theta}} \ln Z(\mathbf{\theta}) = -\mathbb{E}_{p}[\nabla_{\mathbf{\theta}} E(\mathbf{x})]$?**
   Write $Z = \sum_{\mathbf{x}} e^{-E(\mathbf{x})}$. Then:

$$
\nabla_{\mathbf{\theta}} \ln Z = \frac{1}{Z} \sum_{\mathbf{x}} e^{-E(\mathbf{x})} (-\nabla_{\mathbf{\theta}} E(\mathbf{x})) = -\sum_{\mathbf{x}} \underbrace{\frac{e^{-E(\mathbf{x})}}{Z}}_{p(\mathbf{x})} \nabla_{\mathbf{\theta}} E(\mathbf{x}) = -\mathbb{E}_{p}[\nabla_{\mathbf{\theta}} E(\mathbf{x})].
$$

   Since $\ln p(\mathbf{x}) = -E(\mathbf{x}) - \ln Z$, subtracting $\nabla \ln Z$ gives $-\nabla E(\mathbf{x}) + \mathbb{E}_p[\nabla E(\tilde{\mathbf{x}})]$.
2. **Why is an RBM called "Restricted"?**
   A general Boltzmann Machine allows connections between hidden units and between visible units, making inference slow. Restricting to a **bipartite** graph makes all hidden units conditionally independent given $\mathbf{v}$ (and vice versa), enabling **parallel block Gibbs sampling**!
3. **What is the "Explaining Away" effect in Directed Graphical Models?**
   In a V-structure $A \to C \leftarrow B$ (e.g. `Rain` $\to$ `WetGrass` $\leftarrow$ `Sprinkler`), $A$ and $B$ are independent marginally, but once we observe $C = \text{True}$, $A$ and $B$ become *dependent* (learning it rained lowers the probability the sprinkler was on).

---

## 4. Algorithms, Failure Modes & Edge Cases

### 4.1 Contrastive Divergence (CD-$k$) for RBMs

1. Clamp visible layer to data: $\mathbf{v}^{(0)} \leftarrow \mathbf{x}$.
2. Sample $\mathbf{h}^{(0)} \sim P(\mathbf{h} \mid \mathbf{v}^{(0)})$.
3. For $t = 1, \dots, k$: sample $\mathbf{v}^{(t)} \sim P(\mathbf{v} \mid \mathbf{h}^{(t-1)})$, then $\mathbf{h}^{(t)} \sim P(\mathbf{h} \mid \mathbf{v}^{(t)})$.
4. Update $\mathbf{W} \leftarrow \mathbf{W} + \eta \big(\mathbf{v}^{(0)} P(\mathbf{h} \mid \mathbf{v}^{(0)})^\top - \mathbf{v}^{(k)} P(\mathbf{h} \mid \mathbf{v}^{(k)})^\top\big)$.

### 4.2 Failure Modes & Edge Cases

- **Slow MCMC Mixing Between Modes:** When energy barriers are high, Gibbs chains get trapped in a single mode, causing CD-$k$ to underestimate energy in distant spurious modes (use Persistent CD / PCD to maintain a persistent fantasy chain).
- **High-Variance Importance Sampling:** In Monte Carlo estimators, if proposal $q(\mathbf{x})$ has thinner tails than $p(\mathbf{x})$, importance weights $p(\mathbf{x})/q(\mathbf{x})$ have infinite variance.
- **Weak Noise Proposal in NCE:** If $p_{\text{noise}}$ is trivial to distinguish from $p_{\text{data}}$, the classifier learns nothing about the data manifold; $p_{\text{noise}}$ must overlap with the support of $p_{\text{data}}$.

---

## 5. Lab & Companion Walkthrough

- **Companion Lab ([ch16_18_pgm_partition.py](ch16_18_pgm_partition.py)):** Computes the exact partition function $Z$, state probabilities, and positive/negative phase gradient on a 2-spin energy model, and runs an RBM conditional probability & block Gibbs step.
- **Solved Numericals ([02-Solved-Numericals.md](02-Solved-Numericals.md)):** Works through the 4-state 2-spin partition function ($Z = 6.17232$) and RBM hidden/visible sigmoid probabilities by hand.

---

## 6. Summary, Key Takeaways & Navigation

- **Graphs encode conditional independence:** Directed models factorize causally (with explaining-away at V-structures); undirected models factorize via cliques and require $Z$.
- **Log-likelihood gradients balance two phases:** Positive phase lowers energy on data; negative phase raises energy on model samples.
- **Bipartite structure unlocks parallelism:** RBMs enable exact, parallel block Gibbs updates, making CD-$k$ practical.

← [Previous: Ch 13–15 Linear Factors, Autoencoders & Representations](../Ch13-15-Linear-Factors-Autoencoders-and-Representation/01-Chapter-Notes.md) | [Module Index](../README.md) | [Next: Ch 19–20 Approximate Inference & Deep Generative Models](../Ch19-20-Approximate-Inference-and-Deep-Generative-Models/01-Chapter-Notes.md) →
