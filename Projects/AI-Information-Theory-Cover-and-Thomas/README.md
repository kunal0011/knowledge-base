# Elements of Information Theory — Cover & Thomas (2nd Ed.)

> **Reference:** Thomas M. Cover & Joy A. Thomas, *Elements of Information Theory* (2nd Ed., Wiley-Interscience, 2006)  
> **Style:** Deep beginner-first intuition, exact mathematical derivations, **"Step-by-Step 'Trivial' Details Explained"**, multi-variety solved numericals, executable Python verification labs, and direct bridges to **Cross-Entropy Loss, Perplexity, VAEs (ELBO), and RLHF/GRPO KL Penalties**.

---

## Module Architecture (Chapters 1–17)

| Mod | Book Chapters | Core Information-Theoretic & ML Topics | Notes | Numericals | Python Lab |
| :---: | :--- | :--- | :---: | :---: | :---: |
| **01** | **Ch 1–2: Entropy, KL & Mutual Info** | $H(X)$, $H(Y\mid X)$, Chain Rules, $D(p\|q)$, Gibbs' Inequality, $I(X;Y)$, DPI, Fano's Inequality | [Notes](Ch01-02-Entropy-KL-and-Mutual-Information/01-Chapter-Notes.md) | [Numericals](Ch01-02-Entropy-KL-and-Mutual-Information/02-Solved-Numericals.md) | [ch01_02_entropy_kl.py](Ch01-02-Entropy-KL-and-Mutual-Information/ch01_02_entropy_kl.py) |
| **02** | **Ch 3: Asymptotic Equipartition (AEP)** | Law of Large Numbers for $-\frac{1}{n}\log p(X^n)$, Typical Set $A_\epsilon^{(n)}$, Size $\approx 2^{nH}$ | [Notes](Ch03-Asymptotic-Equipartition-Property/01-Chapter-Notes.md) | [Numericals](Ch03-Asymptotic-Equipartition-Property/02-Solved-Numericals.md) | [ch03_aep.py](Ch03-Asymptotic-Equipartition-Property/ch03_aep.py) |
| **03** | **Ch 4: Entropy Rates of Processes** | Stationary processes, Markov chain entropy rate $H(X_2 \mid X_1)$, 2nd Law of Thermodynamics | [Notes](Ch04-Entropy-Rates-of-Stochastic-Processes/01-Chapter-Notes.md) | [Numericals](Ch04-Entropy-Rates-of-Stochastic-Processes/02-Solved-Numericals.md) | [ch04_entropy_rates.py](Ch04-Entropy-Rates-of-Stochastic-Processes/ch04_entropy_rates.py) |
| **04** | **Ch 5: Data Compression & Source Coding** | Kraft–McMillan, Prefix codes, Huffman optimal coding, Cross-Entropy $H(p, q) = H(p) + D(p\|q)$ | [Notes](Ch05-Data-Compression-and-Source-Coding/01-Chapter-Notes.md) | [Numericals](Ch05-Data-Compression-and-Source-Coding/02-Solved-Numericals.md) | [ch05_compression.py](Ch05-Data-Compression-and-Source-Coding/ch05_compression.py) |
| **05** | **Ch 6: Gambling & Kelly Criterion** | Horse race, Kelly betting $b^* = p$, doubling rate, value of side info $I(X; Y)$ | [Notes](Ch06-Gambling-and-Data-Compression-Kelly/01-Chapter-Notes.md) | [Numericals](Ch06-Gambling-and-Data-Compression-Kelly/02-Solved-Numericals.md) | [ch06_kelly.py](Ch06-Gambling-and-Data-Compression-Kelly/ch06_kelly.py) |
| **06** | **Ch 7: Channel Capacity** | DMC, $C = \max_{p(x)} I(X; Y)$, BSC, BEC, Jointly Typical Sets, Channel Coding Theorem | [Notes](Ch07-Channel-Capacity-and-Coding-Theorem/01-Chapter-Notes.md) | [Numericals](Ch07-Channel-Capacity-and-Coding-Theorem/02-Solved-Numericals.md) | [ch07_capacity.py](Ch07-Channel-Capacity-and-Coding-Theorem/ch07_capacity.py) |
| **07** | **Ch 8: Differential Entropy** | $h(X) = -\int f \log f$, Gaussian max-entropy $\frac{1}{2}\ln(2\pi e \sigma^2)$, Continuous KL & MI | [Notes](Ch08-Differential-Entropy/01-Chapter-Notes.md) | [Numericals](Ch08-Differential-Entropy/02-Solved-Numericals.md) | [ch08_diff_entropy.py](Ch08-Differential-Entropy/ch08_diff_entropy.py) |
| **08** | **Ch 9–10: Gaussian Channel & Rate-Distortion** | AWGN $C = \frac{1}{2}\log(1 + P/N)$, **Water-Filling**, Rate-Distortion $R(D)$ | [Notes](Ch09-10-Gaussian-Channel-and-Rate-Distortion/01-Chapter-Notes.md) | [Numericals](Ch09-10-Gaussian-Channel-and-Rate-Distortion/02-Solved-Numericals.md) | [ch09_10_awgn_rd.py](Ch09-10-Gaussian-Channel-and-Rate-Distortion/ch09_10_awgn_rd.py) |
| **09** | **Ch 11–12: Large Deviations & MaxEnt** | Types, Sanov's Theorem, Stein's Lemma, **Maximum Entropy**, **KL Pythagorean Theorem** | [Notes](Ch11-12-Large-Deviations-and-MaxEnt/01-Chapter-Notes.md) | [Numericals](Ch11-12-Large-Deviations-and-MaxEnt/02-Solved-Numericals.md) | [ch11_12_sanov_maxent.py](Ch11-12-Large-Deviations-and-MaxEnt/ch11_12_sanov_maxent.py) |
| **10** | **Ch 13–17: Complexity, Network IT & ML/RLHF** | Kolmogorov complexity, Lempel-Ziv, **LLM Perplexity, VAE ELBO, RLHF/GRPO Gibbs Policy** | [Notes](Ch13-17-Network-Info-Theory-and-ML-Bridges/01-Chapter-Notes.md) | [Numericals](Ch13-17-Network-Info-Theory-and-ML-Bridges/02-Solved-Numericals.md) | [ch13_17_ml_bridges.py](Ch13-17-Network-Info-Theory-and-ML-Bridges/ch13_17_ml_bridges.py) |

---

## Cross-Links in This Knowledge Base
- **Probability & Statistics Prerequisites:** [Stat 110 (Blitzstein & Hwang)](../AI-Probability-Blitzstein-Hwang-Stat110/README.md) | [Wasserman (*All of Statistics*)](../AI-Statistics-Wasserman-All-of-Statistics/README.md)
- **Optimization Prerequisite:** [Convex Optimization (Boyd & Vandenberghe)](../AI-Convex-Optimization-Boyd-Vandenberghe/README.md)
- **ML & LLM Applications:** [Murphy Vol. 1](../AI-PML-Kevin-Murphy-Vol1-Introduction/README.md) | [Murphy Vol. 2](../AI-PML-Kevin-Murphy-Vol2-Advanced/README.md)
