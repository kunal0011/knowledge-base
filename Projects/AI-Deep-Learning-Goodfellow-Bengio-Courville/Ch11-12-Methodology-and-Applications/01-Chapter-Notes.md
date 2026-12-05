# Chapters 11–12: Practical Methodology & Applications

| Field | Details |
|---|---|
| **Module** | [Deep Learning — Goodfellow, Bengio & Courville](../README.md) |
| **Book Chapters** | Part II, Chapters 11–12 (Practical Methodology, Applications: Vision, Speech, NLP & Large-Scale Softmax) |
| **Prerequisites** | [Ch 9–10: CNNs & Sequence Modeling](../Ch09-10-CNNs-and-RNNs/01-Chapter-Notes.md) |
| **Companion Lab** | [ch11_12_methodology.py](ch11_12_methodology.py) |
| **Solved Numericals** | [02-Solved-Numericals.md](02-Solved-Numericals.md) |
| **Key Concepts** | Iterative ML engineering loop, Precision/Recall/$F_1$, learning curves, random vs. grid search, log-uniform sampling, hierarchical softmax, NCE |

---

## 1. Chapter Overview & Visual Architecture

Chapters 11 and 12 bridge theory and production engineering. Chapter 11 prescribes a systematic diagnostic loop—choosing a single metric, building an end-to-end baseline, inspecting learning curves, and tuning hyperparameters efficiently—while Chapter 12 shows how to scale deep networks to real-world vision, speech, and NLP tasks where output vocabularies $|V|$ reach hundreds of thousands of tokens.

```mermaid
flowchart LR
    G["1. Set Scalar Metric (F1, Top-5, BLEU)"] --> B["2. Fast End-to-End Baseline"]
    B --> D{"3. Diagnose Error"}
    D -->|"High Train Error"| U["Underfitting: Bigger Model / Better Opt"]
    D -->|"High Val-Train Gap"| O["Overfitting: More Data / Regularization"]
    D -->|"Anomalous Failures"| E["Error Analysis / Data Bug Fix"]
    U --> B
    O --> B
    E --> B
```

---

## 2. Beginner Intuition ("Why This Exists")

Goodfellow et al. (Ch 11) give a disciplined 4-step engineering loop to replace guesswork:
1. **Determine your goals:** Choose a single scalar evaluation metric (such as $F_1$, BLEU, or top-5 error) so trade-offs are unambiguous.
2. **Establish a working end-to-end baseline** as fast as possible.
3. **Instrument the system** and diagnose whether the bottleneck is **underfitting** (high training error $\to$ bigger model, better optimizer), **overfitting** (large train-val gap $\to$ more data, regularization), or **data/implementation bugs**.
4. **Make incremental changes** guided by learning curves and error analysis.

---

## 3. Core Mathematics & Derivations

### 3.1 Precision, Recall & $F_1$ Score

For imbalanced binary detection (True Positives $TP$, False Positives $FP$, False Negatives $FN$):

$$
P = \frac{TP}{TP + FP}, \qquad R = \frac{TP}{TP + FN}, \qquad F_1 = \frac{2 P R}{P + R}.
$$

Accuracy is misleading when $99\%$ of examples are negative; $F_1$ (the harmonic mean of $P$ and $R$) penalizes extreme imbalance between precision and recall.

### 3.2 Hyperparameter Search: Grid vs. Random Search

Bergstra & Bengio (2012): If a model depends strongly on $1$ important hyperparameter and weakly on $1$ unimportant one:
- A $3 \times 3$ **grid search** ($9$ trials) only tests $3$ distinct values of the important hyperparameter.
- $9$ trials of **random search** test $9$ distinct values of the important hyperparameter, finding better optima at the same compute budget.

### 3.3 Large-Vocabulary Softmax Scaling (Ch 12 NLP)

Computing standard softmax over logits $\mathbf{z} = \mathbf{W}_{\text{out}}\mathbf{h} \in \mathbb{R}^{B \times |V|}$ with $\mathbf{h} \in \mathbb{R}^{B \times d}$, $\mathbf{W}_{\text{out}} \in \mathbb{R}^{|V| \times d}$, and vocabulary size $|V| = 100{,}000$ costs $O(B \cdot d \cdot |V|)$ per step:
- **Hierarchical Softmax** organizes words in a balanced binary Huffman tree, reducing per-token cost from $O(|V|)$ to $O(\log_2 |V|)$.
- **Importance Sampling / NCE** approximates the normalization constant using $k \ll |V|$ negative samples, reducing training cost to $O(B \cdot d \cdot k)$.

### 3.4 Step-by-Step "Trivial" Details Explained

1. **Why is the harmonic mean $F_1 = \frac{2PR}{P+R}$ used instead of the arithmetic mean $\frac{P+R}{2}$?**
   A trivial classifier that predicts "positive" for *everything* gets $R = 1.0$ and $P \approx 0.01$. Its arithmetic mean would look deceptively high ($0.505$), whereas its harmonic mean is $\frac{2(0.01)(1)}{1.01} \approx 0.0198$ — properly exposing the uselessness of the classifier!
2. **Why sample learning rates on a log-uniform scale rather than linear?**
   Learning rates span orders of magnitude ($10^{-5}$ to $10^{-1}$). Sampling uniformly in linear space on $[10^{-5}, 10^{-1}]$ puts $90\%$ of samples in $[0.01, 0.1]$ and almost none near $10^{-4}$. Sampling $\eta = 10^u$ with $u \sim \text{Uniform}(-5, -1)$ gives equal density to every decade!
3. **Why does random search beat grid search?**
   Because most ML loss surfaces have low **effective dimensionality** (only a few hyperparameters matter most). Random search never wastes trials duplicating the same coordinate along an important axis.

---

## 4. Algorithms, Failure Modes & Edge Cases

### 4.1 Diagnostic Decision Procedure

1. Measure Bayes/human error floor $E_{\text{Bayes}}$, training error $E_{\text{train}}$, and validation error $E_{\text{val}}$.
2. If $E_{\text{train}} - E_{\text{Bayes}}$ is large $\implies$ **underfitting** (increase capacity, train longer, check optimizer).
3. If $E_{\text{val}} - E_{\text{train}}$ is large $\implies$ **overfitting** (gather data, add weight decay/dropout/augmentation).
4. Inspect worst validation errors manually; fix label noise or preprocessing bugs before tuning architecture.

### 4.2 Failure Modes & Edge Cases

- **Accuracy Paradox on Imbalanced Data:** At $2\%$ positive prevalence, a constant-negative model scores $98\%$ accuracy with $0\%$ recall; always report $F_1$ or PR-AUC.
- **Test-Set Leakage:** Tuning hyperparameters or normalization statistics on the test set invalidates generalization estimates. Keep a strict train/val/test split.
- **Linear-Scale Learning Rate Grid:** Grid-searching $\eta \in [10^{-5}, 10^{-1}]$ linearly starves the small-LR regime; always sample $\log \eta$ uniformly.
- **Softmax Bottleneck at Inference:** Even when trained with NCE or sampled softmax, full-vocabulary generation at test time still requires $O(d \cdot |V|)$ unless paired with tree/ANN search.

---

## 5. Lab & Companion Walkthrough

- **Companion Lab ([ch11_12_methodology.py](ch11_12_methodology.py)):** Computes accuracy vs. Precision/Recall/$F_1$ on an imbalanced medical dataset, calculates the Hierarchical Softmax speedup over $|V| = 131{,}072$, and compares linear vs. log-uniform learning-rate sampling.
- **Solved Numericals ([02-Solved-Numericals.md](02-Solved-Numericals.md)):** Works through exact $TP/FP/FN/TN$ metrics, the $7{,}710\times$ Hierarchical Softmax dot-product reduction, and log-uniform quantile calculations.

---

## 6. Summary, Key Takeaways & Navigation

- **Measure before tuning:** A fast baseline plus $E_{\text{train}}$ vs. $E_{\text{val}}$ diagnostics prevents blind architecture changes.
- **Match the metric to the class balance:** Harmonic mean $F_1$ exposes degenerate majority-class predictors that accuracy hides.
- **Sample hyperparameters smartly:** Random search on log-uniform scales explores orders of magnitude without wasting trials.
- **Scale large vocabularies:** Hierarchical Softmax and NCE turn $O(|V|)$ output bottlenecks into $O(\log_2 |V|)$ or $O(k)$.

← [Previous: Ch 9–10 CNNs & Sequence Modeling](../Ch09-10-CNNs-and-RNNs/01-Chapter-Notes.md) | [Module Index](../README.md) | [Next: Ch 13–15 Linear Factors, Autoencoders & Representations](../Ch13-15-Linear-Factors-Autoencoders-and-Representation/01-Chapter-Notes.md) →
